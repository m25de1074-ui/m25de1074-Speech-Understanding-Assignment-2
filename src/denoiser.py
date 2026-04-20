"""
src/denoiser.py
Preprocessing: Spectral Subtraction + optional DeepFilterNet for classroom noise/reverb.
"""

import logging
import os

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger("denoiser")


# ─────────────────────────────────────────────────────────────
# 1.  Spectral Subtraction (always available, no extra deps)
# ─────────────────────────────────────────────────────────────

def spectral_subtraction(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    noise_frames: int = 20,
    alpha: float = 2.0,
    beta: float = 0.002,
) -> torch.Tensor:
    """
    Classic spectral-subtraction denoiser.

    Algorithm
    ---------
    1. STFT → power spectrum
    2. Estimate noise PSD from the first `noise_frames` (assumed silence/noise only)
    3. Subtract α * noise PSD, floor at β * noisy PSD  (over-subtraction + spectral floor)
    4. Reconstruct via iSTFT with original phase

    Parameters
    ----------
    waveform     : (C, T) or (T,) tensor, float32, range [-1, 1]
    sample_rate  : audio sample rate (Hz)
    n_fft        : FFT size
    hop_length   : STFT hop
    noise_frames : number of leading frames used to estimate noise
    alpha        : over-subtraction factor (typical 2–3)
    beta         : spectral floor fraction  (typical 0.001–0.005)

    Returns
    -------
    denoised waveform tensor of the same shape as input
    """
    # Work in mono for the noise estimate then apply to each channel
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    device = waveform.device
    window = torch.hann_window(n_fft, device=device)

    outputs = []
    for ch in range(waveform.shape[0]):
        sig = waveform[ch]
        # STFT  → complex  (freq_bins, time_frames)
        spec = torch.stft(
            sig, n_fft=n_fft, hop_length=hop_length,
            window=window, return_complex=True
        )
        magnitude = spec.abs()          # (F, T)
        phase     = spec.angle()        # (F, T)

        # Noise PSD estimate from first N frames
        noise_psd = magnitude[:, :noise_frames].mean(dim=1, keepdim=True)  # (F,1)

        # Spectral subtraction with floor
        mag_clean = magnitude - alpha * noise_psd
        floor     = beta * magnitude
        mag_clean = torch.maximum(mag_clean, floor)

        # Reconstruct
        spec_clean = torch.polar(mag_clean, phase)
        sig_clean  = torch.istft(
            spec_clean, n_fft=n_fft, hop_length=hop_length,
            window=window, length=sig.shape[0]
        )
        outputs.append(sig_clean)

    return torch.stack(outputs, dim=0)


# ─────────────────────────────────────────────────────────────
# 2.  DeepFilterNet wrapper  (graceful fallback)
# ─────────────────────────────────────────────────────────────

def try_deepfilter(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """
    Attempt DeepFilterNet enhancement.  Falls back to spectral subtraction
    if the package is not installed (avoids hard dependency).
    """
    try:
        from df.enhance import enhance, init_df, load_audio, save_audio   # type: ignore
        from df.utils import download_model                                # type: ignore
        logger.info("DeepFilterNet available — using neural enhancement")
        # DeepFilterNet expects 48 kHz; resample if needed
        if sample_rate != 48000:
            resampler = T.Resample(orig_freq=sample_rate, new_freq=48000)
            waveform  = resampler(waveform)
            sample_rate = 48000
        model, df_state, _ = init_df()
        enhanced = enhance(model, df_state, waveform)
        return enhanced
    except ImportError:
        logger.warning("DeepFilterNet not installed — falling back to spectral subtraction")
        return spectral_subtraction(waveform, sample_rate)


# ─────────────────────────────────────────────────────────────
# 3.  Public API
# ─────────────────────────────────────────────────────────────

def denoise_audio(
    input_path: str,
    output_path: str,
    segment_sec: float = 600.0,
    use_deepfilter: bool = False,
    target_sr: int = 16000,
) -> None:
    """
    Load `input_path`, optionally truncate to `segment_sec`,
    denoise, resample to `target_sr`, and save to `output_path`.

    Parameters
    ----------
    input_path    : path to input WAV
    output_path   : path to write denoised WAV
    segment_sec   : maximum duration to keep (default 600 = 10 min)
    use_deepfilter: prefer DeepFilterNet when True
    target_sr     : output sample rate (Whisper expects 16 kHz)
    """
    logger.info(f"Loading audio: {input_path}")
    waveform, sr = torchaudio.load(input_path)

    # Truncate
    max_samples = int(segment_sec * sr)
    if waveform.shape[1] > max_samples:
        logger.info(f"Truncating to {segment_sec:.0f}s ({max_samples} samples)")
        waveform = waveform[:, :max_samples]

    # Down-mix to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Denoise
    logger.info("Applying denoising …")
    if use_deepfilter:
        waveform = try_deepfilter(waveform, sr)
    else:
        waveform = spectral_subtraction(waveform, sr)

    # Resample
    if sr != target_sr:
        resampler = T.Resample(orig_freq=sr, new_freq=target_sr)
        waveform  = resampler(waveform)
        sr        = target_sr

    # Normalise peak to 0.95
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak * 0.95

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torchaudio.save(output_path, waveform, sr)
    duration = waveform.shape[1] / sr
    logger.info(f"Denoised audio saved → {output_path}  ({duration:.1f}s, {sr}Hz)")
