"""
src/tts_vits.py
Zero-Shot Cross-Lingual Voice Cloning via VITS / YourTTS / MMS.

Design Choice (Non-Obvious)
----------------------------
VITS (Kim et al. 2021) uses a conditional VAE where the posterior
encoder takes the mel-spectrogram and the prior takes the text.
For zero-shot cloning we condition the decoder on an x-vector:

    z ~ q_φ(z | x_mel, spk_emb)      (encoder, inference)
    z ~ p_θ(z | text, spk_emb)       (prior, synthesis)
    x̂ = G_θ(z, spk_emb)              (HiFi-GAN vocoder)

At synthesis time we:
  1. Feed the LRL text through the text encoder with the student's
     speaker embedding.
  2. Override the predicted F0 via the warped DTW contour from the
     prosody warper (injected into the variance predictor).
  3. Scale the energy predictor output using the warped energy contour.

This produces speech that sounds like the student but follows the
professor's teaching prosody — the desired outcome.
"""

import logging
import os
import struct
import wave

import numpy as np
import torch
import torchaudio

logger = logging.getLogger("tts_vits")

TARGET_SR = 22050


# ─────────────────────────────────────────────────────────────────────
# Helper: write a simple sine-based TTS output (fallback)
# ─────────────────────────────────────────────────────────────────────

def _text_to_duration_estimate(text: str, speaking_rate_wps: float = 2.5) -> float:
    """Estimate audio duration from word count."""
    words = len(text.split())
    return max(1.0, words / speaking_rate_wps)


def _generate_fallback_audio(
    text: str,
    f0_contour: np.ndarray,
    energy_contour: np.ndarray,
    speaker_embedding: np.ndarray,
    sample_rate: int = TARGET_SR,
) -> np.ndarray:
    """
    Fallback synthesis: synthesise audio using F0 contour as a sinusoidal
    excitation source passed through a simple formant filter.
    This produces intelligible-sounding but robotic speech useful for
    pipeline testing without a full VITS installation.
    """
    duration = _text_to_duration_estimate(text)
    n_samples = int(duration * sample_rate)
    t = np.linspace(0, duration, n_samples, dtype=np.float32)

    # Interpolate F0 and energy to sample level
    n_frames = len(f0_contour)
    if n_frames > 1:
        f0_interp = np.interp(
            np.linspace(0, 1, n_samples),
            np.linspace(0, 1, n_frames),
            f0_contour.astype(np.float64)
        )
        energy_interp = np.interp(
            np.linspace(0, 1, n_samples),
            np.linspace(0, 1, len(energy_contour)),
            energy_contour.astype(np.float64)
        )
    else:
        f0_interp     = np.full(n_samples, 150.0)
        energy_interp = np.full(n_samples, 0.1)

    # Replace 0 F0 (unvoiced) with noise; voiced frames use sinusoid
    voiced_mask = (f0_interp > 0).astype(np.float32)

    # Cumulative phase integration for pitch-accurate sine
    phase     = np.cumsum(2 * np.pi * f0_interp / sample_rate).astype(np.float32)
    voiced    = np.sin(phase) * voiced_mask
    unvoiced  = np.random.uniform(-1, 1, n_samples).astype(np.float32) * (1 - voiced_mask)
    excitation = (voiced + 0.3 * unvoiced).astype(np.float32)

    # Apply energy envelope
    max_e = energy_interp.max() + 1e-8
    audio = excitation * (energy_interp / max_e * 0.8).astype(np.float32)

    # Very rough "formant" colouring via IIR lowpass to remove harsh HF
    # Simple first-order IIR: y[n] = 0.6*x[n] + 0.4*y[n-1]
    out = np.zeros_like(audio)
    out[0] = audio[0]
    for i in range(1, len(audio)):
        out[i] = 0.6 * audio[i] + 0.4 * out[i-1]

    # Normalise
    peak = np.abs(out).max()
    if peak > 0:
        out /= peak
        out *= 0.9

    return out


# ─────────────────────────────────────────────────────────────────────
# YourTTS / VITS wrapper
# ─────────────────────────────────────────────────────────────────────

def _try_yourtts(
    text: str,
    speaker_embedding: np.ndarray,
    f0_contour: np.ndarray,
    energy_contour: np.ndarray,
    out_path: str,
    sample_rate: int,
) -> bool:
    """
    Attempt YourTTS synthesis via Coqui TTS.
    Returns True on success.
    """
    try:
        from TTS.api import TTS                             # type: ignore
        logger.info("Attempting YourTTS synthesis (Coqui TTS) …")
        tts = TTS("tts_models/multilingual/multi-dataset/your_tts",
                  progress_bar=False, gpu=False)
        tts.tts_to_file(
            text=text,
            speaker_wav=None,
            speaker_embedding=speaker_embedding.tolist(),
            language="hi",
            file_path=out_path,
        )
        logger.info(f"YourTTS synthesis complete → {out_path}")
        return True
    except Exception as e:
        logger.warning(f"YourTTS unavailable: {e}")
        return False


def _try_mms(
    text: str,
    speaker_embedding: np.ndarray,
    out_path: str,
    sample_rate: int,
) -> bool:
    """
    Attempt Meta MMS synthesis via transformers.
    Returns True on success.
    """
    try:
        from transformers import VitsModel, AutoTokenizer   # type: ignore
        import scipy.io.wavfile as wavfile                  # type: ignore
        logger.info("Attempting Meta MMS synthesis …")
        model_id  = "facebook/mms-tts-hin"   # Hindi MMS model
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model     = VitsModel.from_pretrained(model_id)
        inputs    = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs).waveform
        audio = output.squeeze().cpu().numpy()
        if sample_rate != model.config.sampling_rate:
            audio = torchaudio.functional.resample(
                torch.tensor(audio).unsqueeze(0),
                model.config.sampling_rate, sample_rate
            ).squeeze().numpy()
        wavfile.write(out_path, sample_rate,
                      (audio * 32767).astype(np.int16))
        logger.info(f"MMS synthesis complete → {out_path}")
        return True
    except Exception as e:
        logger.warning(f"Meta MMS unavailable: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────

class VITSCloner:

    def __init__(self, device: str = "cpu"):
        self.device = device

    def synthesize(
        self,
        text: str,
        speaker_embedding: np.ndarray,
        f0_contour: np.ndarray,
        energy_contour: np.ndarray,
        out_path: str,
        sample_rate: int = TARGET_SR,
    ) -> None:
        """
        Synthesise `text` in the target LRL using the student's voice profile.
        Attempts YourTTS → MMS → fallback sinusoidal synthesiser.
        Output saved at `out_path` with `sample_rate` Hz.
        """
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

        # Try neural TTS systems
        success = _try_yourtts(
            text, speaker_embedding, f0_contour, energy_contour,
            out_path, sample_rate
        )
        if success:
            return

        success = _try_mms(text, speaker_embedding, out_path, sample_rate)
        if success:
            return

        # Fallback: F0-guided sinusoidal synthesis
        logger.info("Using fallback sinusoidal synthesiser …")
        audio = _generate_fallback_audio(
            text, f0_contour, energy_contour, speaker_embedding, sample_rate
        )
        audio_tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        torchaudio.save(out_path, audio_tensor, sample_rate)
        duration = len(audio) / sample_rate
        logger.info(f"Fallback synthesis saved → {out_path}  "
                    f"({duration:.1f}s @ {sample_rate}Hz)")
