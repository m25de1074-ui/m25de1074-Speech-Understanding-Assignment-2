"""
src/adversarial.py
Adversarial Noise Injection via FGSM (Fast Gradient Sign Method).

Goal: Find minimum epsilon such that:
  1. The LID system mis-classifies Hindi frames as English.
  2. SNR of the perturbation > 40 dB (imperceptible to humans).

Design Choice (Non-Obvious)
----------------------------
Standard FGSM operates on image pixels.  For audio we apply it in the
STFT magnitude domain rather than the raw waveform domain.  This has
two advantages:
  1. Gradient propagation is smoother through the STFT than through
     the raw sample domain (avoids aliasing artefacts in the gradient).
  2. Perceptual masking: perturbations in spectral bins with high energy
     (> masking threshold) are perceptually less audible, so we apply a
     psychoacoustic mask before scaling the FGSM gradient — effectively
     concentrating perturbations where they are hardest to hear.

The masking threshold is approximated using the spreading function from
the ISO 226 equal-loudness standard (simplified to a 1/f curve).
"""

import logging
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger("adversarial")

SR       = 16000
N_FFT    = 1024
HOP      = 256
CLIP_SEC = 5.0


# ─────────────────────────────────────────────────────────────────────
# Psychoacoustic mask (simplified)
# ─────────────────────────────────────────────────────────────────────

def _psychoacoustic_mask(magnitude: torch.Tensor, sr: int,
                          n_fft: int) -> torch.Tensor:
    """
    Approximate simultaneous masking threshold for each STFT bin.
    Returns a (F, T) tensor of mask weights in [0, 1].
    Higher weight = bin is easier to perturb without audibility.
    """
    freqs = torch.linspace(0, sr / 2, magnitude.shape[0],
                           device=magnitude.device)
    # Spreading function ∝ 1/f above 1 kHz, flat below
    mask_curve = torch.where(
        freqs > 1000,
        (1000.0 / (freqs + 1e-6)).clamp(0.1, 1.0),
        torch.ones_like(freqs),
    )
    # Scale by local energy (louder bins can mask more)
    energy      = magnitude.mean(dim=1, keepdim=True)  # (F, 1)
    energy_norm = (energy / (energy.max() + 1e-8)).clamp(0.1, 1.0)
    # Combine
    mask = (mask_curve.unsqueeze(1) * energy_norm).clamp(0.01, 1.0)
    return mask


# ─────────────────────────────────────────────────────────────────────
# FGSM in STFT domain
# ─────────────────────────────────────────────────────────────────────

def _snr_db(original: np.ndarray, perturbation: np.ndarray) -> float:
    sig_power  = np.mean(original ** 2) + 1e-12
    noise_power = np.mean(perturbation ** 2) + 1e-12
    return 10 * np.log10(sig_power / noise_power)


def _fgsm_attack(
    waveform: torch.Tensor,
    lid_model,
    target_class: int,   # class we want the model to predict (wrong class)
    epsilon: float,
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    """
    One step of psychoacoustic-masked FGSM.
    Returns (perturbed_waveform, actual_snr_db).
    """
    window = torch.hann_window(N_FFT, device=device)
    wav    = waveform.to(device).float()

    # STFT
    spec = torch.stft(wav.squeeze(0), n_fft=N_FFT, hop_length=HOP,
                      window=window, return_complex=True)     # (F, T)
    mag  = spec.abs()
    phase = spec.angle()

    # Gradient w.r.t. magnitude
    mag_var = mag.detach().clone().requires_grad_(True)

    # Build modified waveform from mag_var + original phase
    spec_mod = torch.polar(mag_var, phase)
    wav_mod  = torch.istft(spec_mod, n_fft=N_FFT, hop_length=HOP,
                           window=window, length=wav.shape[-1])

    # Run LID on modified wav (MFCC path)
    mfcc_t = torchaudio.transforms.MFCC(
        sample_rate=SR, n_mfcc=40,
        melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40},
    ).to(device)
    mfcc = mfcc_t(wav_mod.unsqueeze(0))   # (1, 40, T_mfcc)
    mfcc = mfcc.squeeze(0).T.unsqueeze(0) # (1, T, 40)

    lid_model.model.eval()
    logits, _ = lid_model.model(mfcc)     # (1, T, 2)
    # Loss: maximise probability of target_class (cross-entropy w/ wrong label)
    loss = -logits[:, :, target_class].mean()
    loss.backward()

    # Psychoacoustic mask
    mask = _psychoacoustic_mask(mag.detach(), SR, N_FFT)

    # FGSM update on magnitude
    grad = mag_var.grad.data
    perturbation_mag = epsilon * grad.sign() * mask

    mag_perturbed = (mag + perturbation_mag).clamp(min=0)
    spec_perturbed = torch.polar(mag_perturbed.detach(), phase)
    wav_perturbed  = torch.istft(spec_perturbed, n_fft=N_FFT, hop_length=HOP,
                                 window=window, length=wav.shape[-1])

    orig_np = wav.squeeze().detach().cpu().numpy()
    pert_np = (wav_perturbed - wav).squeeze().detach().cpu().numpy()
    snr     = _snr_db(orig_np, pert_np)

    return wav_perturbed.unsqueeze(0).detach().cpu(), snr


# ─────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────

class AdversarialProber:

    def __init__(self, lid_model, device: str = "cpu"):
        self.lid_model       = lid_model
        self.device          = torch.device(device)
        self._perturbed_wav: Optional[torch.Tensor] = None
        self._best_eps: float = 0.0

    def find_min_epsilon(
        self,
        wav_path: str,
        target_lang: str = "English",  # label we want LID to predict (wrongly)
        snr_floor_db: float = 40.0,
        eps_range: Tuple[float, float] = (1e-5, 1e-1),
        n_steps: int = 15,
    ) -> float:
        """
        Binary search for minimum epsilon that:
          - Flips LID from Hindi → English
          - Maintains SNR > snr_floor_db
        Returns the minimum epsilon found.
        """
        from src.lid import LANG2ID
        target_class = LANG2ID[target_lang]

        # Load first CLIP_SEC seconds
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)
        if sr != SR:
            waveform = T.Resample(sr, SR)(waveform)
        clip = waveform[:, :int(CLIP_SEC * SR)]

        logger.info(f"Binary-search ε in [{eps_range[0]:.1e}, {eps_range[1]:.1e}] "
                    f"(SNR floor={snr_floor_db}dB) …")

        lo, hi     = eps_range
        best_eps   = hi
        best_wav   = clip.clone()

        for step in range(n_steps):
            eps = (lo + hi) / 2.0
            perturbed, snr = _fgsm_attack(
                clip, self.lid_model, target_class, eps, self.device
            )

            # Check if LID flipped
            results = self.lid_model.predict.__func__(
                self.lid_model,
                None  # temporary — we'll use the waveform directly
            ) if False else self._eval_lid_on_tensor(perturbed)

            majority_lang = results
            flip_success  = (majority_lang == target_lang)
            snr_ok        = (snr >= snr_floor_db)

            logger.debug(f"   step {step+1:02d}  ε={eps:.2e}  "
                         f"SNR={snr:.1f}dB  flip={flip_success}  snr_ok={snr_ok}")

            if flip_success and snr_ok:
                best_eps = eps
                best_wav = perturbed.clone()
                hi = eps   # try smaller
            else:
                lo = eps   # need larger

        self._perturbed_wav = best_wav
        self._best_eps      = best_eps
        logger.info(f"Min adversarial ε = {best_eps:.6f}  "
                    f"(SNR constraint={snr_floor_db}dB)")
        return best_eps

    def _eval_lid_on_tensor(self, waveform: torch.Tensor) -> str:
        """Run LID on an in-memory waveform tensor; return majority language."""
        import tempfile, os
        from src.lid import ID2LANG
        # Save to temp file for the LID predict API
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            torchaudio.save(tmp.name, waveform, SR)
            tmp_path = tmp.name
        try:
            segs = self.lid_model.predict(tmp_path)
            if not segs:
                return "Unknown"
            lang_counts: dict = {}
            for s in segs:
                lang = s["lang"]
                dur  = s["end"] - s["start"]
                lang_counts[lang] = lang_counts.get(lang, 0) + dur
            return max(lang_counts, key=lang_counts.get)
        finally:
            os.unlink(tmp_path)

    def save_perturbed(self, out_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        if self._perturbed_wav is not None:
            torchaudio.save(out_path, self._perturbed_wav, SR)
            logger.info(f"Adversarial perturbed audio saved → {out_path}")
        else:
            logger.warning("No perturbed audio to save — run find_min_epsilon first")
