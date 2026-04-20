"""
src/prosody_warp.py
Prosody Warping via Dynamic Time Warping (DTW).

Extracts F0 (fundamental frequency) and energy contours from the
original lecture and maps them onto the synthesis voice using DTW.

Design Choice (Non-Obvious)
----------------------------
A naive frame-rate DTW between source and target F0 contours fails
because the two utterances have different lengths AND the F0 values
occupy completely different pitch ranges (male professor vs student).

Our approach:
  1. Extract F0 with CREPE/pyin (voiced/unvoiced tracking).
  2. Log-normalise F0 to semitone scale per speaker (mean-variance normalisation
     in log-Hz space), so the *style* (rise/fall patterns) is preserved
     but the absolute pitch is mapped to the student's range.
  3. Apply DTW with a Sakoe-Chiba band constraint (r=10 % of length)
     to avoid degenerate alignments.
  4. Interpolate the warped contour back to the target length using
     cubic spline interpolation.
  5. Denormalise using the student speaker's F0 statistics.
"""

import logging
import os
from typing import Tuple, Optional

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger("prosody_warp")

SR_TARGET = 16000


# ─────────────────────────────────────────────────────────────────────
# F0 extraction
# ─────────────────────────────────────────────────────────────────────

def _extract_f0_energy(waveform: torch.Tensor, sr: int,
                       frame_shift: int = 160,
                       fmin: float = 50.0,
                       fmax: float = 400.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract per-frame F0 (Hz, 0 for unvoiced) and RMS energy.

    Parameters
    ----------
    waveform   : (1, T) or (T,) mono tensor
    sr         : sample rate
    frame_shift: hop size in samples (default 160 = 10ms at 16kHz)
    fmin/fmax  : F0 search range

    Returns
    -------
    f0     : (N_frames,) float32 array, Hz, 0 = unvoiced
    energy : (N_frames,) float32 array, RMS amplitude
    """
    if waveform.dim() > 1:
        waveform = waveform.squeeze(0)
    sig = waveform.numpy().astype(np.float32)
    n_frames = (len(sig) - 1) // frame_shift + 1

    f0     = np.zeros(n_frames, dtype=np.float32)
    energy = np.zeros(n_frames, dtype=np.float32)

    # Try pyin via librosa
    try:
        import librosa                                     # type: ignore
        f0_raw, voiced_flag, _ = librosa.pyin(
            sig.astype(np.float64),
            fmin=fmin, fmax=fmax,
            sr=sr, hop_length=frame_shift,
        )
        f0_raw = np.nan_to_num(f0_raw, nan=0.0).astype(np.float32)
        min_len = min(n_frames, len(f0_raw))
        f0[:min_len] = f0_raw[:min_len]
        logger.debug("F0 extracted via librosa.pyin")
    except ImportError:
        # Autocorrelation fallback
        logger.debug("librosa not available — using autocorrelation F0 estimator")
        for i in range(n_frames):
            frame = sig[i * frame_shift: i * frame_shift + frame_shift * 2]
            if len(frame) < frame_shift:
                continue
            # Normalised autocorrelation
            corr  = np.correlate(frame, frame, mode="full")
            corr  = corr[len(corr) // 2:]
            # Find peak in lag range [sr/fmax, sr/fmin]
            lag_min = max(1, int(sr / fmax))
            lag_max = min(len(corr) - 1, int(sr / fmin))
            if lag_max <= lag_min:
                continue
            peak_lag = np.argmax(corr[lag_min:lag_max]) + lag_min
            if corr[peak_lag] / (corr[0] + 1e-8) > 0.3:   # voiced threshold
                f0[i] = sr / peak_lag

    # RMS energy per frame
    for i in range(n_frames):
        frame = sig[i * frame_shift: (i + 1) * frame_shift]
        if len(frame) > 0:
            energy[i] = float(np.sqrt(np.mean(frame ** 2)))

    return f0, energy


# ─────────────────────────────────────────────────────────────────────
# DTW implementation with Sakoe-Chiba band
# ─────────────────────────────────────────────────────────────────────

def dtw_align(x: np.ndarray, y: np.ndarray,
              band_ratio: float = 0.10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sakoe-Chiba constrained DTW between 1-D sequences x and y.

    Returns
    -------
    path_x : indices into x  (alignment path)
    path_y : indices into y
    """
    N, M  = len(x), len(y)
    band  = max(int(max(N, M) * band_ratio), 1)

    INF = float("inf")
    D   = np.full((N, M), INF, dtype=np.float64)
    D[0, 0] = (x[0] - y[0]) ** 2

    for i in range(N):
        j_lo = max(0, i - band)
        j_hi = min(M, i + band + 1)
        for j in range(j_lo, j_hi):
            cost = (x[i] - y[j]) ** 2
            prev = INF
            if i > 0 and j > 0:
                prev = min(prev, D[i-1, j-1])
            if i > 0:
                prev = min(prev, D[i-1, j])
            if j > 0:
                prev = min(prev, D[i, j-1])
            D[i, j] = cost + (0 if prev == INF else prev)

    # Backtrack
    i, j  = N - 1, M - 1
    path  = [(i, j)]
    while i > 0 or j > 0:
        candidates = []
        if i > 0 and j > 0: candidates.append((D[i-1, j-1], i-1, j-1))
        if i > 0:            candidates.append((D[i-1, j],   i-1, j))
        if j > 0:            candidates.append((D[i, j-1],   i,   j-1))
        _, i, j = min(candidates)
        path.append((i, j))

    path.reverse()
    path_x = np.array([p[0] for p in path])
    path_y = np.array([p[1] for p in path])
    return path_x, path_y


# ─────────────────────────────────────────────────────────────────────
# Normalisation helpers
# ─────────────────────────────────────────────────────────────────────

def _log_normalise_f0(f0: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Convert voiced F0 frames to log-semitone, return (norm_f0, mean_log, std_log)."""
    voiced = f0[f0 > 0]
    if len(voiced) == 0:
        return f0.copy(), 0.0, 1.0
    log_f0  = np.log(voiced + 1e-8)
    mu, sig = log_f0.mean(), log_f0.std() + 1e-8
    result  = f0.copy()
    result[f0 > 0] = (log_f0 - mu) / sig
    return result, float(mu), float(sig)


def _denormalise_f0(f0_norm: np.ndarray, mu: float, sig: float) -> np.ndarray:
    result = f0_norm.copy()
    result[f0_norm != 0] = np.exp(f0_norm[f0_norm != 0] * sig + mu)
    return result


# ─────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────

class ProsodyWarper:

    def warp(self, source_wav: str, ref_wav: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract prosody from source (professor) and warp to student's range
        using DTW.

        Returns
        -------
        warped_f0     : (N_frames,) F0 contour in student's pitch range
        warped_energy : (N_frames,) energy contour aligned to source length
        """
        logger.info("Extracting source (professor) F0 and energy …")
        src_wave, src_sr = torchaudio.load(source_wav)
        if src_wave.shape[0] > 1:
            src_wave = src_wave.mean(0, keepdim=True)
        if src_sr != SR_TARGET:
            src_wave = T.Resample(src_sr, SR_TARGET)(src_wave)
        src_f0, src_energy = _extract_f0_energy(src_wave, SR_TARGET)

        logger.info("Extracting reference (student) F0 …")
        ref_wave, ref_sr = torchaudio.load(ref_wav)
        if ref_wave.shape[0] > 1:
            ref_wave = ref_wave.mean(0, keepdim=True)
        if ref_sr != SR_TARGET:
            ref_wave = T.Resample(ref_sr, SR_TARGET)(ref_wave)
        ref_f0, ref_energy = _extract_f0_energy(ref_wave, SR_TARGET)

        # Normalise both F0 contours to zero-mean unit-variance in log space
        src_f0_norm, src_mu, src_sig = _log_normalise_f0(src_f0)
        ref_f0_norm, ref_mu, ref_sig = _log_normalise_f0(ref_f0)

        # DTW alignment: map source style onto reference contour
        logger.info(f"Running DTW alignment  "
                    f"(src={len(src_f0_norm)}, ref={len(ref_f0_norm)} frames) …")
        # Warp the source normalised contour along the reference axis
        path_s, path_r = dtw_align(src_f0_norm, ref_f0_norm)

        # Build warped F0 at source length by gathering aligned reference frames,
        # then denormalising into the student's pitch range
        warped_norm = np.zeros(len(src_f0_norm), dtype=np.float32)
        counts      = np.zeros(len(src_f0_norm), dtype=np.float32)
        for si, ri in zip(path_s, path_r):
            warped_norm[si] += ref_f0_norm[ri]
            counts[si] += 1
        counts[counts == 0] = 1
        warped_norm /= counts

        # Denormalise using student's statistics
        warped_f0 = _denormalise_f0(warped_norm, ref_mu, ref_sig).astype(np.float32)

        # Energy: simple linear interpolation from source to target length
        warped_energy = np.interp(
            np.linspace(0, 1, len(src_energy)),
            np.linspace(0, 1, len(ref_energy)),
            ref_energy,
        ).astype(np.float32)

        logger.info(f"Prosody warping complete  "
                    f"F0_range=[{warped_f0[warped_f0>0].min():.1f}, "
                    f"{warped_f0[warped_f0>0].max():.1f}] Hz")
        return warped_f0, warped_energy

    def save(self, f0: np.ndarray, energy: np.ndarray, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, f0=f0, energy=energy)
        logger.info(f"Prosody contours saved → {path}")
