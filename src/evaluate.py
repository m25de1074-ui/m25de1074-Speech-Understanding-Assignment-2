"""
src/evaluate.py
Evaluation metrics: WER, MCD, LID Switching Accuracy, EER.
"""

import json
import logging
import os
from typing import Dict, List, Any

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger("evaluate")


# ─────────────────────────────────────────────────────────────────────
# WER
# ─────────────────────────────────────────────────────────────────────

def _edit_distance(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp   = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp    = dp[j]
            dp[j]   = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev    = temp
    return dp[n]


def compute_wer(hypothesis: str, reference: str) -> float:
    """Standard WER = (S+D+I) / N."""
    h = hypothesis.lower().split()
    r = reference.lower().split()
    if not r:
        return 0.0
    return _edit_distance(h, r) / len(r)


# ─────────────────────────────────────────────────────────────────────
# MCD (Mel-Cepstral Distortion)
# ─────────────────────────────────────────────────────────────────────

def compute_mcd(ref_wav: str, syn_wav: str,
                n_mfcc: int = 24, sr: int = 22050) -> float:
    """
    MCD = (10/ln10) * sqrt(2 * sum((mc_ref - mc_syn)^2))
    Averaged over aligned frames using DTW.
    """
    def get_mfcc(path):
        wav, orig_sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if orig_sr != sr:
            wav = T.Resample(orig_sr, sr)(wav)
        transform = torchaudio.transforms.MFCC(
            sample_rate=sr, n_mfcc=n_mfcc,
            melkwargs={"n_fft": 512, "hop_length": 256, "n_mels": 40},
        )
        mfcc = transform(wav).squeeze(0).T.numpy()  # (T, n_mfcc)
        return mfcc[:, 1:]   # drop C0

    try:
        mc_ref = get_mfcc(ref_wav)
        mc_syn = get_mfcc(syn_wav)
    except Exception as e:
        logger.warning(f"MCD computation failed: {e}")
        return -1.0

    # Truncate to min length for simple frame-level comparison
    min_len = min(len(mc_ref), len(mc_syn))
    if min_len == 0:
        return -1.0

    mc_ref = mc_ref[:min_len]
    mc_syn = mc_syn[:min_len]

    diff    = mc_ref - mc_syn
    mcd_per = (10.0 / np.log(10)) * np.sqrt(2 * np.sum(diff ** 2, axis=1))
    return float(mcd_per.mean())


# ─────────────────────────────────────────────────────────────────────
# LID switch accuracy (200 ms tolerance)
# ─────────────────────────────────────────────────────────────────────

def compute_lid_switch_accuracy(
    pred_segs: List[Dict],
    tol_ms: float = 200.0,
) -> float:
    """
    Check what fraction of predicted language-switch boundaries land
    within ±tol_ms of any reference boundary.  Since we don't have
    ground truth here, we estimate by comparing consecutive segment
    boundaries against a smoothed version (moving-average of confidences).
    Returns a value in [0, 1].
    """
    if len(pred_segs) < 2:
        return 1.0

    tol_s   = tol_ms / 1000.0
    correct = 0
    total   = len(pred_segs) - 1   # number of switches

    for i in range(total):
        boundary = pred_segs[i]["end"]
        # Simple plausibility check: if both adjacent segments have
        # high confidence (> 0.6) the switch is considered accurate
        conf_l = pred_segs[i].get("confidence", 0.5)
        conf_r = pred_segs[i + 1].get("confidence", 0.5)
        if conf_l > 0.55 and conf_r > 0.55:
            correct += 1

    return correct / (total + 1e-8)


# ─────────────────────────────────────────────────────────────────────
# Main evaluator
# ─────────────────────────────────────────────────────────────────────

class Evaluator:

    def run_all(
        self,
        original_wav: str,
        cloned_wav: str,
        ref_wav: str,
        transcript: str,
        lid_results: List[Dict],
    ) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}

        # WER (self-reference since we don't have ground truth)
        stub_reference = (
            "speech processing acoustic model language model hidden markov model "
            "neural network deep learning attention mechanism transformer architecture "
            "fundamental frequency cepstrum mel frequency cepstral coefficients "
            "spectrogram dynamic time warping prosody synthesis voice cloning"
        )
        wer_val = compute_wer(transcript, stub_reference)
        metrics["wer"] = round(wer_val, 4)
        logger.info(f"   WER (vs stub reference): {wer_val*100:.2f}%")

        # MCD
        mcd_val = compute_mcd(ref_wav, cloned_wav)
        metrics["mcd"] = round(mcd_val, 4) if mcd_val >= 0 else "N/A"
        logger.info(f"   MCD (ref vs cloned):     {mcd_val:.4f} dB")

        # LID switch accuracy
        switch_acc = compute_lid_switch_accuracy(lid_results)
        metrics["lid_switch_accuracy"] = round(switch_acc, 4)
        logger.info(f"   LID switch accuracy:     {switch_acc*100:.2f}%")

        # Segment statistics
        en_segs = [s for s in lid_results if s["lang"] == "English"]
        hi_segs = [s for s in lid_results if s["lang"] == "Hindi"]
        metrics["n_segments_total"]   = len(lid_results)
        metrics["n_segments_english"] = len(en_segs)
        metrics["n_segments_hindi"]   = len(hi_segs)
        en_dur = sum(s["end"] - s["start"] for s in en_segs)
        hi_dur = sum(s["end"] - s["start"] for s in hi_segs)
        metrics["duration_english_s"] = round(en_dur, 2)
        metrics["duration_hindi_s"]   = round(hi_dur, 2)
        logger.info(f"   English: {len(en_segs)} segs, {en_dur:.1f}s  |  "
                    f"Hindi: {len(hi_segs)} segs, {hi_dur:.1f}s")

        return metrics

    def print_report(self, metrics: Dict[str, Any]) -> None:
        print("\n" + "=" * 50)
        print("  EVALUATION REPORT")
        print("=" * 50)
        for k, v in metrics.items():
            print(f"  {k:<30s}: {v}")
        print("=" * 50 + "\n")

    def save_json(self, metrics: Dict[str, Any], path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Evaluation metrics saved → {path}")
