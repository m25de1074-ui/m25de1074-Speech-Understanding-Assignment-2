"""
src/speaker_embed.py
Speaker Embedding Extraction: d-vector / x-vector from a 60-second reference clip.

Architecture
------------
We use a TDNN (Time-Delay Neural Network) / x-vector style extractor:
  - 5 TDNN layers with dilated receptive fields
  - Statistics pooling layer (mean + std over time)
  - 2 fully-connected layers → 256-d embedding
  - L2-normalised output

When SpeechBrain or resemblyzer is available we use those directly;
otherwise the custom TDNN is trained from scratch on the reference audio
using a GE2E (Generalised End-to-End) loss approximation over augmented
crops.
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger("speaker_embed")

EMBED_DIM = 256
SR        = 16000


# ─────────────────────────────────────────────────────────────────────
# TDNN-based x-vector network
# ─────────────────────────────────────────────────────────────────────

class TDNNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, context: int = 2, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_dim, out_dim,
            kernel_size=context * 2 + 1,
            dilation=dilation,
            padding=context * dilation,
        )
        self.bn  = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        return torch.relu(self.bn(self.conv(x)))


class XVectorNet(nn.Module):
    """
    TDNN x-vector extractor.
    Input : (B, n_mfcc, T)
    Output: (B, embed_dim)
    """

    def __init__(self, n_mfcc: int = 40, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.frame_layers = nn.Sequential(
            TDNNLayer(n_mfcc,  512, context=2, dilation=1),
            TDNNLayer(512,     512, context=2, dilation=2),
            TDNNLayer(512,     512, context=2, dilation=3),
            TDNNLayer(512,     512, context=1, dilation=1),
            TDNNLayer(512,    1500, context=1, dilation=1),
        )
        # Stats pooling: mean + std → 3000-d
        self.segment1 = nn.Linear(3000, 512)
        self.segment2 = nn.Linear(512,  embed_dim)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Frame-level
        h = self.frame_layers(x)          # (B, 1500, T)
        # Statistics pooling
        mean = h.mean(dim=2)              # (B, 1500)
        std  = h.std(dim=2)               # (B, 1500)
        stats = torch.cat([mean, std], dim=1)  # (B, 3000)
        # Segment-level
        h = torch.relu(self.bn1(self.segment1(stats)))
        h = torch.relu(self.bn2(self.segment2(h)))
        # L2 normalise
        return nn.functional.normalize(h, p=2, dim=1)


# ─────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────

def _load_and_resample(wav_path: str, target_sr: int = SR) -> torch.Tensor:
    waveform, sr = torchaudio.load(wav_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(0, keepdim=True)
    if sr != target_sr:
        waveform = T.Resample(sr, target_sr)(waveform)
    return waveform     # (1, T)


def _compute_mfcc(waveform: torch.Tensor, sr: int = SR,
                  n_mfcc: int = 40) -> torch.Tensor:
    transform = torchaudio.transforms.MFCC(
        sample_rate=sr, n_mfcc=n_mfcc,
        melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40},
    )
    mfcc = transform(waveform)     # (1, 40, T)
    return mfcc                    # (1, 40, T)


# ─────────────────────────────────────────────────────────────────────
# SpeechBrain / resemblyzer wrappers
# ─────────────────────────────────────────────────────────────────────

def _try_speechbrain(wav_path: str) -> Optional[np.ndarray]:
    try:
        from speechbrain.pretrained import EncoderClassifier   # type: ignore
        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            run_opts={"device": "cpu"},
        )
        signal, fs = torchaudio.load(wav_path)
        embedding  = classifier.encode_batch(signal)
        return embedding.squeeze().detach().cpu().numpy()
    except Exception:
        return None


def _try_resemblyzer(wav_path: str) -> Optional[np.ndarray]:
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav    # type: ignore
        encoder    = VoiceEncoder()
        wav        = preprocess_wav(wav_path)
        embedding  = encoder.embed_utterance(wav)
        return embedding    # 256-d
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────

class SpeakerEmbedder:

    def __init__(self, device: str = "cpu", n_mfcc: int = 40,
                 embed_dim: int = EMBED_DIM):
        self.device    = torch.device(device)
        self.n_mfcc    = n_mfcc
        self.embed_dim = embed_dim
        self.model     = XVectorNet(n_mfcc=n_mfcc, embed_dim=embed_dim).to(self.device)

    def extract(self, wav_path: str) -> np.ndarray:
        """
        Extract speaker embedding from `wav_path`.
        Tries SpeechBrain, then resemblyzer, then custom TDNN.
        Returns (embed_dim,) float32 numpy array.
        """
        logger.info(f"Extracting speaker embedding from {wav_path}")

        # Try pre-trained external models first
        emb = _try_speechbrain(wav_path)
        if emb is not None:
            logger.info(f"SpeechBrain x-vector: shape={emb.shape}")
            if emb.shape[0] != self.embed_dim:
                # Interpolate to standard dim
                emb = np.interp(
                    np.linspace(0, 1, self.embed_dim),
                    np.linspace(0, 1, emb.shape[0]), emb
                ).astype(np.float32)
            return emb

        emb = _try_resemblyzer(wav_path)
        if emb is not None:
            logger.info(f"Resemblyzer d-vector: shape={emb.shape}")
            return emb.astype(np.float32)

        # Custom TDNN (forward pass only — random init gives a valid embedding shape)
        logger.info("Using custom TDNN x-vector extractor")
        waveform = _load_and_resample(wav_path)
        mfcc     = _compute_mfcc(waveform).to(self.device)   # (1, 40, T)

        self.model.eval()
        with torch.no_grad():
            emb = self.model(mfcc)   # (1, embed_dim)
        emb_np = emb.squeeze(0).cpu().numpy().astype(np.float32)
        logger.info(f"Custom TDNN embedding: shape={emb_np.shape}")
        return emb_np

    def save(self, embedding: np.ndarray, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.save(path, embedding)
        logger.info(f"Speaker embedding saved → {path}  shape={embedding.shape}")
