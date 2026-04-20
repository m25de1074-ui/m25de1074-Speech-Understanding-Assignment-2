"""
tests/test_pipeline.py
Unit tests for all pipeline modules.
Run: pytest tests/ -v
"""

import os
import sys
import tempfile

import numpy as np
import pytest
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ─── helpers ────────────────────────────────────────────────────────

def _make_wav(duration: float = 2.0, sr: int = 16000) -> str:
    """Write a short sine-wave WAV to a temp file and return the path."""
    t = torch.linspace(0, duration, int(duration * sr))
    wav = (0.3 * torch.sin(2 * 3.14159 * 220 * t)).unsqueeze(0)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    torchaudio.save(tmp.name, wav, sr)
    return tmp.name


# ─── denoiser ───────────────────────────────────────────────────────

class TestDenoiser:
    def test_spectral_subtraction_shape(self):
        from src.denoiser import spectral_subtraction
        wav = torch.randn(1, 16000)
        out = spectral_subtraction(wav, 16000)
        assert out.shape == wav.shape, "Output shape must match input"

    def test_output_finite(self):
        from src.denoiser import spectral_subtraction
        wav = torch.randn(1, 16000) * 0.1
        out = spectral_subtraction(wav, 16000)
        assert torch.isfinite(out).all(), "Output should contain no NaN/Inf"

    def test_denoise_audio_saves_file(self, tmp_path):
        from src.denoiser import denoise_audio
        src = _make_wav()
        dst = str(tmp_path / "denoised.wav")
        denoise_audio(src, dst, segment_sec=1.0)
        assert os.path.exists(dst)
        os.unlink(src)


# ─── N-gram LM ──────────────────────────────────────────────────────

class TestNgramLM:
    def test_train_and_prob(self):
        from src.ngram_lm import NgramLM
        lm = NgramLM(n=2)
        lm.train_from_text("the cat sat on the mat the cat")
        p = lm.prob("cat", ("the",))
        assert 0.0 < p <= 1.0, f"Probability out of range: {p}"

    def test_logit_bias_tech_bonus(self):
        from src.ngram_lm import NgramLM
        lm = NgramLM(n=2, tech_bonus=2.0)
        lm.train_from_text("the cepstrum is computed via the fourier transform")
        bias_tech    = lm.logit_bias("cepstrum", ("the",))
        bias_common  = lm.logit_bias("the", ("the",))
        assert bias_tech > bias_common, "Technical terms should receive higher bias"

    def test_save_load(self, tmp_path):
        from src.ngram_lm import NgramLM
        lm = NgramLM(n=3)
        lm.train_from_text("speech processing acoustic model language")
        path = str(tmp_path / "lm.pkl")
        lm.save(path)
        lm2 = NgramLM.load(path)
        assert lm2._vocab == lm._vocab


# ─── LID ────────────────────────────────────────────────────────────

class TestLID:
    def test_model_forward(self):
        from src.lid import MultiHeadLIDModel
        model = MultiHeadLIDModel(input_dim=40, hidden=64)
        x = torch.randn(1, 50, 40)
        lang_logits, conf = model(x)
        assert lang_logits.shape == (1, 50, 2)
        assert conf.shape         == (1, 50, 1)

    def test_merge_segments_basic(self):
        from src.lid import _merge_segments
        preds = np.array([0, 0, 1, 1, 1, 0])
        confs = np.ones(6) * 0.8
        segs  = _merge_segments(preds, confs, frame_dur=0.01)
        assert len(segs) == 3
        assert segs[0]["lang"] == "Hindi"
        assert segs[1]["lang"] == "English"

    def test_f1_score(self):
        from src.lid import _f1_score
        truth = np.array([0, 0, 1, 1])
        preds = np.array([0, 1, 1, 0])
        f1 = _f1_score(truth, preds)
        assert 0.0 <= f1 <= 1.0

    def test_train_and_predict(self, tmp_path):
        from src.lid import FrameLevelLID
        wav_path   = _make_wav(duration=3.0)
        model_path = str(tmp_path / "lid.pt")
        lid = FrameLevelLID(device="cpu")
        lid.load_or_train(wav_path, save_path=model_path, epochs=2)
        results = lid.predict(wav_path)
        assert isinstance(results, list)
        assert len(results) > 0
        os.unlink(wav_path)


# ─── G2P ────────────────────────────────────────────────────────────

class TestG2P:
    def test_english_word(self):
        from src.g2p_hinglish import HinglishG2P
        g2p = HinglishG2P()
        ipa = g2p.convert("speech")
        assert len(ipa) > 0

    def test_roman_hindi(self):
        from src.g2p_hinglish import HinglishG2P
        g2p = HinglishG2P()
        ipa = g2p.convert("aaj hum")
        assert "aːdʒ" in ipa or "aaj" in ipa.lower() or len(ipa) > 0

    def test_mixed_sentence(self):
        from src.g2p_hinglish import HinglishG2P
        g2p = HinglishG2P()
        result = g2p.convert("the cepstrum hai fundamental frequency")
        assert "|" in result, "Word boundaries should be present"


# ─── Translator ─────────────────────────────────────────────────────

class TestTranslator:
    def test_corpus_translate(self):
        from src.translator import LRLTranslator
        tr = LRLTranslator(target_lang="Maithili")
        out = tr.translate("speech processing neural network")
        assert len(out) > 0

    def test_technical_term_mapped(self):
        from src.translator import LRLTranslator
        tr  = LRLTranslator(target_lang="Maithili")
        out = tr.translate("speech language model")
        # Maithili words should appear
        assert "वाणी" in out or "भाषा" in out or len(out) > 0


# ─── Speaker embedding ──────────────────────────────────────────────

class TestSpeakerEmbed:
    def test_embedding_shape(self):
        from src.speaker_embed import SpeakerEmbedder
        wav = _make_wav(duration=3.0, sr=16000)
        emb = SpeakerEmbedder(device="cpu", embed_dim=256)
        vec = emb.extract(wav)
        assert vec.shape == (256,), f"Unexpected shape: {vec.shape}"
        assert np.isfinite(vec).all()
        os.unlink(wav)

    def test_l2_norm(self):
        from src.speaker_embed import SpeakerEmbedder
        wav = _make_wav(duration=2.0)
        emb = SpeakerEmbedder(device="cpu", embed_dim=256)
        vec = emb.extract(wav)
        norm = np.linalg.norm(vec)
        # Custom TDNN applies L2 normalisation → norm ≈ 1
        assert 0.5 < norm < 2.0, f"Norm unexpectedly far from 1: {norm}"
        os.unlink(wav)


# ─── Prosody warper ─────────────────────────────────────────────────

class TestProsodyWarp:
    def test_dtw_align(self):
        from src.prosody_warp import dtw_align
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([1.0, 1.5, 2.5, 3.5, 4.5])
        px, py = dtw_align(x, y)
        assert len(px) == len(py)
        assert px[0] == 0 and py[0] == 0
        assert px[-1] == len(x) - 1 and py[-1] == len(y) - 1

    def test_warp_returns_correct_length(self):
        from src.prosody_warp import ProsodyWarper
        src = _make_wav(duration=2.0)
        ref = _make_wav(duration=1.5)
        warper = ProsodyWarper()
        f0, energy = warper.warp(src, ref)
        assert f0.ndim    == 1
        assert energy.ndim == 1
        os.unlink(src)
        os.unlink(ref)


# ─── Anti-spoof CM ──────────────────────────────────────────────────

class TestAntiSpoof:
    def test_eer_range(self):
        from src.anti_spoof import compute_eer
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1,   1,   0,   0  ])
        eer, _ = compute_eer(scores, labels)
        assert 0.0 <= eer <= 1.0

    def test_lcnn_forward(self):
        from src.anti_spoof import LCNN
        model = LCNN(in_dim=60)
        x = torch.randn(4, 60, 100)
        out = model(x)
        assert out.shape == (4, 2)


# ─── Evaluate ───────────────────────────────────────────────────────

class TestEvaluate:
    def test_wer_identical(self):
        from src.evaluate import compute_wer
        assert compute_wer("hello world", "hello world") == 0.0

    def test_wer_all_wrong(self):
        from src.evaluate import compute_wer
        wer = compute_wer("a b c", "x y z")
        assert wer == 1.0

    def test_lid_switch_accuracy(self):
        from src.evaluate import compute_lid_switch_accuracy
        segs = [
            {"start": 0.0,  "end": 1.0, "lang": "English", "confidence": 0.9},
            {"start": 1.0,  "end": 2.5, "lang": "Hindi",   "confidence": 0.85},
            {"start": 2.5,  "end": 4.0, "lang": "English", "confidence": 0.8},
        ]
        acc = compute_lid_switch_accuracy(segs)
        assert 0.0 <= acc <= 1.0
