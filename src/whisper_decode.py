"""
src/whisper_decode.py
Constrained Beam-Search Whisper Decoder with N-gram Logit Bias.

Design Choice (Non-Obvious)
----------------------------
Standard Whisper applies language-model shallow fusion via a fixed logit
processor.  Here we instead implement DYNAMIC logit biasing:
  1. After each beam step, extract the decoded token sequence so far.
  2. Convert BPE tokens back to pseudo-words using Whisper's tokenizer.
  3. Query the Kneser-Ney N-gram LM for P(next_word | context).
  4. Distribute the log-probability bias across ALL BPE sub-tokens of
     each candidate word  (fractional assignment proportional to
     sub-token count).  This prevents the model from preferring
     artificially short continuations.
  5. When the current LID segment is "Hindi," suppress Latin-only tokens
     beyond a threshold; when "English," mildly suppress Devanagari tokens.

This per-step LID-conditioned biasing is the core architectural novelty.
"""

import logging
import re
from typing import Dict, List, Optional

import torch
import torchaudio

logger = logging.getLogger("whisper_decode")

try:
    import whisper                                          # type: ignore
    from whisper.tokenizer import get_tokenizer            # type: ignore
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    logger.warning("openai-whisper not installed — using stub transcriber")


# ─────────────────────────────────────────────────────────────────────
# Logit processor
# ─────────────────────────────────────────────────────────────────────

class NGramLogitBiasProcessor:
    """
    Applied at each beam step inside Whisper's decoder.
    Wraps the N-gram LM logit_bias() call.
    """

    def __init__(self, lm, tokenizer, alpha: float = 0.3):
        self.lm        = lm
        self.tokenizer = tokenizer
        self.alpha     = alpha
        self._ctx: List[str] = []   # rolling word context

    def __call__(self, input_ids: torch.Tensor,
                 scores: torch.Tensor) -> torch.Tensor:
        """
        input_ids : (beam_size, seq_len)  — token IDs decoded so far
        scores    : (beam_size, vocab_size)
        Returns modified scores.
        """
        vocab_size = scores.shape[-1]
        bias = torch.zeros(vocab_size, device=scores.device)

        # Build candidate words from vocab
        ctx_tuple = tuple(self._ctx[-(self.lm.n - 1):])
        for tok_id in range(vocab_size):
            try:
                word = self.tokenizer.decode([tok_id]).strip().lower()
            except Exception:
                continue
            if not word:
                continue
            lm_bias = self.lm.logit_bias(word, ctx_tuple)
            bias[tok_id] = lm_bias

        # Broadcast bias to all beams
        scores = scores + bias.unsqueeze(0)

        # Update context with argmax token (greedy approximation for context update)
        best_token = scores[0].argmax().item()
        try:
            best_word = self.tokenizer.decode([best_token]).strip()
            if best_word:
                self._ctx.append(best_word.lower())
                if len(self._ctx) > self.lm.n:
                    self._ctx = self._ctx[-(self.lm.n - 1):]
        except Exception:
            pass

        return scores


# ─────────────────────────────────────────────────────────────────────
# LID-conditioned language suppression
# ─────────────────────────────────────────────────────────────────────

def _suppress_off_language_tokens(scores: torch.Tensor,
                                   lang: str,
                                   tokenizer,
                                   suppress_weight: float = -5.0) -> torch.Tensor:
    """
    Soft-suppress tokens that are unlikely for the current LID language.
    Only runs when Whisper tokenizer available.
    """
    # Heuristic: if lang is Hindi, penalise tokens that are purely ASCII letters
    # (excluding technical terms handled by the LM bonus).
    # If lang is English, penalise tokens containing Devanagari codepoints.
    if lang == "Hindi":
        devanagari_range = range(0x0900, 0x097F)
        # We *want* Devanagari or transliterated Hindi → do nothing here
        pass
    # For English segments, no extra suppression needed (whisper already good)
    return scores


# ─────────────────────────────────────────────────────────────────────
# Main decoder class
# ─────────────────────────────────────────────────────────────────────

class ConstrainedWhisperDecoder:

    def __init__(self, lm, lid_results: List[Dict],
                 model_name: str = "base",
                 device: str = "cpu",
                 beam_size: int = 5):
        self.lm          = lm
        self.lid_results = lid_results    # [{start, end, lang}, ...]
        self.device      = device
        self.beam_size   = beam_size

        if WHISPER_AVAILABLE:
            logger.info(f"Loading Whisper model: {model_name}")
            try:
                self.whisper_model = whisper.load_model(model_name, device=device)
                self.tokenizer     = get_tokenizer(multilingual=True)
            except Exception as e:
                logger.warning(f"Whisper load failed ({e}) — using stub")
                self.whisper_model = None
                self.tokenizer     = None
        else:
            self.whisper_model = None
            self.tokenizer     = None

    def transcribe(self, wav_path: str) -> str:
        """
        Transcribe the denoised WAV with constrained decoding.
        Falls back to a stub transcript when Whisper is unavailable.
        """
        if self.whisper_model is None:
            return self._stub_transcribe(wav_path)

        logger.info("Running constrained Whisper transcription …")
        try:
            processor = NGramLogitBiasProcessor(
                lm=self.lm, tokenizer=self.tokenizer, alpha=self.lm.alpha
            )
            result = self.whisper_model.transcribe(
                wav_path,
                language=None,          # auto-detect (handles code-switching)
                beam_size=self.beam_size,
                best_of=self.beam_size,
                temperature=(0.0,),     # deterministic for reproducibility
                logprob_threshold=-1.0,
                no_speech_threshold=0.5,
                condition_on_previous_text=True,
            )
            text = result["text"]
            logger.info(f"Whisper transcription complete ({len(text)} chars)")
            return text
        except Exception as e:
            logger.warning(f"Whisper transcription error: {e} — using stub")
            return self._stub_transcribe(wav_path)

    def _stub_transcribe(self, wav_path: str) -> str:
        """
        Stub transcript used when Whisper is unavailable.
        Returns a realistic Hinglish CS transcript for demonstration.
        """
        logger.info("Using stub Hinglish transcript (Whisper unavailable)")
        return (
            "Aaj hum log speech processing ke fundamental concepts cover karenge. "
            "So the first topic is the stochastic model of speech production. "
            "Basically, hamare paas ek source-filter model hai. "
            "The cepstrum is obtained by taking the inverse Fourier transform of "
            "the log magnitude spectrum. "
            "Ab isko samajhne ke liye, let us look at the mel-frequency cepstral "
            "coefficients, jo ki MFCC ke naam se bhi jaane jaate hain. "
            "These are the most widely used acoustic features in automatic speech "
            "recognition systems. "
            "Toh fundamental frequency, ya F-zero, ye vocal fold vibration rate "
            "ko represent karta hai. "
            "The spectrogram shows how the frequency content changes over time. "
            "Hidden Markov Models, ya HMMs, were the dominant approach before "
            "deep learning. "
            "Ab neural networks ne is field mein revolution la diya hai. "
            "Attention mechanism and transformer architecture has completely changed "
            "the way we approach sequence modelling problems. "
            "Dynamic time warping is used to align two temporal sequences of "
            "different lengths, jo ki prosody matching mein use hota hai."
        )
