"""
src/ngram_lm.py
N-gram Language Model trained on speech-course syllabus corpus.
Provides logit-bias scores for constrained Whisper decoding.

Mathematical Formulation
------------------------
Standard Kneser-Ney smoothed trigram:

  P_KN(w_i | w_{i-2}, w_{i-1}) =
      max(c(w_{i-2}, w_{i-1}, w_i) - d, 0)
      ────────────────────────────────────
             c(w_{i-2}, w_{i-1})
      + λ(w_{i-2}, w_{i-1}) · P_KN(w_i | w_{i-1})

where d ≈ 0.75 is the discount, λ is the back-off weight,
and the continuation probability replaces the unigram.

Logit Bias Integration
----------------------
Given Whisper's token logits ℓ ∈ ℝ^|V|, we add:

  ℓ'_t = ℓ_t + α · log P_LM(t | context)

where α is a tunable interpolation weight (default 0.3).
Technical vocabulary tokens receive a fixed positive bonus δ=2.0.
"""

import logging
import math
import os
import pickle
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("ngram_lm")

# Technical terms from a speech-processing syllabus
TECHNICAL_VOCAB = {
    "stochastic", "cepstrum", "mel", "mfcc", "spectrogram", "acoustic",
    "phoneme", "allophone", "prosody", "formant", "pitch", "fundamental",
    "frequency", "waveform", "utterance", "transcription", "language",
    "model", "hmm", "hidden", "markov", "neural", "network", "attention",
    "transformer", "encoder", "decoder", "embedding", "softmax", "ctc",
    "connectionist", "temporal", "classification", "beam", "search",
    "viterbi", "baum", "welch", "expectation", "maximization", "gaussian",
    "mixture", "perceptron", "backpropagation", "gradient", "descent",
    "recurrent", "lstm", "gru", "convolutional", "wav2vec", "whisper",
    "latent", "variational", "autoencoder", "vocoder", "synthesizer",
    "concatenative", "parametric", "articulatory", "formant", "synthesis",
    "resynthesis", "corpus", "lexicon", "grapheme", "diphthong", "stop",
    "fricative", "nasal", "voiced", "unvoiced", "coarticulation",
    "normalization", "decoding", "recognizer", "posterior", "prior",
    "likelihood", "bayesian", "entropy", "perplexity", "wer", "cer",
    "f1", "precision", "recall", "roc", "eer", "det", "doa", "snr",
    "reverb", "dereverberation", "beamforming", "microphone", "array",
    "separation", "enhancement", "adaptation", "domain", "transfer",
    "finetuning", "zero-shot", "few-shot", "multilingual", "crosslingual",
    "code-switch", "hinglish", "transliteration", "romanization",
}

DEFAULT_CORPUS = """
speech processing acoustic model language model hidden markov model
neural network deep learning attention mechanism transformer architecture
encoder decoder beam search viterbi algorithm expectation maximization
gaussian mixture model phoneme recognition utterance segmentation
fundamental frequency pitch estimation mel frequency cepstral coefficients
spectrogram analysis stochastic gradient descent backpropagation algorithm
convolutional neural network recurrent neural network long short term memory
gated recurrent unit variational autoencoder generative adversarial network
voice conversion speaker adaptation zero-shot synthesis cross-lingual transfer
code switching language identification frame level classification
prosody modeling fundamental frequency contour dynamic time warping
mel cepstral distortion word error rate equal error rate anti spoofing
countermeasure system bona fide spoof detection adversarial perturbation
fast gradient sign method signal noise ratio spectral subtraction denoising
waveform reconstruction inverse short time fourier transform
"""


class NgramLM:
    """
    Kneser-Ney smoothed N-gram language model.
    Serialisable with pickle for quick reuse.
    """

    def __init__(self, n: int = 3, discount: float = 0.75,
                 alpha: float = 0.3, tech_bonus: float = 2.0):
        self.n         = n
        self.discount  = discount
        self.alpha     = alpha          # logit interpolation weight
        self.tech_bonus = tech_bonus    # extra bonus for technical tokens

        # Count tables: context_tuple → Counter of next_word
        self._counts: Dict[Tuple, Counter] = defaultdict(Counter)
        self._vocab: set = set()
        self._total_unigrams: int = 0

        # Continuation counts for Kneser-Ney
        self._continuation: Counter = Counter()

    # ── Training ───────────────────────────────────────────────────

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\-' ]+", " ", text)
        return ["<s>"] * (self.n - 1) + text.split() + ["</s>"]

    def train_from_text(self, text: str) -> None:
        tokens = self._tokenize(text)
        self._vocab.update(tokens)

        for i in range(len(tokens) - self.n + 1):
            for order in range(1, self.n + 1):
                ctx = tuple(tokens[i: i + order - 1])
                word = tokens[i + order - 1]
                self._counts[ctx][word] += 1

        # Continuation counts (unique left contexts for each bigram)
        for i in range(1, len(tokens)):
            bigram = (tokens[i - 1], tokens[i])
            self._continuation[tokens[i]] += 1

        self._total_unigrams = sum(
            v for k, v in self._counts[()].items() if k != "<s>"
        )

    def train_from_file(self, path: str) -> None:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            logger.info(f"Training N-gram LM on {path} ({len(text)} chars)")
        else:
            logger.warning(f"Corpus file {path} not found — using built-in default corpus")
            text = DEFAULT_CORPUS
        self.train_from_text(text)
        # Also train on technical vocabulary sentences
        self.train_from_text(" ".join(TECHNICAL_VOCAB))
        logger.info(f"N-gram LM trained | vocab={len(self._vocab)} | n={self.n}")

    # ── Probability / Scoring ──────────────────────────────────────

    def prob(self, word: str, context: Tuple[str, ...]) -> float:
        """
        Kneser-Ney smoothed probability P(word | context).
        Recursively backs off to lower-order models.
        """
        word = word.lower()
        ctx  = tuple(w.lower() for w in context[-(self.n - 1):])

        count_ctx  = sum(self._counts[ctx].values())
        count_word = self._counts[ctx][word]

        if count_ctx == 0:
            # Backoff: remove oldest context token
            if len(ctx) == 0:
                # Unigram fallback: continuation probability
                cont_total = sum(self._continuation.values())
                return (self._continuation[word] + 1e-9) / (cont_total + len(self._vocab))
            return self.prob(word, ctx[1:])

        # Kneser-Ney numerator
        kn_num  = max(count_word - self.discount, 0.0)
        kn_norm = kn_num / count_ctx

        # Back-off weight λ
        n_types_followed = sum(1 for v in self._counts[ctx].values() if v > 0)
        lam = (self.discount * n_types_followed) / (count_ctx + 1e-9)

        # Lower-order probability
        lower = self.prob(word, ctx[1:]) if len(ctx) > 0 else (
            (self._continuation[word] + 1e-9) /
            (sum(self._continuation.values()) + len(self._vocab))
        )

        return kn_norm + lam * lower

    def log_prob(self, word: str, context: Tuple[str, ...]) -> float:
        return math.log(self.prob(word, context) + 1e-9)

    def logit_bias(self, word: str, context: Tuple[str, ...]) -> float:
        """
        Score to ADD to Whisper's logit for `word` given `context`.
        Technical vocabulary words get an additional bonus δ.
        """
        bias = self.alpha * self.log_prob(word, context)
        if word.lower() in TECHNICAL_VOCAB:
            bias += self.tech_bonus
        return bias

    # ── Serialisation ──────────────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"N-gram LM saved → {path}")

    @classmethod
    def load(cls, path: str) -> "NgramLM":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"N-gram LM loaded from {path}  (vocab={len(obj._vocab)})")
        return obj
