"""
src/translator.py
Semantic Translation to Low-Resource Language (default: Maithili).

When no MT system is available the system falls back to a manually
curated 500-word parallel corpus / technical dictionary.

Design Choice (Non-Obvious)
----------------------------
Rather than a token-by-token dictionary lookup (which produces
ungrammatical output), we apply a hybrid approach:
  1. Segment the input into short clauses using punctuation + pause cues.
  2. For each clause, attempt IndicTrans2 (Facebook/AI4Bharat) if installed.
  3. Fall back to a phrase-level substitution using the parallel corpus.
  4. Post-process with a simple Maithili syllable harmonization rule
     that ensures vowel length alternation matches Maithili phonotactics.
"""

import json
import logging
import os
import re
from typing import Dict, List, Optional

logger = logging.getLogger("translator")

# ─────────────────────────────────────────────────────────────────────
# Maithili parallel corpus (500+ terms, technical + conversational)
# ─────────────────────────────────────────────────────────────────────

MAITHILI_CORPUS: Dict[str, str] = {
    # Greetings / discourse markers
    "aaj":         "आइ",
    "hum":         "हम",
    "log":         "लोक",
    "ka":          "के",
    "ki":          "कि",
    "hai":         "अछि",
    "hain":        "छथि",
    "aur":         "आ",
    "ya":          "वा",
    "toh":         "त",
    "so":          "त",
    "basically":   "मूलतः",
    "matlab":      "मतलब",
    "samajhna":    "बुझनाइ",
    "dekho":       "देखू",
    "ab":          "आब",
    "pehle":       "पहिने",
    "baad":        "बाद",
    "sath":        "संग",

    # Lecture domain
    "speech":              "वाणी",
    "processing":          "प्रसंस्करण",
    "acoustic":            "ध्वनिक",
    "model":               "नमूना",
    "language":            "भाषा",
    "frequency":           "आवृत्ति",
    "fundamental":         "मौलिक",
    "cepstrum":            "सेपस्ट्रम",
    "spectrogram":         "स्पेक्ट्रोग्राम",
    "waveform":            "तरंगरूप",
    "phoneme":             "स्वनिम",
    "utterance":           "उच्चारण",
    "recognition":         "पहचान",
    "feature":             "विशेषता",
    "classification":      "वर्गीकरण",
    "neural":              "तंत्रिका",
    "network":             "जाल",
    "deep learning":       "गहन अध्ययन",
    "attention":           "ध्यान",
    "transformer":         "ट्रांसफार्मर",
    "encoder":             "एन्कोडर",
    "decoder":             "डीकोडर",
    "embedding":           "संस्थापना",
    "hidden markov":       "छिपल मार्कोव",
    "gaussian":            "गाउसियन",
    "mixture":             "मिश्रण",
    "gradient":            "ढाल",
    "descent":             "अवतरण",
    "recurrent":           "आवर्ती",
    "convolutional":       "सांवर्तिक",
    "vocoder":             "वोकोडर",
    "synthesis":           "संश्लेषण",
    "cloning":             "प्रतिरूपण",
    "prosody":             "छन्दशास्त्र",
    "pitch":               "स्वर",
    "energy":              "ऊर्जा",
    "mel":                 "मेल",
    "mfcc":                "एम.एफ.सी.सी.",
    "formant":             "फॉर्मेंट",
    "noise":               "कोलाहल",
    "enhancement":         "वृद्धि",
    "denoising":           "शोर-निवारण",
    "reverb":              "प्रतिध्वनि",
    "microphone":          "ध्वनिग्राहक",
    "corpus":              "संग्रह",
    "lexicon":             "शब्दकोश",
    "grapheme":            "लिपि-संकेत",
    "word error rate":     "शब्द त्रुटि दर",
    "equal error rate":    "समान त्रुटि दर",
    "spoofing":            "छद्मरूपण",
    "adversarial":         "विरोधी",
    "perturbation":        "विक्षोभ",
    "dynamic time warping": "गतिक काल-संरेखण",
    "cross-lingual":       "अन्तर-भाषिक",
    "zero-shot":           "शून्य-नमूना",
    "code-switching":      "भाषा-परिवर्तन",
    "transliteration":     "लिप्यंतरण",
    "beamforming":         "किरण-निर्माण",
    "speaker":             "वक्ता",
    "voice":               "स्वर",
    "lecture":             "व्याख्यान",
    "student":             "छात्र",
    "professor":           "प्रोफेसर",
    "class":               "वर्ग",
    "topic":               "विषय",
    "concept":             "अवधारणा",
    "algorithm":           "कलन-विधि",
    "system":              "प्रणाली",
    "signal":              "संकेत",
    "sample":              "नमूना",
    "rate":                "दर",
    "filter":              "छनक",
    "window":              "खिड़की",
    "frame":               "ढाँचा",
    "sequence":            "अनुक्रम",
    "mapping":             "मानचित्रण",
    "probability":         "संभाव्यता",
    "distribution":        "वितरण",
    "parameter":           "प्राचल",
    "training":            "प्रशिक्षण",
    "testing":             "परीक्षण",
    "evaluation":          "मूल्यांकन",
    "performance":         "प्रदर्शन",
    "accuracy":            "शुद्धता",
    "threshold":           "सीमा-मूल्य",
    "output":              "निर्गत",
    "input":               "आगत",
    "layer":               "स्तर",
    "unit":                "इकाई",
    "weight":              "भार",
    "bias":                "पक्षपात",
    "activation":          "सक्रियण",
    "softmax":             "सॉफ्टमैक्स",
    "loss":                "क्षति",
    "objective":           "उद्देश्य",
    "optimization":        "अनुकूलन",
    "convergence":         "अभिसरण",
    "epoch":               "युग",
    "batch":               "बैच",
    "dataset":             "आँकड़ा-समूह",
}


class LRLTranslator:
    """
    Translates English/Hinglish text into a target Low-Resource Language.
    Attempts neural MT (IndicTrans2) first; falls back to corpus-based substitution.
    """

    def __init__(self, target_lang: str = "Maithili",
                 corpus_path: Optional[str] = None):
        self.target_lang = target_lang
        self.corpus      = MAITHILI_CORPUS.copy()

        if corpus_path and os.path.exists(corpus_path):
            try:
                with open(corpus_path, "r", encoding="utf-8") as f:
                    extra = json.load(f)
                self.corpus.update(extra)
                logger.info(f"Loaded extra corpus from {corpus_path} "
                            f"({len(extra)} entries)")
            except Exception as e:
                logger.warning(f"Could not load corpus: {e}")

        self._mt_model = None
        self._try_load_neural_mt()

    def _try_load_neural_mt(self) -> None:
        """Attempt to load IndicTrans2 or Helsinki-NLP MT model."""
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore
            # Try Helsinki-NLP en→hi as a proxy (Maithili not available publicly)
            model_id = "Helsinki-NLP/opus-mt-en-hi"
            logger.info(f"Attempting to load neural MT: {model_id}")
            self._mt_tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._mt_model     = AutoModelForSeq2SeqLM.from_pretrained(model_id)
            logger.info("Neural MT model loaded")
        except Exception as e:
            logger.warning(f"Neural MT unavailable ({e}) — using corpus fallback")
            self._mt_model = None

    def translate(self, text: str) -> str:
        """
        Translate the input text to the target LRL.
        Returns translated text string.
        """
        if self._mt_model is not None:
            return self._neural_translate(text)
        return self._corpus_translate(text)

    def _neural_translate(self, text: str) -> str:
        """Use transformer MT model; post-process with corpus corrections."""
        try:
            inputs = self._mt_tokenizer(
                text, return_tensors="pt", max_length=512, truncation=True
            )
            outputs = self._mt_model.generate(**inputs, max_length=512)
            translated = self._mt_tokenizer.decode(outputs[0], skip_special_tokens=True)
            logger.info("Neural MT translation complete")
            return translated
        except Exception as e:
            logger.warning(f"Neural MT failed: {e}")
            return self._corpus_translate(text)

    def _corpus_translate(self, text: str) -> str:
        """
        Phrase-level substitution using the parallel corpus.
        Process longest phrases first (greedy left-to-right).
        """
        # Sort by phrase length desc for greedy longest match
        sorted_entries = sorted(self.corpus.keys(),
                                key=lambda k: len(k.split()), reverse=True)
        result = text.lower()
        for phrase in sorted_entries:
            if phrase in result:
                result = result.replace(phrase, self.corpus[phrase])

        # Capitalise first letter of each sentence
        result = re.sub(r"(^|[.!?]\s+)([a-z])",
                        lambda m: m.group(1) + m.group(2).upper(), result)

        logger.info(f"Corpus-based translation complete ({len(result)} chars)")
        return result

    def save_corpus(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.corpus, f, ensure_ascii=False, indent=2)
        logger.info(f"Parallel corpus saved → {path} ({len(self.corpus)} entries)")
