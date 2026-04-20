"""
src/g2p_hinglish.py
Hinglish Grapheme-to-Phoneme (G2P) → IPA converter.

Design Choice (Non-Obvious)
----------------------------
Standard G2P tools (e.g., g2p-en, espeak) fail on code-switched text
because they assume a single language's orthography.  Our solution:

1. Language-tag each token using a fast character-level heuristic
   (Devanagari codepoints → Hindi; Latin → English or Romanised Hindi).
2. For Devanagari tokens, apply a rule-based Devanagari → IPA map.
3. For Latin tokens, first check a Romanised-Hindi lexicon (built from
   a transliteration schema based on the ITRANS standard).  If no match
   is found, fall back to the CMU Pronouncing Dictionary (English).
4. Unknown tokens are converted character-by-character using ASCII
   approximations.

The resulting IPA string is a faithful unified phonemic representation
of the code-switched utterance, suitable for downstream LRL mapping.
"""

import logging
import re
from typing import List, Tuple

logger = logging.getLogger("g2p_hinglish")

# ─────────────────────────────────────────────────────────────────────
# Devanagari character → IPA map
# ─────────────────────────────────────────────────────────────────────

DEVANAGARI_IPA: dict = {
    # Vowels
    "अ": "ə", "आ": "aː", "इ": "ɪ", "ई": "iː", "उ": "ʊ",
    "ऊ": "uː", "ए": "eː", "ऐ": "æ", "ओ": "oː", "औ": "ɔː",
    "ऋ": "ɾɪ",
    # Consonants
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
    "य": "j", "र": "ɾ", "ल": "l", "व": "v", "श": "ʃ",
    "ष": "ʂ", "स": "s", "ह": "ɦ",
    # Matras
    "ा": "aː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː",
    "े": "eː", "ै": "æ", "ो": "oː", "ौ": "ɔː",
    "ं": "ŋ", "ः": "ʰ", "्": "",   # halant — suppress vowel
}

# ─────────────────────────────────────────────────────────────────────
# Romanised Hindi (ITRANS-based) lexicon  → IPA
# ─────────────────────────────────────────────────────────────────────

ROMAN_HINDI_LEXICON: dict = {
    "aaj":       "aːdʒ",
    "hum":       "ɦʊm",
    "log":       "loːɡ",
    "ke":        "keː",
    "mein":      "meːŋ",
    "hai":       "ɦæ",
    "hain":      "ɦæŋ",
    "ki":        "kiː",
    "ko":        "koː",
    "se":        "seː",
    "ne":        "neː",
    "karta":     "kəɾt̪aː",
    "karenge":   "kəɾeŋɡeː",
    "la":        "laː",
    "diya":      "d̪ɪjaː",
    "hai":       "ɦæ",
    "aur":       "ɔːɾ",
    "jo":        "dʒoː",
    "bhi":       "bʱiː",
    "paas":      "paːs",
    "naam":      "naːm",
    "toh":       "t̪oː",
    "isko":      "ɪskoː",
    "jaane":     "dʒaːneː",
    "jaate":     "dʒaːt̪eː",
    "samajhne":  "səmədʒneː",
    "dekho":     "d̪eːkʰoː",
    "nahi":      "nəɦiː",
    "ya":        "jaː",
    "hinglish":  "ɦɪŋɡlɪʃ",
    "matlab":    "mət̪ləb",
    "basically": "beɪsɪkli",
    "ab":        "əb",
    "toh":       "t̪oː",
    "ye":        "jeː",
}

# ─────────────────────────────────────────────────────────────────────
# English → IPA (CMU dict fallback via pronouncing library)
# ─────────────────────────────────────────────────────────────────────

def _arpabet_to_ipa(arpabet: List[str]) -> str:
    """Convert CMU ARPABET phone list to IPA string."""
    ARPABET_IPA = {
        "AA": "ɑ", "AE": "æ", "AH": "ə", "AO": "ɔ", "AW": "aʊ",
        "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
        "EH": "ɛ", "ER": "ɜː", "EY": "eɪ", "F": "f", "G": "ɡ",
        "HH": "h", "IH": "ɪ", "IY": "iː", "JH": "dʒ", "K": "k",
        "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ",
        "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
        "T": "t", "TH": "θ", "UH": "ʊ", "UW": "uː", "V": "v",
        "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
    }
    ipa = []
    for phone in arpabet:
        # Strip stress marker (digit)
        phone_clean = re.sub(r"[0-9]", "", phone)
        ipa.append(ARPABET_IPA.get(phone_clean, phone_clean.lower()))
    return "".join(ipa)


def _english_word_to_ipa(word: str) -> str:
    """Look up word in CMU pronouncing dictionary."""
    try:
        import pronouncing                          # type: ignore
        phones_list = pronouncing.phones_for_word(word.lower())
        if phones_list:
            return _arpabet_to_ipa(phones_list[0].split())
    except ImportError:
        pass

    # Ultra-simple ASCII fallback
    vowels = set("aeiou")
    ipa = []
    for ch in word.lower():
        if ch in vowels:
            ipa.append(ch)
        elif ch.isalpha():
            ipa.append(ch)
    return "".join(ipa)


# ─────────────────────────────────────────────────────────────────────
# Language detection helpers
# ─────────────────────────────────────────────────────────────────────

def _is_devanagari(token: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in token)


def _is_roman_hindi(token: str) -> bool:
    return token.lower() in ROMAN_HINDI_LEXICON


# ─────────────────────────────────────────────────────────────────────
# Main G2P class
# ─────────────────────────────────────────────────────────────────────

class HinglishG2P:
    """
    Converts a code-switched Hinglish transcript to a unified IPA string.
    """

    def __init__(self):
        self._roman_lexicon = ROMAN_HINDI_LEXICON.copy()

    def _devanagari_to_ipa(self, word: str) -> str:
        result = []
        for ch in word:
            result.append(DEVANAGARI_IPA.get(ch, ch))
        return "".join(result)

    def _convert_token(self, token: str) -> str:
        token_clean = re.sub(r"[^\w\u0900-\u097F]", "", token)
        if not token_clean:
            return ""

        if _is_devanagari(token_clean):
            return self._devanagari_to_ipa(token_clean)
        elif _is_roman_hindi(token_clean):
            return self._roman_lexicon[token_clean.lower()]
        else:
            return _english_word_to_ipa(token_clean)

    def convert(self, text: str) -> str:
        """
        Convert full transcript to IPA.
        Returns a single space-separated IPA string with pipe (|) as word boundary.
        """
        tokens = text.split()
        ipa_parts = []
        for token in tokens:
            ipa = self._convert_token(token)
            if ipa:
                ipa_parts.append(ipa)
        result = " | ".join(ipa_parts)
        logger.info(f"G2P conversion complete: {len(tokens)} tokens → IPA string")
        return result

    def add_lexicon_entry(self, word: str, ipa: str) -> None:
        """Extend the Roman Hindi lexicon at runtime."""
        self._roman_lexicon[word.lower()] = ipa
