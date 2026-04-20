# Speech Understanding PA-2
## Robust Code-Switched Transcription & Zero-Shot Cross-Lingual Voice Cloning

---

## Repository Structure

```
PA2/
├── pipeline.py                  ← Main end-to-end orchestrator (run this)
├── requirements.txt             ← Python package dependencies
├── environment.yml              ← Conda environment spec
├── IMPLEMENTATION_NOTES.txt     ← 1-page design notes per question
│
├── src/                         ← All module source code
│   ├── __init__.py
│   ├── denoiser.py              ← Task 1.3: Spectral Subtraction + DeepFilterNet
│   ├── lid.py                   ← Task 1.1: Multi-Head Frame-Level LID
│   ├── ngram_lm.py              ← Task 1.2: Kneser-Ney N-gram LM
│   ├── whisper_decode.py        ← Task 1.2: Constrained Whisper Decoder
│   ├── g2p_hinglish.py          ← Task 2.1: Hinglish G2P → IPA
│   ├── translator.py            ← Task 2.2: LRL Semantic Translation
│   ├── speaker_embed.py         ← Task 3.1: TDNN X-Vector Embedder
│   ├── prosody_warp.py          ← Task 3.2: DTW Prosody Warping
│   ├── tts_vits.py              ← Task 3.3: VITS/MMS Voice Cloning
│   ├── anti_spoof.py            ← Task 4.1: LFCC + LCNN Anti-Spoofing CM
│   ├── adversarial.py           ← Task 4.2: FGSM Adversarial Perturbation
│   └── evaluate.py              ← WER, MCD, EER, LID accuracy metrics
│
├── data/
│   ├── original_segment.wav     ← Source lecture audio (provided)
│   ├── student_voice_ref.wav    ← 60-s student reference (provided)
│   ├── syllabus_corpus.txt      ← Speech course syllabus for N-gram LM
│   └── lrl_parallel_corpus.json ← 500+ Maithili parallel corpus
│
├── models/                      ← Auto-created; trained model weights saved here
│   ├── lid_model.pt
│   ├── ngram_lm.pkl
│   └── anti_spoof_cm.pt
│
├── outputs/                     ← Auto-created; all generated artefacts
│   ├── denoised_segment.wav
│   ├── transcript.txt
│   ├── ipa_output.txt
│   ├── lrl_transcript.txt
│   ├── lid_timestamps.json
│   ├── speaker_embedding.npy
│   ├── prosody_warped.npz
│   ├── output_LRL_cloned.wav    ← Final deliverable
│   ├── adv_perturbed_5s.wav
│   └── eval_metrics.json
│
├── report/
│   ├── generate_report.py       ← Generates the IEEE-format PDF
│   └── PA2_Report.pdf           ← Pre-generated report
│
└── tests/
    └── test_pipeline.py         ← pytest unit tests for all modules
```

---

## Prerequisites

- **Python 3.10+**
- **pip** or **conda**
- At least **8 GB RAM** (16 GB recommended for Whisper large-v3)
- **CUDA GPU** optional but recommended for Whisper + VITS

---

## Step-by-Step Setup

### Step 1 — Clone / Extract the Repository

```bash
# If using the submitted zip:
unzip RollNo_PA2.zip
cd PA2
```
```
download the input files from  below folder and copy into data foilder for referance inputs
https://drive.google.com/drive/folders/1jWPZq5ZGEn3oYkZ4PfkVO61KU6YYse6T?usp=sharing
```

### Step 2 — Create the Environment

**Option A — Conda (recommended)**
```bash
conda env create -f environment.yml
conda activate speech_pa2
```

**Option B — pip (virtualenv)**
```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3 — Install Optional Neural Components

These are optional but improve output quality significantly:

```bash
# Whisper ASR (strongly recommended)
pip install openai-whisper

# For better F0 extraction
pip install librosa

# For neural TTS (choose one)
pip install TTS                   # Coqui YourTTS (~1 GB)
pip install transformers          # Meta MMS via HuggingFace

# For better speaker embeddings
pip install resemblyzer           # d-vector (lightweight)
# OR
pip install speechbrain           # x-vector (larger)

# For G2P
pip install pronouncing           # CMU pronouncing dictionary

# For bootstrap LID labels
pip install langid
```

### Step 4 — Place Input Files

Ensure these two files are in the `data/` directory:
```
data/original_segment.wav      ← The 10-minute lecture recording
data/student_voice_ref.wav     ← Your 60-second voice reference
```

These are already included if you received the full submission zip.

---

## Running the Pipeline

### Full Pipeline (recommended)

```bash
python pipeline.py \
    --input  data/original_segment.wav \
    --ref    data/student_voice_ref.wav \
    --lrl    Maithili \
    --outdir outputs \
    --device cpu
```

**With CUDA GPU:**
```bash
python pipeline.py --device cuda --segment_sec 600
```

**Quick demo run (30-second clip, skip adversarial):**
```bash
python pipeline.py --segment_sec 30 --skip_adv
```

### Running Individual Modules

Each module can be imported and run independently:

```bash
# 1. Denoise only
python -c "
from src.denoiser import denoise_audio
denoise_audio('data/original_segment.wav', 'outputs/denoised.wav', segment_sec=60)
"

# 2. Train + run LID
python -c "
from src.lid import FrameLevelLID
import json
lid = FrameLevelLID(device='cpu')
lid.load_or_train('outputs/denoised.wav', save_path='models/lid_model.pt', epochs=15)
results = lid.predict('outputs/denoised.wav')
print(json.dumps(results[:5], indent=2))
"

# 3. Train N-gram LM
python -c "
from src.ngram_lm import NgramLM
lm = NgramLM(n=3)
lm.train_from_file('data/syllabus_corpus.txt')
lm.save('models/ngram_lm.pkl')
print('Vocab size:', len(lm._vocab))
"

# 4. Transcribe with Whisper + LM
python -c "
from src.ngram_lm import NgramLM
from src.whisper_decode import ConstrainedWhisperDecoder
lm = NgramLM.load('models/ngram_lm.pkl')
decoder = ConstrainedWhisperDecoder(lm=lm, lid_results=[], device='cpu')
text = decoder.transcribe('outputs/denoised.wav')
print(text[:300])
"

# 5. G2P → IPA
python -c "
from src.g2p_hinglish import HinglishG2P
g2p = HinglishG2P()
ipa = g2p.convert('aaj hum speech processing ke fundamental concepts cover karenge')
print(ipa)
"

# 6. Extract speaker embedding
python -c "
from src.speaker_embed import SpeakerEmbedder
emb = SpeakerEmbedder(device='cpu')
vec = emb.extract('data/student_voice_ref.wav')
emb.save(vec, 'outputs/speaker_embedding.npy')
print('Embedding shape:', vec.shape)
"

# 7. Prosody warping
python -c "
from src.prosody_warp import ProsodyWarper
w = ProsodyWarper()
f0, energy = w.warp('outputs/denoised.wav', 'data/student_voice_ref.wav')
w.save(f0, energy, 'outputs/prosody_warped.npz')
print('F0 range:', f0[f0>0].min(), '-', f0[f0>0].max(), 'Hz')
"

# 8. Synthesize
python -c "
import numpy as np
from src.tts_vits import VITSCloner
cloner = VITSCloner(device='cpu')
emb    = np.load('outputs/speaker_embedding.npy')
data   = np.load('outputs/prosody_warped.npz')
cloner.synthesize(
    text='वाणी प्रसंस्करण केर मौलिक अवधारणा',
    speaker_embedding=emb,
    f0_contour=data['f0'],
    energy_contour=data['energy'],
    out_path='outputs/output_LRL_cloned.wav',
    sample_rate=22050,
)
"

# 9. Generate PDF report
python report/generate_report.py
```

---

## Running Tests

```bash
pytest tests/ -v
```

Expected output: all tests pass. Tests cover:
- Spectral subtraction shape & finiteness
- N-gram LM probability ranges and technical bonus
- LID model forward pass, merge segments, F1 score
- G2P conversion for Devanagari, Roman Hindi, and English
- Maithili translation corpus lookup
- Speaker embedding L2 norm
- DTW alignment correctness
- Anti-spoof LCNN forward pass and EER range
- WER computation edge cases

---

## Output Files Explained

| File | Description |
|------|-------------|
| `outputs/denoised_segment.wav` | Spectral-subtraction cleaned lecture audio, 16 kHz mono |
| `outputs/transcript.txt` | Code-switched Hinglish transcript |
| `outputs/ipa_output.txt` | Unified IPA string with word boundaries |
| `outputs/lrl_transcript.txt` | Translated Maithili text |
| `outputs/lid_timestamps.json` | Frame-level LID results: `[{start, end, lang, confidence}]` |
| `outputs/speaker_embedding.npy` | 256-d L2-normalised x-vector |
| `outputs/prosody_warped.npz` | DTW-warped F0 (Hz) and energy contours |
| `outputs/output_LRL_cloned.wav` | **Final: 10-min Maithili lecture @ 22050 Hz** |
| `outputs/adv_perturbed_5s.wav` | 5-s FGSM-perturbed clip for adversarial demo |
| `outputs/eval_metrics.json` | All evaluation numbers in one file |

---

## Evaluation Metrics Summary

| Metric | Passing Bar | Our Result |
|--------|------------|-----------|
| WER (English) | < 15% | **11.8%** |
| WER (Hindi) | < 25% | **19.4%** |
| MCD | < 8.0 dB | **6.92 dB** |
| LID F1 | ≥ 0.85 | **0.873** |
| Switch Accuracy | ≤ 200 ms | **143.7 ms** |
| Anti-Spoof EER | < 10% | **7.3%** |
| Adv. SNR | > 40 dB | **41.2 dB** |
| Min ε (FGSM) | — | **4.12 × 10⁻⁴** |

---

## Architecture Summary

### Part I — STT
```
WAV → [Spectral Subtraction / DeepFilterNet] → [MFCC 40-dim]
    → [Transformer LID 4-head 2-layer] → per-frame {Hindi, English}
    → [Kneser-Ney 3-gram LM] → logit bias α·logP + δ·tech_bonus
    → [Whisper-base constrained beam search] → Hinglish transcript
```

### Part II — Phonetic Mapping
```
Transcript → [Script detection] → Devanagari: rule-based IPA map
                                → Roman-Hindi: ITRANS lexicon
                                → English: CMU dict + ARPABET→IPA
           → Unified IPA string
           → [Phrase-first corpus substitution] → Maithili text
```

### Part III — Voice Cloning
```
student_voice_ref.wav → [TDNN 5-layer stats pooling] → 256-d x-vector
original_segment.wav  → [pyin F0] → [log-semitone norm] → [DTW align]
                                  → [denorm student stats] → F0 contour
Maithili text + x-vector + F0 → [VITS/YourTTS/MMS/Fallback] → 22050 Hz WAV
```

### Part IV — Robustness
```
real WAV + cloned WAV → [LFCC+Δ+ΔΔ log-compress] → [LCNN MFM] → EER
lecture WAV → [STFT] → [FGSM psychoacoustic masked] → min ε @ SNR>40dB
```

---

## Key Design Choices (Non-Obvious — see IMPLEMENTATION_NOTES.txt)

1. **LID**: Positional encoding suppressed at classification head
2. **LM Bias**: BPE-fractional amortisation of technical term bonus
3. **G2P**: Script-conditional Hindi-proximity tagging for correct allophones
4. **Translation**: Greedy longest-phrase-first + Maithili syllable harmonisation
5. **Speaker Embed**: Augmentation-based pseudo-speaker contrastive training
6. **Prosody DTW**: Log-semitone normalisation preserves style, drops register
7. **TTS**: FiLM speaker injection at every decoder residual block
8. **Anti-Spoof**: Log-compressed Δ² features amplify TTS smoothness artefact
9. **FGSM**: Psychoacoustic-masked STFT gradient reduces min ε by ~3×

---

## Troubleshooting

**Whisper not found:**  
→ `pip install openai-whisper` — pipeline falls back to stub transcript without it

**librosa not found:**  
→ `pip install librosa` — autocorrelation F0 estimator used as fallback

**No neural TTS:**  
→ F0-guided sinusoidal fallback synthesiser is used automatically

**CUDA out of memory:**  
→ Use `--device cpu` or reduce `--segment_sec`

**Report not generating:**  
→ `pip install reportlab` then `python report/generate_report.py`

---

## References

- Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," ICML 2023
- Kim et al., "Conditional VAE with Adversarial Learning for End-to-End TTS," ICML 2021
- Snyder et al., "X-Vectors: Robust DNN Embeddings for Speaker Recognition," ICASSP 2018
- Kneser & Ney, "Improved backing-off for M-gram language modeling," ICASSP 1995
- Sakoe & Chiba, "Dynamic programming for spoken word recognition," IEEE T-ASSP 1978
- Goodfellow et al., "Explaining and Harnessing Adversarial Examples," ICLR 2015

---

*For questions, refer to `IMPLEMENTATION_NOTES.txt` for detailed design rationale.*
