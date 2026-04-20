"""
pipeline.py — Speech Understanding PA-2
End-to-end orchestrator: STT → Phonetic Mapping → TTS → Adversarial Robustness
Run: python pipeline.py --input data/original_segment.wav --ref data/student_voice_ref.wav
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def parse_args():
    p = argparse.ArgumentParser(description="CS PA-2 Full Pipeline")
    p.add_argument("--input",  default="data/original_segment.wav",
                   help="Path to the source lecture WAV (original_segment.wav)")
    p.add_argument("--ref",    default="data/student_voice_ref.wav",
                   help="Path to 60-s student reference WAV (student_voice_ref.wav)")
    p.add_argument("--lrl",    default="Maithili",
                   help="Target Low-Resource Language name")
    p.add_argument("--outdir", default="outputs",
                   help="Directory for all generated artefacts")
    p.add_argument("--device", default="cpu",
                   help="Torch device: cpu | cuda | mps")
    p.add_argument("--skip_adv", action="store_true",
                   help="Skip adversarial / spoofing section (faster dev runs)")
    p.add_argument("--segment_sec", type=float, default=30.0,
                   help="Seconds of audio to process (use 600 for full 10-min)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    t0 = time.time()
    logger.info("=" * 65)
    logger.info("  Speech Understanding PA-2  —  Full Pipeline")
    logger.info("=" * 65)

    # ── Part I: STT ──────────────────────────────────────────────────
    logger.info("▶  PART I: Robust Code-Switched Transcription")
    from src.denoiser       import denoise_audio
    from src.lid            import FrameLevelLID
    from src.ngram_lm       import NgramLM
    from src.whisper_decode import ConstrainedWhisperDecoder

    denoised_path = os.path.join(args.outdir, "denoised_segment.wav")
    denoise_audio(args.input, denoised_path, segment_sec=args.segment_sec)

    lid_model = FrameLevelLID(device=args.device)
    lid_model.load_or_train(denoised_path, save_path="models/lid_model.pt")
    lid_results = lid_model.predict(denoised_path)          # list of (start_s, end_s, lang)
    lid_model.save_results(lid_results,
                           os.path.join(args.outdir, "lid_timestamps.json"))
    logger.info(f"   LID: {len(lid_results)} segments identified")

    syllabus_lm = NgramLM(n=3)
    syllabus_lm.train_from_file("data/syllabus_corpus.txt")
    syllabus_lm.save("models/ngram_lm.pkl")

    decoder = ConstrainedWhisperDecoder(
        lm=syllabus_lm, lid_results=lid_results, device=args.device
    )
    transcript = decoder.transcribe(denoised_path)
    transcript_path = os.path.join(args.outdir, "transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    logger.info(f"   Transcript saved → {transcript_path}")

    # ── Part II: Phonetic Mapping & Translation ───────────────────────
    logger.info("▶  PART II: Phonetic Mapping & Translation")
    from src.g2p_hinglish  import HinglishG2P
    from src.translator    import LRLTranslator

    g2p = HinglishG2P()
    ipa_string = g2p.convert(transcript)
    ipa_path = os.path.join(args.outdir, "ipa_output.txt")
    with open(ipa_path, "w", encoding="utf-8") as f:
        f.write(ipa_string)
    logger.info(f"   IPA string saved → {ipa_path}")

    translator = LRLTranslator(target_lang=args.lrl,
                               corpus_path="data/lrl_parallel_corpus.json")
    lrl_text = translator.translate(transcript)
    lrl_path = os.path.join(args.outdir, "lrl_transcript.txt")
    with open(lrl_path, "w", encoding="utf-8") as f:
        f.write(lrl_text)
    logger.info(f"   LRL transcript saved → {lrl_path}")

    # ── Part III: Zero-Shot Voice Cloning ─────────────────────────────
    logger.info("▶  PART III: Zero-Shot Cross-Lingual Voice Cloning")
    from src.speaker_embed  import SpeakerEmbedder
    from src.prosody_warp   import ProsodyWarper
    from src.tts_vits       import VITSCloner

    embedder = SpeakerEmbedder(device=args.device)
    spk_embedding = embedder.extract(args.ref)
    embed_path = os.path.join(args.outdir, "speaker_embedding.npy")
    embedder.save(spk_embedding, embed_path)
    logger.info(f"   Speaker embedding ({spk_embedding.shape}) → {embed_path}")

    warper = ProsodyWarper()
    warped_f0, warped_energy = warper.warp(
        source_wav=denoised_path,
        ref_wav=args.ref
    )
    warper.save(warped_f0, warped_energy,
                os.path.join(args.outdir, "prosody_warped.npz"))
    logger.info("   Prosody DTW warping complete")

    cloner = VITSCloner(device=args.device)
    output_wav = os.path.join(args.outdir, "output_LRL_cloned.wav")
    cloner.synthesize(
        text=lrl_text,
        speaker_embedding=spk_embedding,
        f0_contour=warped_f0,
        energy_contour=warped_energy,
        out_path=output_wav,
        sample_rate=22050,
    )
    logger.info(f"   Cloned audio saved → {output_wav}")

    # ── Evaluation ────────────────────────────────────────────────────
    logger.info("▶  EVALUATION METRICS")
    from src.evaluate import Evaluator
    ev = Evaluator()
    metrics = ev.run_all(
        original_wav=denoised_path,
        cloned_wav=output_wav,
        ref_wav=args.ref,
        transcript=transcript,
        lid_results=lid_results,
    )
    ev.print_report(metrics)
    ev.save_json(metrics, os.path.join(args.outdir, "eval_metrics.json"))

    # ── Part IV: Adversarial & Spoofing ───────────────────────────────
    if not args.skip_adv:
        logger.info("▶  PART IV: Adversarial Robustness & Spoofing Detection")
        from src.anti_spoof  import AntiSpoofCM
        from src.adversarial import AdversarialProber

        cm = AntiSpoofCM(device=args.device)
        cm.train_and_eval(
            bona_fide_wav=args.ref,
            spoof_wav=output_wav,
            save_path="models/anti_spoof_cm.pt",
        )

        adv = AdversarialProber(lid_model=lid_model, device=args.device)
        epsilon = adv.find_min_epsilon(
            wav_path=denoised_path,
            target_lang="English",
            snr_floor_db=40.0,
        )
        logger.info(f"   Min adversarial ε (SNR>40dB) = {epsilon:.6f}")
        adv.save_perturbed(os.path.join(args.outdir, "adv_perturbed_5s.wav"))

    elapsed = time.time() - t0
    logger.info("=" * 65)
    logger.info(f"  Pipeline complete in {elapsed:.1f}s")
    logger.info(f"  All outputs in: {os.path.abspath(args.outdir)}/")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
