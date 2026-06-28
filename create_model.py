#!/usr/bin/env python3
"""
Create a voice profile from your audio recordings.

The voice profile captures your unique vocal characteristics — accent, tone,
rhythm, dialect — so they can be used to generate new speech that sounds like you.
No training is needed; extraction takes a few seconds on GPU.

Usage:
    python create_model.py --audio_dir ./samples/
    python create_model.py --audio_dir ./samples/ --model_name divyam
    python create_model.py --audio_dir ./my_recordings/ --model_name myvoice --output_dir ./models/
"""

import argparse
import os
import sys
import shutil
import torch
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="Create a voice cloning profile from your audio samples",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python create_model.py --audio_dir ./samples/
  python create_model.py --audio_dir ./samples/ --model_name divyam
  python create_model.py --audio_dir ./recordings/ --model_name myvoice --output_dir ./models/
        """,
    )
    p.add_argument(
        "--audio_dir", "-i",
        required=True,
        help="Directory with your voice recordings (MP3, WAV, FLAC, M4A, OGG, etc.)",
    )
    p.add_argument(
        "--model_name", "-n",
        default="myvoice",
        help="Name for your voice profile (default: myvoice)",
    )
    p.add_argument(
        "--output_dir", "-o",
        default="./models",
        help="Where to save the voice profile (default: ./models)",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto — uses CUDA if available)",
    )
    return p.parse_args()


def resolve_device(arg):
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return arg


def _get_xtts_model(tts):
    """Extract the underlying XTTS model from the TTS wrapper."""
    if hasattr(tts, "synthesizer") and hasattr(tts.synthesizer, "tts_model"):
        return tts.synthesizer.tts_model
    if hasattr(tts, "tts_model"):
        return tts.tts_model
    raise RuntimeError(
        "Could not access XTTS model internals. "
        "Please check your TTS package version (pip install --upgrade TTS)."
    )


def create_voice_profile(audio_dir, model_name, output_dir, device):
    from utils.audio_utils import prepare_reference_files

    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not audio_dir.exists():
        print(f"Error: audio directory not found: {audio_dir}", file=sys.stderr)
        sys.exit(1)

    temp_dir = output_dir / f".{model_name}_tmp"

    try:
        print(f"\n{'='*60}")
        print(f"  Voice Profile Creation")
        print(f"{'='*60}")
        print(f"  Source   : {audio_dir.resolve()}")
        print(f"  Profile  : {(output_dir / model_name).resolve()}.pt")
        print(f"  Device   : {device.upper()}")
        print(f"{'='*60}\n")

        # ── Step 1: Preprocess audio ──────────────────────────────────────
        print("[1/3] Preprocessing audio files...")
        ref_files, total_duration = prepare_reference_files(audio_dir, temp_dir)

        if total_duration < 30:
            print(
                f"\n  Warning: only {total_duration:.0f}s of speech found.\n"
                "  For best quality, use 5–30 minutes of clear, varied recordings.\n"
            )

        # ── Step 2: Load XTTS v2 ─────────────────────────────────────────
        print("\n[2/3] Loading XTTS v2 model (downloads ~1.8 GB on first run)...")
        os.environ["COQUI_TOS_AGREED"] = "1"

        from TTS.api import TTS
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        xtts = _get_xtts_model(tts)

        # ── Step 3: Extract speaker embedding ────────────────────────────
        print(f"\n[3/3] Extracting voice profile from {len(ref_files)} file(s)...")

        gpt_cond_latent, speaker_embedding = xtts.get_conditioning_latents(
            audio_path=ref_files,
            gpt_cond_len=30,
            gpt_cond_chunk_len=4,
            max_ref_length=60,
            sound_norm_refs=False,
        )

        out_path = output_dir / f"{model_name}.pt"
        torch.save(
            {
                "gpt_cond_latent": gpt_cond_latent.cpu(),
                "speaker_embedding": speaker_embedding.cpu(),
                "model_name": model_name,
                "audio_files_count": len(ref_files),
                "total_duration_s": total_duration,
            },
            str(out_path),
        )

        print(f"\n{'='*60}")
        print(f"  Voice profile saved: {out_path}")
        print(f"  Audio processed    : {total_duration:.1f}s from {len(ref_files)} file(s)")
        print(f"{'='*60}")
        print(f"\nGenerate speech with:")
        print(f'  python generate.py --text "Bhai yaar kya scene hai?" --model {out_path}')
        print()

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    create_voice_profile(args.audio_dir, args.model_name, args.output_dir, device)


if __name__ == "__main__":
    main()
