#!/usr/bin/env python3
"""
Generate speech in your cloned voice.

Supports English, Hindi (Devanagari), and Hinglish (Roman-script mix).
Language is auto-detected from the input text — Devanagari → 'hi',
Roman script (including Hinglish) → 'en' with your Indian accent from the embedding.

Usage:
    python generate.py --text "Bhai yaar sun, meeting cancel kar do" --model ./models/myvoice.pt
    python generate.py --text "यार क्या हाल है?" --model ./models/myvoice.pt
    python generate.py --text "Let's catch up later, bahut kaam hai aaj" --model ./models/myvoice.pt
"""

import argparse
import os
import sys
import time
import torch
import soundfile as sf
import numpy as np
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate speech using your cloned voice profile",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate.py --text "Bhai yaar sun, meeting cancel kar do" --model ./models/myvoice.pt
  python generate.py --text "यार क्या हाल है?" --model ./models/myvoice.pt --language hi
  python generate.py --text "Let's catch up later, bahut kaam hai aaj" --model ./models/myvoice.pt
  python generate.py --text "Hello everyone!" --model ./models/myvoice.pt --output ./out.wav --speed 0.9
        """,
    )
    p.add_argument(
        "--text", "-t",
        required=True,
        help="Text to speak. Supports English, Hindi (Devanagari), and Hinglish.",
    )
    p.add_argument(
        "--model", "-m",
        required=True,
        help="Path to your voice profile (.pt file created by create_model.py)",
    )
    p.add_argument(
        "--output", "-o",
        default=None,
        help="Output WAV file path (default: outputs/output_<timestamp>.wav)",
    )
    p.add_argument(
        "--language", "-l",
        default="auto",
        choices=["auto", "en", "hi"],
        help=(
            "Language code. 'auto' detects from script: Devanagari → hi, "
            "Roman/Hinglish → en. (default: auto)"
        ),
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Expressiveness (0.1 = robotic/stable, 1.0 = very expressive). Default: 0.7",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier. 0.8 = slower, 1.2 = faster. Default: 1.0",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto)",
    )
    return p.parse_args()


def resolve_device(arg):
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return arg


def _get_xtts_model(tts):
    if hasattr(tts, "synthesizer") and hasattr(tts.synthesizer, "tts_model"):
        return tts.synthesizer.tts_model
    if hasattr(tts, "tts_model"):
        return tts.tts_model
    raise RuntimeError(
        "Could not access XTTS model internals. "
        "Please check your TTS package version (pip install --upgrade TTS)."
    )


def generate_speech(text, model_path, output_path, language, temperature, speed, device):
    from utils.text_utils import detect_language, clean_text, split_long_text, split_by_script

    model_path = Path(model_path)
    if not model_path.exists():
        print(f"Error: voice profile not found: {model_path}", file=sys.stderr)
        print("Run: python create_model.py --audio_dir ./samples/", file=sys.stderr)
        sys.exit(1)

    # Resolve output path
    if output_path is None:
        outputs_dir = Path("./outputs")
        outputs_dir.mkdir(exist_ok=True)
        output_path = outputs_dir / f"output_{int(time.time())}.wav"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Clean and detect language
    text = clean_text(text)
    auto_detect = language == "auto"
    if auto_detect:
        lang_note = "auto-detected"
    else:
        lang_note = "specified"

    print(f"\n{'='*60}")
    print(f"  Speech Generation")
    print(f"{'='*60}")
    print(f"  Text    : {text[:80]}{'...' if len(text) > 80 else ''}")
    print(f"  Language: {'auto' if auto_detect else language} ({lang_note})")
    print(f"  Model   : {model_path.name}")
    print(f"  Device  : {device.upper()}")
    print(f"{'='*60}\n")

    # ── Load voice profile ────────────────────────────────────────────────
    print("[1/3] Loading voice profile...")
    # weights_only=False is required because we store metadata strings alongside tensors
    profile = torch.load(str(model_path), map_location=device, weights_only=False)
    gpt_cond_latent = profile["gpt_cond_latent"].to(device)
    speaker_embedding = profile["speaker_embedding"].to(device)

    # ── Load XTTS v2 ─────────────────────────────────────────────────────
    print("[2/3] Loading XTTS v2 model...")
    os.environ["COQUI_TOS_AGREED"] = "1"
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    xtts = _get_xtts_model(tts)

    # ── Generate ─────────────────────────────────────────────────────────
    print("[3/3] Generating speech...")

    # For mixed Devanagari+Roman text, synthesize each script segment separately
    # so each gets the correct language code — then stitch the audio back together.
    if auto_detect:
        segments = split_by_script(text)
    else:
        segments = split_long_text(text, max_chars=200)
        segments = [(seg, language) for seg in segments]

    SAMPLE_RATE = 24000
    silence = np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)
    audio_parts = []

    for i, (segment, seg_lang) in enumerate(segments):
        for j, chunk in enumerate(split_long_text(segment, max_chars=200)):
            label = f"[{i+1}/{len(segments)}]" if len(segments) > 1 else ""
            print(f"  {label} lang={seg_lang}  {chunk[:70]}{'...' if len(chunk) > 70 else ''}")

            out = xtts.inference(
                text=chunk,
                language=seg_lang,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=temperature,
                length_penalty=1.0,
                repetition_penalty=10.0,
                top_k=50,
                top_p=0.85,
                enable_text_splitting=True,
            )

            audio_parts.append(np.array(out["wav"], dtype=np.float32))
            audio_parts.append(silence)

    # Drop trailing silence
    if audio_parts and len(audio_parts[-1]) == len(silence):
        audio_parts.pop()

    final_audio = np.concatenate(audio_parts)

    # Apply speed adjustment (pitch-preserving time stretch)
    if abs(speed - 1.0) > 0.01:
        import librosa
        final_audio = librosa.effects.time_stretch(final_audio, rate=float(speed))

    sf.write(str(output_path), final_audio, SAMPLE_RATE)

    duration = len(final_audio) / SAMPLE_RATE
    print(f"\n{'='*60}")
    print(f"  Saved  : {output_path.resolve()}")
    print(f"  Length : {duration:.2f}s")
    print(f"{'='*60}\n")

    return str(output_path)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    generate_speech(
        text=args.text,
        model_path=args.model,
        output_path=args.output,
        language=args.language,
        temperature=args.temperature,
        speed=args.speed,
        device=device,
    )


if __name__ == "__main__":
    main()
