#!/usr/bin/env bash
# setup.sh — one-time installation for VoiceClone Hinglish
set -e

echo ""
echo "========================================"
echo "  VoiceClone Hinglish — Setup"
echo "========================================"
echo ""

# ── Python version check ──────────────────────────────────────────────────────
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
    echo "Error: Python 3 not found. Install Python 3.9+ and retry."
    exit 1
fi
PY_VER=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python $PY_VER detected."

# ── ffmpeg check (needed by pydub for MP3/M4A/AAC) ───────────────────────────
if ! command -v ffmpeg &>/dev/null; then
    echo ""
    echo "ffmpeg not found — installing..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get update -qq && sudo apt-get install -y ffmpeg
    elif command -v dnf &>/dev/null; then
        sudo dnf install -y ffmpeg
    elif command -v brew &>/dev/null; then
        brew install ffmpeg
    else
        echo "Could not auto-install ffmpeg."
        echo "Please install it manually: https://ffmpeg.org/download.html"
        echo "Without ffmpeg, only WAV and FLAC inputs will work."
    fi
else
    echo "ffmpeg found: $(ffmpeg -version 2>&1 | head -1)"
fi

# ── Virtual environment ───────────────────────────────────────────────────────
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    $PYTHON -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip --quiet

# ── PyTorch (CUDA or CPU) ─────────────────────────────────────────────────────
echo ""
if command -v nvidia-smi &>/dev/null; then
    echo "NVIDIA GPU detected. Installing PyTorch with CUDA 12.1..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121 --quiet
else
    echo "No NVIDIA GPU found. Installing CPU PyTorch (inference will be slower)..."
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
fi

# ── Remaining dependencies ────────────────────────────────────────────────────
echo ""
echo "Installing TTS and audio libraries..."
pip install TTS>=0.22.0 --quiet
pip install librosa soundfile pydub numpy tqdm PyYAML --quiet
pip install langdetect>=1.0.9 num2words>=0.5.13 --quiet

# ── Project directories ───────────────────────────────────────────────────────
mkdir -p samples models outputs

echo ""
echo "========================================"
echo "  Setup complete!"
echo "========================================"
echo ""
echo "Quick start:"
echo "  1. Copy your voice recordings into ./samples/"
echo "  2. Create your voice profile:"
echo "       python create_model.py --audio_dir ./samples/"
echo "  3. Generate speech:"
echo "       python generate.py --text 'Bhai yaar kya scene hai?' --model ./models/myvoice.pt"
echo ""
echo "Activate the environment in future sessions:"
echo "  source venv/bin/activate"
echo ""
