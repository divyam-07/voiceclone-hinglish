# VoiceClone Hinglish

Clone your voice — including your North Indian accent, Hinglish dialect, and natural way of talking — from a folder of your own MP3/WAV recordings. No training needed; a voice profile is extracted in seconds and can speak any text in your voice.

Built on **XTTS v2** (Coqui), the best open-source multilingual zero-shot voice cloning model. Supports English, Hindi (Devanagari), and Romanized Hinglish out of the box.

---

## Features

- **Zero-shot cloning** — no training; just extract a profile from your recordings
- **Hinglish support** — handles Roman-script Hinglish (`yaar bhai sun, let's go`) and Devanagari Hindi natively
- **Multiple input formats** — MP3, WAV, FLAC, M4A, OGG, AAC, OPUS, WMA
- **NVIDIA GPU accelerated** — real-time synthesis on any CUDA GPU
- **Two commands** — `create_model.py` to build your profile, `generate.py` to speak

---

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.9 – 3.12 |
| CUDA (recommended) | 11.8 or 12.x |
| Disk space | ~2 GB (XTTS v2 model download) |
| RAM | 8 GB minimum, 16 GB recommended |
| ffmpeg | any recent version (for MP3/M4A input) |

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/voiceclone-hinglish.git
cd voiceclone-hinglish

chmod +x setup.sh
./setup.sh
```

`setup.sh` will:
1. Detect your GPU and install the right PyTorch wheel (CUDA or CPU)
2. Install ffmpeg if missing (for MP3/M4A/AAC support)
3. Install all Python dependencies in a virtual environment
4. Create `samples/`, `models/`, and `outputs/` directories

> **Manual install** (if you prefer):
> ```bash
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
> pip install TTS>=0.22.0 librosa soundfile pydub numpy tqdm PyYAML
> ```

---

## Quick Start

### Step 1 — Add your voice recordings

Put your MP3/WAV files inside `./samples/`. More is better:

| Audio length | Quality |
|---|---|
| < 1 min | Poor — avoid |
| 1–5 min | Acceptable for quick use |
| 5–30 min | Good — recommended |
| 30+ min | Excellent |

**Tips for best results:**
- Record in a quiet room with no background music
- Speak naturally — vary your tone, pace, and energy
- Include both Hindi and English sentences if you speak Hinglish
- Multiple files are fine; the model uses all of them

### Step 2 — Create your voice profile

```bash
source venv/bin/activate

python create_model.py --audio_dir ./samples/
```

This extracts your vocal characteristics and saves them to `./models/myvoice.pt`.

**Options:**
```
--audio_dir, -i    Directory with your recordings (required)
--model_name, -n   Name for the profile (default: myvoice)
--output_dir, -o   Where to save the profile (default: ./models)
--device           cuda | cpu | auto (default: auto)
```

Example with a custom name:
```bash
python create_model.py --audio_dir ./samples/ --model_name divyam
# Saves to: ./models/divyam.pt
```

### Step 3 — Generate speech

```bash
python generate.py --text "Bhai yaar sun, aaj meeting cancel kar do" --model ./models/myvoice.pt
```

Output is saved to `./outputs/output_<timestamp>.wav`.

---

## Language Support

Language is **auto-detected** from the script of your input text:

| Input text type | Auto-detected language | Example |
|---|---|---|
| Devanagari | `hi` | `यार क्या हाल है?` |
| Roman / English | `en` | `Hello, how are you?` |
| Hinglish (Roman) | `en` | `Bhai yaar sun, bahut kaam hai aaj` |

The **Indian accent and rhythm** always comes from your speaker embedding, not the language code — so Roman-script Hinglish generates with your exact dialect.

Override the auto-detection with `--language`:
```bash
python generate.py --text "यार क्या हाल है?" --model ./models/myvoice.pt --language hi
```

---

## All Options — generate.py

```
--text, -t        Text to speak (required)
--model, -m       Path to your .pt voice profile (required)
--output, -o      Output WAV path (default: outputs/output_<timestamp>.wav)
--language, -l    auto | en | hi (default: auto)
--temperature     0.1–1.0  lower = consistent, higher = expressive (default: 0.7)
--speed           0.5–2.0  speech speed multiplier (default: 1.0)
--device          cuda | cpu | auto (default: auto)
```

### Examples

```bash
# Hinglish
python generate.py \
  --text "Bhai yaar sun, meeting pe jaana hai 3 baje, pakka aana" \
  --model ./models/myvoice.pt

# Devanagari Hindi
python generate.py \
  --text "यार क्या हाल है? आज बहुत काम था।" \
  --model ./models/myvoice.pt

# English
python generate.py \
  --text "Hey everyone, let's jump into today's session." \
  --model ./models/myvoice.pt

# Slower speech, high expressiveness
python generate.py \
  --text "Aaj ka din bahut mast tha, sach mein enjoyed it a lot" \
  --model ./models/myvoice.pt \
  --speed 0.85 \
  --temperature 0.9

# Save to a specific path
python generate.py \
  --text "Hello from my cloned voice!" \
  --model ./models/myvoice.pt \
  --output ./my_output.wav
```

---

## How It Works

```
Your audio files (MP3/WAV/...)
        │
        ▼
  Audio preprocessing
  (convert → mono WAV, normalize, trim silence)
        │
        ▼
  XTTS v2 Speaker Encoder
  (extracts gpt_cond_latent + speaker_embedding)
        │
        ▼
  Voice Profile saved as .pt
        │
        ▼ (at generation time)
  XTTS v2 TTS Model
  + your voice profile
  + input text
  + language code
        │
        ▼
  Output WAV (24kHz, your cloned voice)
```

**XTTS v2** is a transformer-based TTS system that conditions generation on two speaker vectors:
- `gpt_cond_latent` — captures your speaking style and prosody from GPT conditioning
- `speaker_embedding` — captures your vocal timbre (tone, resonance, accent)

Both are extracted from your reference audio and saved in the `.pt` profile file.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'TTS'`**
```bash
source venv/bin/activate
pip install TTS>=0.22.0
```

**MP3 files not loading / pydub error**
Install ffmpeg:
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows — download from https://ffmpeg.org/download.html
```

**CUDA out of memory**
Use CPU instead:
```bash
python create_model.py --audio_dir ./samples/ --device cpu
python generate.py --text "..." --model ./models/myvoice.pt --device cpu
```

**Output sounds robotic or flat**
- Increase `--temperature` to 0.8–0.9
- Add more diverse audio samples (different sentences, emotions)
- Make sure recordings are clean (no music, echo, or background noise)

**Hinglish pronunciation is off for some words**
- For words that should sound English, spell them in standard English: `meeting`, `office`, `phone`
- For words that should sound Hindi, try Devanagari: `यार`, `भाई`
- Use `--language en` for Roman-script Hinglish (this is the default for auto-detect on Roman text)

---

## Project Structure

```
voiceclone-hinglish/
├── create_model.py      # Extract voice profile from your recordings
├── generate.py          # Generate speech with your cloned voice
├── requirements.txt
├── setup.sh             # One-command installation
├── utils/
│   ├── audio_utils.py   # Audio loading, format conversion, preprocessing
│   └── text_utils.py    # Language detection, Hinglish handling, text splitting
├── samples/             # (gitignored) put your voice recordings here
├── models/              # (gitignored) voice profiles saved here
└── outputs/             # (gitignored) generated audio files
```

---

## Model Info

**XTTS v2** by Coqui AI (community maintained at [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS))
- 16 languages: English, Hindi, Spanish, French, German, Portuguese, Polish, Turkish, Russian, Dutch, Czech, Arabic, Chinese, Hungarian, Korean, Japanese
- Zero-shot voice cloning from ~6 seconds of audio
- 24kHz output quality
- ~1.8 GB download (cached after first use)

The model is downloaded automatically on first run to `~/.local/share/tts/`.

---

## License

This project is MIT licensed. XTTS v2 model weights are subject to the [Coqui Public Model License](https://coqui.ai/cpml). By running this code you agree to those terms (auto-accepted via `COQUI_TOS_AGREED=1`).
