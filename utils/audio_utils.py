import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from pydub import AudioSegment
from tqdm import tqdm

SUPPORTED_FORMATS = {'.mp3', '.wav', '.flac', '.m4a', '.ogg', '.aac', '.wma', '.opus'}


def find_audio_files(directory):
    directory = Path(directory)
    files = []
    for fmt in SUPPORTED_FORMATS:
        files.extend(directory.rglob(f'*{fmt}'))
    return sorted(files)


def convert_to_wav(input_path, output_path, target_sr=22050):
    input_path = str(input_path)
    output_path = str(output_path)
    ext = Path(input_path).suffix.lower()

    if ext in {'.mp3', '.m4a', '.aac', '.ogg', '.wma', '.opus'}:
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(target_sr)
        audio.export(output_path, format='wav')
    else:
        audio, _ = librosa.load(input_path, sr=target_sr, mono=True)
        sf.write(output_path, audio, target_sr)

    return output_path


def preprocess_audio(input_path, output_path=None, target_sr=22050):
    input_path = Path(input_path)

    if input_path.suffix.lower() != '.wav':
        tmp_wav = str(input_path.with_suffix('.tmp_proc.wav'))
        convert_to_wav(input_path, tmp_wav, target_sr)
        audio, sr = librosa.load(tmp_wav, sr=target_sr, mono=True)
        try:
            os.remove(tmp_wav)
        except OSError:
            pass
    else:
        audio, sr = librosa.load(str(input_path), sr=target_sr, mono=True)

    # Trim leading/trailing silence
    audio, _ = librosa.effects.trim(audio, top_db=20, frame_length=2048, hop_length=512)

    # Normalize to 95% peak
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio * (0.95 / peak)

    if output_path:
        sf.write(str(output_path), audio, target_sr)

    return audio, target_sr


def get_audio_duration(file_path):
    try:
        audio, sr = librosa.load(str(file_path), sr=None, mono=True)
        return len(audio) / sr
    except Exception:
        return 0.0


def prepare_reference_files(audio_dir, temp_dir, target_sr=22050, max_files=20):
    """
    Preprocess all audio files in audio_dir and return paths to cleaned WAV files.
    Used by create_model.py to feed clean audio to the speaker encoder.
    """
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    audio_files = find_audio_files(audio_dir)
    if not audio_files:
        raise ValueError(f"No supported audio files found in: {audio_dir}\n"
                         f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}")

    print(f"Found {len(audio_files)} audio file(s)")

    prepared = []
    total_duration = 0.0

    for i, src_file in enumerate(tqdm(audio_files[:max_files], desc="Preprocessing audio")):
        try:
            out_path = temp_dir / f"ref_{i:03d}.wav"
            audio, sr = preprocess_audio(src_file, out_path, target_sr=target_sr)
            duration = len(audio) / sr

            if duration < 1.0:
                print(f"  Skipping {src_file.name}: too short ({duration:.1f}s)")
                continue

            prepared.append(str(out_path))
            total_duration += duration
            print(f"  {src_file.name}: {duration:.1f}s")

        except Exception as e:
            print(f"  Warning: could not process {src_file.name}: {e}")

    if not prepared:
        raise ValueError("No valid audio files could be processed. "
                         "Check that files contain speech and are not corrupted.")

    print(f"\nTotal reference audio: {total_duration:.1f}s across {len(prepared)} file(s)")
    return prepared, total_duration
