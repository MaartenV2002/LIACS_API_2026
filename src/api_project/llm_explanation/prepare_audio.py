from pathlib import Path

import librosa
import soundfile as sf

SAMPLE_RATE = 16000
DURATION = 5.0

def prepare_audio(audio_path: str | Path):
    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=DURATION,
    )

    output_dir = (
        Path("results/llm_explanation")
        / audio_path.stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / "original.wav"

    sf.write(output_path, audio, sr)

    return output_dir
