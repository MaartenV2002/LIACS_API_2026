from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from api_project.llm_explanation.config import PipelineConfig


N_FFT = 1024
HOP_LENGTH = 256


def create_focus_audio(
    folder: str | Path,
    plan: dict,
    config: PipelineConfig,
) -> Path:
    folder = Path(folder)

    # Load the original audio
    audio, sr = sf.read(folder / "original.wav", dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Create the focus audio from only the selected intervals
    if plan["mode"] == "localized":
        parts = []
        silent = np.zeros(round(config.separator_s * sr), dtype=np.float32)

        # Extract the selected audio intervals
        for i, region in enumerate(plan["intervals"]):
            # Do not add silence before the first interval
            if i:
                parts.append(silent)

            a = region["start_sample"]
            b = region["end_sample"]

            parts.append(audio[a:b])

        focus = np.concatenate(parts)

    # Create the focus audio by boosting important frequencies and lowering others
    elif plan["mode"] == "sustained":
        # Transform audio into the frequency domain
        spectrum = librosa.stft(
            audio,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        )

        frequencies = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

        # Find the frequency bins belonging to the selected bands
        selected = np.zeros(len(frequencies), dtype=bool)

        # Select the frequency bins that fall within the important bands
        for band in plan["bands"]:
            low, high = band["low_hz"], band["high_hz"]
            selected |= (frequencies >= low) & (frequencies < high)

        # Boost important frequencies and lower the others
        gains_db = np.where(
            selected,
            config.gain_db_selected,
            config.gain_db_elsewhere,
        )

        gains = 10 ** (gains_db / 20)
        spectrum *= gains[:, None]

        # Convert the spectrogram back into audio
        focus = librosa.istft(
            spectrum,
            hop_length=HOP_LENGTH,
            length=len(audio),
        )

        # Make sure the audio stays within the [-1, 1] range
        peak = float(np.max(np.abs(focus)))
        if peak > 0.99:
            focus *= 0.99 / peak

    else:
        raise ValueError(f"Unknown processing mode: {plan['mode']}")

    output_path = folder / "xai_focus.wav"
    sf.write(output_path, focus, sr)

    return output_path