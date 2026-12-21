import argparse
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd

from api_project.data_preprocessing.dataset import load_audio, load_metadata
from api_project.data_preprocessing.spectrograms import extract_log_mel_spectrogram


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "spectrograms"

# Strengths for audio augmentation
# These are chosen to reduce the amount of hyperparamers to tune
STRENGTHS = {
    "mild": {
        "shift": 0.2,
        "gain": 1.5,
        "snr": (30.0, 40.0),
    },
    "medium": {
        "shift": 0.4,
        "gain": 3.0,
        "snr": (20.0, 30.0),
    },
    "strong": {
        "shift": 0.6,
        "gain": 6.0,
        "snr": (15.0, 25.0),
    },
}


def augment_audio(
    audio: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
    strength: Literal["mild", "medium", "strong"] = "medium",
) -> np.ndarray:
    method = rng.choice(["shift", "gain", "noise"])
    config = STRENGTHS[strength]

    # Shift the waveform by a random amount
    # Pad by zeros to maintain the same length
    if method == "shift":
        max_shift = config["shift"]
        offset = int(rng.uniform(-max_shift, max_shift) * sample_rate)
        augmented = np.zeros_like(audio)

        if offset > 0:
            augmented[offset:] = audio[:-offset]
        elif offset < 0:
            augmented[:offset] = audio[-offset:]
        else:
            augmented = audio.copy()

    # Make the audio louder or quieter by a random decibel amount
    # dB = 10 * log10(P2 / P1), where P2 is the new power and P1 is the original power -> how much the power has increased or decreased
    # Power is proportional to the square of the amplitude
    # Filling this in gives us: 20 * log10(A2 / A1)
    # Rearranging gives us A2 = A1 * 10^(dB / 20)
    elif method == "gain":
        max_gain = config["gain"]
        gain_db = rng.uniform(-max_gain, max_gain)
        augmented = audio * (10 ** (gain_db / 20))

    # https://en.wikipedia.org/wiki/Signal-to-noise_ratio
    # Add noise to the audio signal, with a random SNR (signal-to-noise ratio)
    else:
        min_snr, max_snr = config["snr"]
        snr_db = rng.uniform(min_snr, max_snr)
        # Get the RMS (root mean square) of the signal, which is a measure of its power
        signal_rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))

        # SNR_db = 20 * log10(A_signal / A_noise)
        # Rearranging gives us A_noise = A_signal / (10^(SNR_db / 20))
        # Determines how much noise to add to the signal based on the desired SNR
        noise_std = signal_rms / (10 ** (snr_db / 20))

        # Add Gaussian noise to the audio signal
        augmented = audio + rng.normal(
            0, noise_std, size=audio.shape
        )

    # Clip the augmented audio to the range [-1.0, 1.0] (added noise can cause the signal to exceed this range)
    return np.clip(augmented, -1.0, 1.0).astype(np.float32)


def build_spectrogram_matrix(
    df: pd.DataFrame,
    audio_transform: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []

    for _, row in df.iterrows():
        audio, sample_rate = load_audio(row["filename"])

        if audio_transform is not None:
            audio = audio_transform(audio, sample_rate)

        # Extract log-mel spectrogram
        spectrogram = extract_log_mel_spectrogram(
            audio=audio,
            sample_rate=sample_rate,
        )

        X.append(spectrogram)
        y.append(row["target"])

    return (
        np.stack(X).astype(np.float32),
        np.asarray(y, dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--augmented", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_df = load_metadata()
    original_folds = meta_df["fold"].to_numpy(dtype=np.int64)

    if not args.augmented:
        X, y = build_spectrogram_matrix(meta_df)
        np.save(OUTPUT_DIR / "X.npy", X)
        np.save(OUTPUT_DIR / "y.npy", y)
        np.save(OUTPUT_DIR / "folds.npy", original_folds)
        return

    for strength in STRENGTHS.keys():
        rng = np.random.default_rng(args.seed)

        X_parts = []
        y_parts = []

        for amount in [1, 2]:
            print(f"Building {strength}, copy {amount}/2...")

            X_copy, y_copy = build_spectrogram_matrix(
                meta_df,
                audio_transform=lambda audio, sr: augment_audio(
                    audio,
                    sr,
                    rng,
                    strength=strength,
                ),
            )

            X_parts.append(X_copy)
            y_parts.append(y_copy)

            X = np.concatenate(X_parts, axis=0)
            y = np.concatenate(y_parts, axis=0)
            folds = np.tile(original_folds, amount)

            suffix = f"_augmented_{strength}_{amount}"

            np.save(OUTPUT_DIR / f"X{suffix}.npy", X)
            np.save(OUTPUT_DIR / f"y{suffix}.npy", y)
            np.save(OUTPUT_DIR / f"folds{suffix}.npy", folds)

            print(f"Saved {suffix}: {X.shape}")


if __name__ == "__main__":
    main()
