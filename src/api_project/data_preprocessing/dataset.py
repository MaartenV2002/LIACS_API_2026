from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "ESC-50"
AUDIO_DIR = DATA_DIR / "audio"
META_PATH = DATA_DIR / "meta" / "esc50.csv"


def load_metadata() -> pd.DataFrame:
    return pd.read_csv(META_PATH)


def get_audio_path(filename: str) -> Path:
    return AUDIO_DIR / filename


def load_audio(
    filename: str,
    sample_rate: int | None = 16000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    path = get_audio_path(filename)
    audio, sr = librosa.load(
        path,
        sr=sample_rate,
        mono=mono,
    )

    return audio, sr


def load_preprocessed_data(
    data_type: Literal["features", "spectrograms"],
    include_augmented: bool = False,
    strength: Literal["mild", "medium", "strong"] = "medium",
    amount: Literal[1, 2] = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_dir = PROJECT_ROOT / "data" / data_type

    X = np.load(data_dir / "X.npy")
    y = np.load(data_dir / "y.npy")
    folds = np.load(data_dir / "folds.npy")

    if not include_augmented:
        return X, y, folds, np.zeros(len(y), dtype=bool)

    if data_type == "features":
        raise ValueError("Augmented data is only available for spectrograms.")

    suffix = f"_augmented_{strength}_{amount}"

    X_aug = np.load(data_dir / f"X{suffix}.npy")
    y_aug = np.load(data_dir / f"y{suffix}.npy")
    folds_aug = np.load(data_dir / f"folds{suffix}.npy")

    is_augmented = np.concatenate([
        np.zeros(len(y), dtype=bool),
        np.ones(len(y_aug), dtype=bool),
    ])

    X = np.concatenate([X, X_aug], axis=0)
    y = np.concatenate([y, y_aug], axis=0)
    folds = np.concatenate([folds, folds_aug], axis=0)

    return X, y, folds, is_augmented
