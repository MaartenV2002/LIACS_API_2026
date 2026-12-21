from pathlib import Path

import numpy as np
import pandas as pd

from api_project.data_preprocessing.dataset import load_audio, load_metadata
from api_project.data_preprocessing.features import extract_features


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "features"


def build_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []

    for _, row in df.iterrows():
        audio, sample_rate = load_audio(row["filename"])

        # Extract features from the audio
        features = extract_features(audio, sample_rate)

        X.append(features)
        y.append(row["target"])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_df = load_metadata()

    print(f"Building feature matrices for {len(meta_df)} audio files...")

    X, y = build_feature_matrix(meta_df)
    folds = meta_df["fold"].to_numpy(dtype=np.int64)

    # Save all features, labels and folds for later use
    np.save(OUTPUT_DIR / "X.npy", X)
    np.save(OUTPUT_DIR / "y.npy", y)
    np.save(OUTPUT_DIR / "folds.npy", folds)

    # Data information:
    print("Feature matrices saved to:", OUTPUT_DIR)
    print(f"Features: {X.shape}")
    print(f"Labels:   {y.shape}")
    print(f"Folds:    {np.unique(folds)}")


if __name__ == "__main__":
    main()