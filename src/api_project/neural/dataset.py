from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class AugmentationConfig:
    augment_prob: float = 0.5
    freq_mask_width: int = 12
    time_mask_width: int = 30


class SpectrogramDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mean: float,
        std: float,
        augment_config: AugmentationConfig | None = None,
    ):
        # Normalize using the provided training statistics
        X = (X - mean) / std

        # Convert to PyTorch tensors
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

        # Add a channel dimension for CNN input
        self.X = self.X.unsqueeze(1)

        # Augmentation
        self.augment_config = augment_config

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        X = self.X[index]
        y = self.y[index]

        # Apply augmentation if enabled and with a certain probability
        if (
            self.augment_config is not None
            and torch.rand(1).item() < self.augment_config.augment_prob
        ):
            X = X.clone()
            X = self.apply_specaugment(X)

        return X, y

    # https://arxiv.org/abs/1904.08779
    # Subset of original SpecAugment paper, time warmping is not implemented
    def apply_specaugment(self, X: torch.Tensor) -> torch.Tensor:
        _, n_mels, n_frames = X.shape

        # Frequency masking (up to the specified width)
        max_freq_width = min(self.augment_config.freq_mask_width, n_mels)
        freq_width = int(torch.randint(0, max_freq_width + 1, (1,)).item())

        if freq_width > 0:
            start = int(
                torch.randint(0, n_mels - freq_width + 1, (1,)).item()
            )
            X[:, start:start + freq_width, :] = 0

        # Time masking (up to the specified width)
        max_time_width = min(self.augment_config.time_mask_width, n_frames)
        time_width = int(torch.randint(0, max_time_width + 1, (1,)).item())

        if time_width > 0:
            start = int(
                torch.randint(0, n_frames - time_width + 1, (1,)).item()
            )
            X[:, :, start:start + time_width] = 0

        return X


def make_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    batch_size: int = 32,
    augment_config: AugmentationConfig | None = None,
) -> tuple[DataLoader, DataLoader, float, float]:

    # Calculate normalization statistics from training data only
    mean = float(X_train.mean())
    std = float(X_train.std())

    # Both datasets use the same training statistics
    train_dataset = SpectrogramDataset(
        X_train, y_train, mean, std, augment_config
    )

    eval_dataset = SpectrogramDataset(
        X_eval, y_eval, mean, std
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, eval_loader, mean, std
