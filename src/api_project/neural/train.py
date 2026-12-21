
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam

from api_project.data_preprocessing.dataset import load_preprocessed_data
from api_project.neural.common import train_one_epoch, evaluate
from api_project.neural.dataset import AugmentationConfig, make_dataloaders
from api_project.neural.models import AudioClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_DIR = PROJECT_ROOT / "models" / "neural"


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--tuning-file",
        type=str,
        default="neural_tuning.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="best_cnn.pt",
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Load selected hyperparameters from HPO
    tuning_path = RESULTS_DIR / args.tuning_file

    with open(tuning_path, "r", encoding="utf-8") as f:
        tuning_results = json.load(f)

    params = tuning_results["best_params"]
    epochs = (
        args.epochs
        if args.epochs is not None
        else int(tuning_results["suggested_epochs"])
    )
    batch_size = 32

    # Online SpecAugment settings
    augmentation = tuning_results.get(
        "augmentation",
        {"enabled": False},
    )

    augment_config = None

    if augmentation["enabled"]:
        augment_config = AugmentationConfig(
            augment_prob=augmentation["augment_prob"],
            freq_mask_width=augmentation["freq_mask_width"],
            time_mask_width=augmentation["time_mask_width"],
        )

    # Offline waveform augmentation settings
    waveform_augmentation = tuning_results.get(
        "waveform_augmentation",
        {"enabled": False},
    )

    waveform_augmented = waveform_augmentation["enabled"]

    print(f"Selected parameters: {params}")
    print(f"Training epochs: {epochs}")
    print(f"Online SpecAugment: {augmentation}")
    print(f"Waveform augmentation: {waveform_augmentation}")

    # Load original spectrograms, optionally including augmented versions
    X, y, folds, is_augmented = load_preprocessed_data(
        "spectrograms",
        include_augmented=waveform_augmented,
        strength=waveform_augmentation.get("strength", "medium"),
        amount=waveform_augmentation.get("amount", 1),
    )

    # Train on original + augmented samples from folds 1-4
    train_mask = folds <= 4

    # Evaluate on original fold-5 samples only
    test_mask = (folds == 5) & (~is_augmented)

    # Create normalized DataLoaders
    train_loader, test_loader, mean, std = make_dataloaders(
        X_train=X[train_mask],
        y_train=y[train_mask],
        X_eval=X[test_mask],
        y_eval=y[test_mask],
        batch_size=batch_size,
        augment_config=augment_config,
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples:     {len(test_loader.dataset)}")

    # Initialize CNN using architecture found during HPO
    model = AudioClassifier(
        num_classes=50,
        channels=tuple(params["channels"]),
        dropout=params["dropout"],
        kernel_size=params["kernel_size"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )

    # Final training on all development data
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        print(f"Epoch {epoch}/{epochs}")
        print(f"Train loss:     {train_loss:.4f}")
        print(f"Train accuracy: {train_accuracy:.4f}")

    # Evaluate on fold 5
    test_loss, test_accuracy = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print()
    print("=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    print(f"Test loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    # Save trained model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / args.output

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": 50,
            "channels": params["channels"],
            "dropout": params["dropout"],
            "kernel_size": params["kernel_size"],
            "normalization_mean": mean,
            "normalization_std": std,
            "epochs": epochs,
            "test_accuracy": test_accuracy,
            "augmentation": augmentation,
            "waveform_augmentation": waveform_augmentation,
        },
        model_path,
    )

    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
