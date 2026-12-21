import argparse
import json
import time
from pathlib import Path

import numpy as np
import optuna
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from api_project.data_preprocessing.dataset import load_preprocessed_data
from api_project.neural.common import train_one_epoch, evaluate
from api_project.neural.dataset import AugmentationConfig, make_dataloaders
from api_project.neural.models import AudioClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"

ARCHITECTURES = {
    "small": [16, 32, 64],
    "medium": [32, 64, 128],
    "large": [32, 64, 128, 256],
}


def sample_configuration(trial: optuna.Trial) -> tuple[dict, dict, dict]:
    architecture = trial.suggest_categorical(
        "architecture", list(ARCHITECTURES)
    )

    params = {
        "channels": ARCHITECTURES[architecture],
        "dropout": trial.suggest_categorical("dropout", [0.2, 0.3, 0.4]),
        "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.0001, 0.003, log=True
        ),
        "weight_decay": trial.suggest_categorical(
            "weight_decay", [0.0, 0.0001, 0.001]
        ),
    }

    offline_enabled = trial.suggest_categorical(
        "offline_augmentation", [False, True]
    )
    waveform_augmentation = {
        "enabled": offline_enabled,
        "strength": (
            trial.suggest_categorical(
                "offline_strength", ["mild", "medium", "strong"]
            )
            if offline_enabled
            else "medium"
        ),
        "amount": (
            trial.suggest_categorical("offline_amount", [1, 2])
            if offline_enabled
            else 1
        ),
    }

    online_enabled = trial.suggest_categorical(
        "online_augmentation", [False, True]
    )
    augmentation = {
        "enabled": online_enabled,
        "augment_prob": (
            trial.suggest_categorical("augment_prob", [0.3, 0.5, 0.8])
            if online_enabled
            else 0.5
        ),
        "freq_mask_width": (
            trial.suggest_categorical("freq_mask_width", [8, 12, 16])
            if online_enabled
            else 12
        ),
        "time_mask_width": (
            trial.suggest_categorical("time_mask_width", [15, 30, 45])
            if online_enabled
            else 30
        ),
    }

    return params, waveform_augmentation, augmentation


def train_one_fold(
    params: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> dict:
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

    best_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    train_losses, val_losses = [], []
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        train_loss, _ = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )
        val_loss, val_accuracy = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        train_losses.append(float(train_loss))
        val_losses.append(float(val_loss))

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val accuracy: {val_accuracy:.4f}",
            flush=True,
        )

        if val_accuracy > best_accuracy:
            best_accuracy = float(val_accuracy)
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.", flush=True)
            break

    return {
        "accuracy": float(best_accuracy),
        "best_epoch": best_epoch,
        "epochs_trained": epoch,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "train_losses": train_losses,
        "val_losses": val_losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name", type=str, default="cnn_unified")
    parser.add_argument("--output", type=str, default="neural_tuning_optuna.json")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    def objective(trial: optuna.Trial) -> float:
        params, waveform_augmentation, augmentation = sample_configuration(trial)

        trial.set_user_attr("best_params", params)
        trial.set_user_attr("waveform_augmentation", waveform_augmentation)
        trial.set_user_attr("augmentation", augmentation)

        print(f"\nTrial {trial.number} | CNN: {params}", flush=True)
        print(f"Offline: {waveform_augmentation}", flush=True)
        print(f"Online:  {augmentation}", flush=True)

        # Load a different dataset depending on whether offline augmentation is enabled or not.
        X, y, folds, is_augmented = load_preprocessed_data(
            "spectrograms",
            include_augmented=waveform_augmentation["enabled"],
            strength=waveform_augmentation["strength"],
            amount=waveform_augmentation["amount"],
        )

        # Do not use fold 5 since this is the text fold for the final evaluation of the best model.
        dev_mask = folds <= 4
        X = X[dev_mask]
        y = y[dev_mask]
        folds = folds[dev_mask]
        is_augmented = is_augmented[dev_mask]

        # Set up the augmentation config for the online augmentation during training.
        augment_config = None
        if augmentation["enabled"]:
            augment_config = AugmentationConfig(
                augment_prob=augmentation["augment_prob"],
                freq_mask_width=augmentation["freq_mask_width"],
                time_mask_width=augmentation["time_mask_width"],
            )

        fold_results = []
        for val_fold in [1, 2, 3, 4]:
            print(f"\nValidation fold: {val_fold}", flush=True)

            fold_seed = args.seed + trial.number * 10 + val_fold
            torch.manual_seed(fold_seed)
            np.random.seed(fold_seed)

            # Train on all folds except the validation fold.
            train_mask = folds != val_fold

            # Exclude augmented samples from the validation fold, this way we know if we are overfitting to the augmented data.
            val_mask = (folds == val_fold) & (~is_augmented)

            train_loader, val_loader, _, _ = make_dataloaders(
                X_train=X[train_mask],
                y_train=y[train_mask],
                X_eval=X[val_mask],
                y_eval=y[val_mask],
                batch_size=args.batch_size,
                augment_config=augment_config,
            )

            result = train_one_fold(
                params=params,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                max_epochs=args.epochs,
                patience=args.patience,
            )
            result["fold"] = val_fold
            fold_results.append(result)
            accuracies = [r["accuracy"] for r in fold_results]
            mean_accuracy = float(np.mean(accuracies))
            trial.report(mean_accuracy, step=len(fold_results))
            if trial.should_prune():
                trial.set_user_attr("folds", fold_results)
                raise optuna.TrialPruned(
                    f"Stopped after {len(fold_results)} folds"
                )

            print(
                f"Fold {val_fold}: accuracy={result['accuracy']:.4f}",
                flush=True,
            )

        accuracies = [r["accuracy"] for r in fold_results]
        mean_accuracy = float(np.mean(accuracies))
        std_accuracy = float(np.std(accuracies))
        suggested_epochs = int(np.median([r["best_epoch"] for r in fold_results]))

        trial.set_user_attr("folds", fold_results)
        trial.set_user_attr("cv_std_accuracy", std_accuracy)
        trial.set_user_attr("suggested_epochs", suggested_epochs)

        print(
            f"Trial {trial.number} complete | "
            f"Mean CV accuracy: {mean_accuracy:.4f} | "
            f"Std: {std_accuracy:.4f}",
            flush=True,
        )
        return mean_accuracy

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=10,
            n_warmup_steps=2,
            n_min_trials=5,
        ),
        storage=f"sqlite:///{RESULTS_DIR / 'neural_optuna.db'}",
        study_name=args.study_name,
        load_if_exists=True,
    )

    start_total = time.perf_counter()
    study.optimize(objective, n_trials=args.n_trials, gc_after_trial=True)
    elapsed = time.perf_counter() - start_total

    best = study.best_trial
    trials = []
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            continue
        trials.append({
            "trial_number": trial.number,
            "params": trial.user_attrs["best_params"],
            "augmentation": trial.user_attrs["augmentation"],
            "waveform_augmentation": trial.user_attrs["waveform_augmentation"],
            "cv_mean_accuracy": float(trial.value),
            "cv_std_accuracy": trial.user_attrs["cv_std_accuracy"],
            "folds": trial.user_attrs["folds"],
        })

    output = {
        "best_params": best.user_attrs["best_params"],
        "best_cv_accuracy": float(best.value),
        "best_cv_std": best.user_attrs["cv_std_accuracy"],
        "suggested_epochs": best.user_attrs["suggested_epochs"],
        "augmentation": best.user_attrs["augmentation"],
        "waveform_augmentation": best.user_attrs["waveform_augmentation"],
        "trials": trials,
    }

    output_path = RESULTS_DIR / args.output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("\n" + "=" * 60)
    print("BEST CONFIGURATION")
    print("=" * 60)
    print(f"CNN parameters: {output['best_params']}")
    print(f"Offline augmentation: {output['waveform_augmentation']}")
    print(f"Online augmentation:  {output['augmentation']}")
    print(f"Mean CV accuracy: {output['best_cv_accuracy']:.4f}")
    print(f"Std CV accuracy:  {output['best_cv_std']:.4f}")
    print(f"Suggested epochs: {output['suggested_epochs']}")
    print(f"Runtime: {elapsed:.1f} seconds")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
