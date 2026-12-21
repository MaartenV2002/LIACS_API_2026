import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tqdm

from api_project.data_preprocessing.dataset import load_preprocessed_data
from api_project.neural.models import AudioClassifier
from api_project.xai.faithfulness import cnn_deletion_curve, cnn_insertion_curve
from api_project.xai.neural import GradCAM, CaptumExplainer


PROJECT_ROOT = Path(__file__).resolve().parents[3]
METHODS = [
    "gradcam",
    "gradcam++",
    "xgradcam",
    "hirescam",
    "integrated_gradients",
    "occlusion",
]


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fractions = np.asarray(args.fractions, dtype=float)
    checkpoint = torch.load(
        PROJECT_ROOT / args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    model = AudioClassifier(
        num_classes=checkpoint["num_classes"],
        channels=checkpoint["channels"],
        dropout=checkpoint["dropout"],
        kernel_size=checkpoint["kernel_size"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X, y, folds, _ = load_preprocessed_data("spectrograms")
    X_test = X[folds == 5]
    y_test = y[folds == 5]

    mean = checkpoint["normalization_mean"]
    std = checkpoint["normalization_std"]

    rng = np.random.default_rng(args.seed)
    selected = (
        rng.choice(len(X_test), size=args.n_samples, replace=False)
        if args.n_samples is not None
        else np.arange(len(X_test))
    )

    rows = []
    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        if method in ("integrated_gradients", "occlusion"):
            explainer = CaptumExplainer(model, method=method)
        else:
            explainer = GradCAM(model, method=method)

        try:
            for i, index in tqdm.tqdm(
                enumerate(selected),
                total=len(selected),
                desc=f"Evaluating {method}",
            ):
                sample = (X_test[index] - mean) / (std + 1e-8)

                spectrogram = torch.as_tensor(
                    sample,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0).unsqueeze(0)

                heatmap, predicted_class = explainer.generate(spectrogram)
                actual_class = int(y_test[index])

                deletion_guided, deletion_random = cnn_deletion_curve(
                    model=model,
                    spectrogram=spectrogram,
                    heatmap=heatmap,
                    target_class=predicted_class,
                    fractions=fractions,
                    random_seed=args.seed + i,
                )

                insertion_guided, insertion_random = cnn_insertion_curve(
                    model=model,
                    spectrogram=spectrogram,
                    heatmap=heatmap,
                    target_class=predicted_class,
                    fractions=fractions,
                    random_seed=args.seed + i,
                )

                for experiment, guided_probs, random_probs in [
                    ("deletion", deletion_guided, deletion_random),
                    ("insertion", insertion_guided, insertion_random),
                ]:
                    for fraction, guided_prob, random_prob in zip(
                        fractions, guided_probs, random_probs
                    ):
                        rows.append({
                            "sample_index": int(index),
                            "actual_class": actual_class,
                            "predicted_class": int(predicted_class),
                            "method": method,
                            "experiment": experiment,
                            "fraction": float(fraction),
                            "guided_prob": float(guided_prob),
                            "random_prob": float(random_prob),
                        })

        finally:
            explainer.close()

        pd.DataFrame(rows).to_csv(output_path, index=False)
        print(f"Saved results from {method} to {output_path}")

    print(f"\nFinished. Results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20, 0.30, 0.40])
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS)
    parser.add_argument("--output", type=str, default="results/neural_faithfulness.csv")
    parser.add_argument("--checkpoint", type=str, default="models/neural/cnn_optuna.pt")
    main(parser.parse_args())
