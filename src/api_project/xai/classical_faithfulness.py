import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tqdm

from api_project.data_preprocessing.dataset import load_preprocessed_data
from api_project.xai.classical import explain_svm_shap
from api_project.xai.faithfulness import svm_deletion_curve


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main(args: argparse.Namespace) -> None:
    model = joblib.load(PROJECT_ROOT / args.model)
    fractions = np.asarray(args.fractions, dtype=float)

    X, y, folds, _ = load_preprocessed_data("features")

    X_train = X[folds <= 4]
    X_test = X[folds == 5]
    y_test = y[folds == 5]

    rng = np.random.default_rng(args.seed)

    # Select the background samples for SHAP from the training set
    background_indices = rng.choice(
        len(X_train),
        size=args.background_size,
        replace=False,
    )
    X_background = X_train[background_indices]

    # Use the remaining training samples to select the replacements
    remaining_indices = np.setdiff1d(np.arange(len(X_train)), background_indices)
    replacement_indices = rng.choice(
        remaining_indices,
        size=args.replacement_size,
        replace=False,
    )
    X_replacement = X_train[replacement_indices]

    # Select the recordings to evaluate from the test set
    selected = (
        rng.choice(len(X_test), size=args.n_samples, replace=False)
        if args.n_samples is not None
        else np.arange(len(X_test))
    )

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, index in tqdm.tqdm(
        enumerate(selected),
        total=len(selected),
        desc="Evaluating recordings",
    ):
        sample = X_test[index].reshape(1, -1)
        predicted_class = int(model.predict(sample)[0])
        actual_class = int(y_test[index])

        shap_values = explain_svm_shap(
            model,
            X_background,
            sample,
            target_class=predicted_class,
        )

        guided_probs, random_probs = svm_deletion_curve(
            model=model,
            sample=sample,
            importance=shap_values[0],
            X_replacement=X_replacement,
            fractions=fractions,
            random_seed=args.seed + i,
            n_random=args.n_random,
            replacement=args.replacement,
        )

        for fraction, guided_prob, random_prob in zip(
            fractions,
            guided_probs,
            random_probs,
        ):
            rows.append({
                "sample_index": int(index),
                "actual_class": actual_class,
                "predicted_class": predicted_class,
                "method": "shap",
                "experiment": "deletion",
                "fraction": fraction,
                "guided_prob": guided_prob,
                "random_prob": random_prob,
            })

        pd.DataFrame(rows).to_csv(output_path, index=False)

    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20, 0.30, 0.40])
    parser.add_argument("--background-size", type=int, default=100)
    parser.add_argument("--replacement-size", type=int, default=100)
    parser.add_argument("--n-random", type=int, default=20)
    parser.add_argument("--replacement", type=str, choices=["mean", "background"], default="background")
    parser.add_argument("--model", type=str, default="models/classical/svm.joblib")
    parser.add_argument("--output", type=str, default="results/classical_faithfulness.csv")
    main(parser.parse_args())