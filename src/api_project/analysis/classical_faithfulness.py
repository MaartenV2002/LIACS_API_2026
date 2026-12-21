
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from api_project.analysis import curve_auc, bootstrap_ci

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def main(args: argparse.Namespace) -> None:
    df = pd.read_csv(PROJECT_ROOT / args.input)

    # Each row is a recording, each column is a fraction of features replaced
    guided = df.pivot(
        index="sample_index",
        columns="fraction",
        values="guided_prob",
    )
    random = df.pivot(
        index="sample_index",
        columns="fraction",
        values="random_prob",
    )

    fractions = guided.columns.to_numpy(dtype=float)
    guided_curves = guided.to_numpy()
    random_curves = random.to_numpy()

    # Calculate AUC for each recording
    guided_auc = curve_auc(guided_curves, fractions)
    random_auc = curve_auc(random_curves, fractions)

    differences = random_auc - guided_auc
    lower, upper = bootstrap_ci(
        differences,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    print("\nSVM SHAP Faithfulness Results")
    print(f"Recordings evaluated: {len(guided_curves)}")
    print("\nDeletion (lower AUC is better)")
    print(f"SHAP AUC:   {guided_auc.mean():.4f} ± {guided_auc.std():.4f}")
    print(f"Random AUC: {random_auc.mean():.4f} ± {random_auc.std():.4f}")
    print(f"Difference (Random - SHAP): {differences.mean():.4f}")
    print(f"95% CI: [{lower:.4f}, {upper:.4f}]")

    # Calculate mean curves and standard deviations at each fraction
    guided_mean = guided_curves.mean(axis=0)
    guided_std = guided_curves.std(axis=0)

    random_mean = random_curves.mean(axis=0)
    random_std = random_curves.std(axis=0)

    # Plot deletion curves
    x = fractions * 100

    plt.figure(figsize=(9, 5))

    plt.plot(
        x,
        guided_mean,
        marker="o",
        label="SHAP-guided deletion",
    )
    plt.fill_between(
        x,
        np.clip(guided_mean - guided_std, 0, 1),
        np.clip(guided_mean + guided_std, 0, 1),
        alpha=0.2,
    )

    plt.plot(
        x,
        random_mean,
        marker="o",
        label="Random deletion",
    )
    plt.fill_between(
        x,
        np.clip(random_mean - random_std, 0, 1),
        np.clip(random_mean + random_std, 0, 1),
        alpha=0.2,
    )

    plt.xlabel("Features replaced (%)")
    plt.ylabel("Original predicted-class probability")
    plt.title(f"SVM SHAP Faithfulness — {len(guided_curves)} Recordings")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path, dpi=300)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="results/classical_faithfulness.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/figures/classical_faithfulness.png",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=5000)

    main(parser.parse_args())
