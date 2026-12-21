
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from api_project.analysis import curve_auc, bootstrap_ci


PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Instead of plotting this all i should take a subset of the data dynamically and plot that.
# This way i can also plot for certain classes etc.

def main(args: argparse.Namespace) -> None:
    df = pd.read_csv(PROJECT_ROOT / args.input)

    results = {}

    for method in df["method"].unique():
        results[method] = {}

        for experiment in ["deletion", "insertion"]:
            subset = df[(df["method"] == method) & (df["experiment"] == experiment)]

            # Each row is a recording, each column is a fraction of features replaced
            guided = subset.pivot(
                index="sample_index",
                columns="fraction",
                values="guided_prob",
            )
            random = subset.pivot(
                index="sample_index",
                columns="fraction",
                values="random_prob",
            )

            fractions = guided.columns.to_numpy(dtype=float)
            guided_curves = guided.to_numpy()
            random_curves = random.to_numpy()

            guided_auc = curve_auc(guided_curves, fractions)
            random_auc = curve_auc(random_curves, fractions)

            if experiment == "deletion":
                differences = random_auc - guided_auc
            else:
                differences = guided_auc - random_auc

            lower, upper = bootstrap_ci(
                differences,
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )

            results[method][experiment] = {
                "fractions": fractions,
                "guided_curves": guided_curves,
                "random_curves": random_curves,
            }

            print(f"\n{method} — {experiment.capitalize()}")
            print(f"Recordings evaluated: {len(guided_curves)}")
            print(
                f"Guided AUC: {guided_auc.mean():.4f} "
                f"± {guided_auc.std():.4f}"
            )
            print(
                f"Random AUC: {random_auc.mean():.4f} "
                f"± {random_auc.std():.4f}"
            )
            print(f"Improvement over random: {differences.mean():.4f}")
            print(f"95% CI: [{lower:.4f}, {upper:.4f}]")

    # Plot mean deletion and insertion curves.
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    for ax, experiment in zip(axes, ["deletion", "insertion"]):
        for method, method_results in results.items():
            result = method_results[experiment]

            fractions = result["fractions"]
            guided_curves = result["guided_curves"]

            ax.plot(
                fractions * 100,
                guided_curves.mean(axis=0),
                marker="o",
                label=method,
            )

        # All methods share the same random baseline.
        first_method = next(iter(results))
        random_result = results[first_method][experiment]

        ax.plot(
            random_result["fractions"] * 100,
            random_result["random_curves"].mean(axis=0),
            "k--",
            label="Random",
        )

        if experiment == "deletion":
            ax.set_title("Deletion — lower is better")
            ax.set_xlabel("Spectrogram patches replaced (%)")
        else:
            ax.set_title("Insertion — higher is better")
            ax.set_xlabel("Spectrogram patches restored (%)")

        ax.set_ylabel("Original predicted-class probability")
        ax.grid(alpha=0.3)
        ax.legend()

    n_samples = df["sample_index"].nunique()
    fig.suptitle(f"CNN XAI Faithfulness — {n_samples} Recordings")
    fig.tight_layout()

    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, dpi=300)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default="results/neural_faithfulness.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/figures/neural_faithfulness.png",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=5000)

    main(parser.parse_args())
