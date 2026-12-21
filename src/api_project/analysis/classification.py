
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
NUM_CLASSES = 50


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # For each sample we have multiple entries (one per explanation method)
    # Only keep one
    return (
        df[["sample_index", "actual_class", "predicted_class"]]
        .drop_duplicates(subset="sample_index")
        .sort_values("sample_index")
    )


def analyze_model(name: str, df: pd.DataFrame, output_dir: Path) -> None:
    y_true = df["actual_class"].to_numpy()
    y_pred = df["predicted_class"].to_numpy()

    print(f"\n{name} Classification Results")
    print(f"Recordings evaluated: {len(df)}")
    print(f"Accuracy:        {accuracy_score(y_true, y_pred):.4f}")
    print(f"Macro precision: {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Macro recall:    {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Macro F1-score:  {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        output_dict=True,
        zero_division=0,
    )

    class_results = pd.DataFrame([
        {
            "class": class_index,
            "precision": report[str(class_index)]["precision"],
            "recall": report[str(class_index)]["recall"],
            "f1_score": report[str(class_index)]["f1-score"],
            "support": report[str(class_index)]["support"],
        }
        for class_index in range(NUM_CLASSES)
    ])
    class_results["accuracy"] = class_results["recall"]

    class_results.to_csv(
        output_dir / f"{name.lower()}_per_class.csv",
        index=False,
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
    )

    fig, ax = plt.subplots(figsize=(15, 13))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(NUM_CLASSES),
    )
    display.plot(
        ax=ax,
        cmap="Blues",
        include_values=False,
        colorbar=True,
    )

    ax.set_title(f"{name} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{name.lower()}_confusion_matrix.png",
        dpi=300,
    )
    plt.close(fig)

    print("\nFive classes with the lowest accuracy:")
    print(
        class_results.nsmallest(5, "accuracy")[
            ["class", "accuracy", "support"]
        ].to_string(index=False)
    )


def main(args: argparse.Namespace) -> None:
    svm = load_predictions(PROJECT_ROOT / args.svm)
    cnn = load_predictions(PROJECT_ROOT / args.cnn)

    # Compare the models on the same recordings.
    common_indices = np.intersect1d(
        svm["sample_index"],
        cnn["sample_index"],
    )

    svm = svm[svm["sample_index"].isin(common_indices)]
    cnn = cnn[cnn["sample_index"].isin(common_indices)]

    output_dir = PROJECT_ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    analyze_model("SVM", svm, output_dir)
    analyze_model("CNN", cnn, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--svm",
        type=str,
        default="results/classical_faithfulness.csv",
    )
    parser.add_argument(
        "--cnn",
        type=str,
        default="results/neural_faithfulness.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/classification",
    )

    main(parser.parse_args())
