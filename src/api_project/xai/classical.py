import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.pipeline import Pipeline


def explain_svm_shap(
    model: Pipeline,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    target_class: int,
    max_evals: int = 200,
) -> np.ndarray:
    def predict_target_probability(X):
        return model.predict_proba(X)[:, target_class]

    explainer = shap.PermutationExplainer(
        predict_target_probability,
        shap.maskers.Independent(X_background),
    )

    explanation = explainer(X_explain, max_evals=max_evals)

    return explanation.values


def global_feature_importance(values: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(values), axis=0)


def plot_feature_importance(
    values: np.ndarray,
    feature_names: list[str],
    title: str,
    top_k: int = 10,
    xlabel: str = "Contribution to target-class probability",
) -> None:
    values = np.asarray(values).ravel()
    top_indices = np.argsort(np.abs(values))[-top_k:]

    plt.figure(figsize=(10, 5))
    plt.barh(
        [feature_names[i] for i in top_indices],
        values[top_indices],
    )
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.show()
