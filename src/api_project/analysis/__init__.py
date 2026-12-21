import numpy as np

def curve_auc(curves: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    return np.trapezoid(curves, x=fractions, axis=1) / (
        fractions[-1] - fractions[0]
    )


def bootstrap_ci(
    differences: np.ndarray,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)

    bootstrap_means = [
        rng.choice(differences, size=len(differences), replace=True).mean()
        for _ in range(n_bootstrap)
    ]

    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(lower), float(upper)
