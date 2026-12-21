from typing import Literal

import numpy as np
from sklearn.pipeline import Pipeline
import torch


def svm_deletion_curve(
    model: Pipeline,
    sample: np.ndarray,
    importance: np.ndarray,
    X_replacement: np.ndarray,
    fractions: np.ndarray,
    random_seed: int = 42,
    n_random: int = 20,
    replacement: Literal["mean", "background"] = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    sample = sample.reshape(1, -1)
    importance = importance.ravel()
    target_class = int(model.predict(sample)[0])

    # Get average value of all replacement samples for each feature, to use as a baseline
    baseline = X_replacement.mean(axis=0)

    # Rank positive contributions first
    ranked_features = np.argsort(importance)[::-1]

    rng = np.random.default_rng(random_seed)

    guided_probs = []
    random_probs = []
    for fraction in fractions:
        n_remove = int(round(fraction * sample.shape[1]))
        important_features = ranked_features[:n_remove]

        guided_scores = []
        random_scores = []

        if replacement == "mean":
            # Replace important features with mean values
            modified = sample.copy()
            modified[0, important_features] = baseline[important_features]

            # Check the impact of replacing the important features with the mean values
            guided_scores.append(model.predict_proba(modified)[0, target_class])

        # Repeat multiple times to average over random background samples
        for _ in range(n_random):
            if replacement == "background":
                # Choose a random background sample to replace important features
                replacement_values = X_replacement[rng.integers(len(X_replacement))]

                # Replace
                modified = sample.copy()
                modified[0, important_features] = replacement_values[important_features]

                # Check impact
                guided_scores.append(model.predict_proba(modified)[0, target_class])
            else:
                replacement_values = baseline

            # Random deletion, using the replacement values
            selected = rng.choice(
                sample.shape[1],
                size=n_remove,
                replace=False,
            )
            modified = sample.copy()
            modified[0, selected] = replacement_values[selected]
            random_scores.append(model.predict_proba(modified)[0, target_class])

        guided_probs.append(np.mean(guided_scores))
        random_probs.append(np.mean(random_scores))

    return (
        np.array(guided_probs),
        np.array(random_probs),
    )


def create_ranked_patches(
    height: int,
    width: int,
    patch_size: tuple[int, int],
    heatmap: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    patch_h, patch_w = patch_size

    # Make non-overlapping patches
    patches = [
        (row, min(row + patch_h, height), column, min(column + patch_w, width))
        for row in range(0, height, patch_h)
        for column in range(0, width, patch_w)
    ]

    # For each patch, compute the mean importance score from the heatmap
    scores = np.array([heatmap[r0:r1, c0:c1].mean() for r0, r1, c0, c1 in patches])

    # Rank patches by importance
    # Keep ordering same if two patches have the same score
    ranked = np.argsort(-scores, kind="stable")

    return patches, ranked


def cnn_deletion_curve(
    model,
    spectrogram,
    heatmap: np.ndarray,
    target_class: int,
    fractions: np.ndarray,
    patch_size: tuple[int, int] = (8, 16),
    n_random: int = 20,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = spectrogram.shape[-2:]

    # Make non-overlapping patches and rank them by importance
    patches, ranked = create_ranked_patches(
        height,
        width,
        patch_size,
        heatmap,
    )

    rng = np.random.default_rng(random_seed)
    model.eval()
    spectrogram = spectrogram.detach()

    with torch.no_grad():
        original_prob = model(spectrogram).softmax(dim=1)[0, target_class].item()

    guided_probs = []
    random_probs = []
    for fraction in fractions:
        n_remove = int(round(fraction * len(patches)))
        if n_remove == 0:
            guided_probs.append(original_prob)
            random_probs.append(original_prob)
            continue

        # The first removes the most important patches, the rest (n_random) removes random patches
        batch = spectrogram.repeat(n_random + 1, 1, 1, 1)

        # Replace the most important patches with zeros for the first batch element
        for index in ranked[:n_remove]:
            r0, r1, c0, c1 = patches[index]
            batch[0, 0, r0:r1, c0:c1] = 0.0

        # Replace random patches with zeros for the remaining batch elements
        for repetition in range(n_random):
            random_indices = rng.choice(len(patches), size=n_remove, replace=False)
            for index in random_indices:
                r0, r1, c0, c1 = patches[index]
                batch[repetition + 1, 0, r0:r1, c0:c1] = 0.0

        # Compute the probabilities for the target class for all elements
        with torch.no_grad():
            probabilities = model(batch).softmax(dim=1)[:, target_class].cpu().numpy()

        guided_probs.append(float(probabilities[0]))
        random_probs.append(float(probabilities[1:].mean()))

    return np.asarray(guided_probs), np.asarray(random_probs)


def cnn_insertion_curve(
    model,
    spectrogram,
    heatmap: np.ndarray,
    target_class: int,
    fractions: np.ndarray | None = None,
    patch_size: tuple[int, int] = (8, 16),
    n_random: int = 20,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = spectrogram.shape[-2:]

    patches, ranked = create_ranked_patches(
        height,
        width,
        patch_size,
        heatmap,
    )

    rng = np.random.default_rng(random_seed)

    # n_random orderings of the patches
    random_rankings = [rng.permutation(len(patches)) for _ in range(n_random)]


    model.eval()
    spectrogram = spectrogram.detach()

    # Baseline to start with in which we add the patches back
    baseline = torch.zeros_like(spectrogram)

    with torch.no_grad():
        baseline_prob = model(baseline).softmax(dim=1)[0, target_class].item()

    guided_probs = []
    random_probs = []
    for fraction in fractions:
        n_restore = int(round(fraction * len(patches)))
        if n_restore == 0:
            guided_probs.append(baseline_prob)
            random_probs.append(baseline_prob)
            continue

        # Batch of 21, First element is once again the xai guided restoration
        # last 20 are random
        batch = baseline.repeat(n_random + 1, 1, 1, 1)

        # Restore the most important patches for the first batch element
        for index in ranked[:n_restore]:
            r0, r1, c0, c1 = patches[index]
            batch[0, 0, r0:r1, c0:c1] = spectrogram[0, 0, r0:r1, c0:c1]

        # Randomly restore patches for the remaining batch elements
        for repetition, random_ranking in enumerate(random_rankings):
            for index in random_ranking[:n_restore]:
                r0, r1, c0, c1 = patches[index]
                batch[repetition + 1, 0, r0:r1, c0:c1] = spectrogram[0, 0, r0:r1, c0:c1]

        with torch.no_grad():
            probabilities = model(batch).softmax(dim=1)[:, target_class].cpu().numpy()

        guided_probs.append(float(probabilities[0]))
        random_probs.append(float(probabilities[1:].mean()))

    return np.asarray(guided_probs), np.asarray(random_probs)
