from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.patches import Rectangle
from scipy.ndimage import label

from api_project.llm_explanation.config import PipelineConfig

HOP_LENGTH = 256

def connected_regions(heatmap, sr, duration, config):
    # Find contiguous time-frequency regions of high Grad-CAM attribution.
    labeled, count = label(
        heatmap >= config.high_threshold,          # Only consider important time-frequency bins
        structure=np.ones((3, 3), dtype=int),   # Combine all 8-connected neighbors into a single region
    )


    result = []
    # 0 is the background label
    for region_id in range(1, count + 1):
        mel_idx, frame_idx = np.where(labeled == region_id)

        # Regions shouldn't be too small
        if frame_idx.size < config.min_region_pixels:
            continue

        # Convert frame indices to start and end time in seconds
        start = min(duration, float(frame_idx.min()) * HOP_LENGTH / sr)
        end = min(duration, float(frame_idx.max() + 1) * HOP_LENGTH / sr)

        # Sanity check: skip any region that has no duration
        if end <= start:
            continue

        result.append({
            "start_s": start,
            "end_s": end,
            "importance_share": float(heatmap[mel_idx, frame_idx].sum() / float(heatmap.sum())),
        })

    return sorted(result, key=lambda r: r["importance_share"], reverse=True)


def merge_intervals(intervals):
    # After adding context, some intervals may overlap -> merge them
    merged = []
    for current in sorted(intervals, key=lambda r: r["start_sample"]):
        if merged and current["start_sample"] <= merged[-1]["end_sample"]:
            # Combine them and add their importance shares
            merged[-1]["end_sample"] = max(merged[-1]["end_sample"], current["end_sample"])
            merged[-1]["importance_share"] += current["importance_share"]
        else:
            merged.append(current.copy())
    return merged


def mel_bin_edges_hz(n_mels, sr):
    # Estimate the boundaries of each mel bin in Hz (since librosa uses a triangular filterbank)
    # Get the center of the mel bins in Hz
    centers = librosa.mel_frequencies(
        n_mels=n_mels,
        fmin=0,
        fmax=sr / 2
    )

    # Convert to mel scale
    mel = librosa.hz_to_mel(centers)

    # Create an array of edges
    edges = np.empty(n_mels + 1, dtype=float)

    # Calculate midpoints between the mel bin centers and convert back to Hz
    edges[1:-1] = librosa.mel_to_hz((mel[:-1] + mel[1:]) / 2)

    # Set the first and last edges to 0 Hz and Nyquist frequency
    edges[0], edges[-1] = 0.0, sr / 2

    # Return the edges of each mel bin in hz
    return edges


def select_important_frequency_bands(heatmap, sr, config):
    # Check how important each frequency bin is on average across the entire track
    frequency_importance = heatmap.mean(axis=1)

    # Find the most important frequency bands
    chosen = frequency_importance >= config.band_importance_threshold * float(frequency_importance.max())
    
    # Get the connected frequency bands
    labeled, count = label(chosen)

    # Get the edges of the mel bins in Hz
    edges = mel_bin_edges_hz(len(frequency_importance), sr)


    bands = []
    for region_id in range(1, count + 1):
        # Get the indices of the mel bins that belong to this region
        bins = np.flatnonzero(labeled == region_id)

        # Ignore small bands
        if bins.size < config.min_band_mels:
            continue

        # Get the low and high mel bin indices -> used to get the corresponding frequencies in Hz
        lo, hi = int(bins.min()), int(bins.max()) + 1
        bands.append({
            "low_mel_bin": lo,
            "high_mel_bin": hi,
            "low_hz": float(edges[lo]),
            "high_hz": float(edges[hi]),
            "attribution_share": float(frequency_importance[lo:hi].sum() / frequency_importance.sum()),
        })

    # If no bands were found, just select the single most important mel bin and its neighbors
    if not bands:
        peak = int(np.argmax(frequency_importance))
        lo, hi = max(0, peak - 1), min(len(frequency_importance), peak + 2)
        bands = [{
            "low_mel_bin": lo,
            "high_mel_bin": hi,
            "low_hz": float(edges[lo]),
            "high_hz": float(edges[hi]),
            "attribution_share": float(frequency_importance[lo:hi].sum() / frequency_importance.sum()),
        }]

    bands.sort(key=lambda b: b["attribution_share"], reverse=True)
    return bands[:config.max_bands]


def visualize_xai_regions(folder, spectrogram, plan, sr):
    n_mels = spectrogram.shape[0]
    duration = plan["duration_s"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(
        spectrogram,
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
        extent=[0, duration, -0.5, n_mels - 0.5],
        zorder=0,
    )

    # Draw the selected regions on top of the spectrogram
    if plan["mode"] == "localized":
        # For each selected region, draw a box around it
        for i, interval in enumerate(plan["intervals"], 1):
            start, end = interval["start_sample"] / sr, interval["end_sample"] / sr

            # Draw vertical highlighted area
            ax.axvspan(start, end, color="lime", alpha=0.25, zorder=1)

            # Draw two lines at the start and end of the region
            ax.axvline(start, color="lime", linewidth=1.5, zorder=2)
            ax.axvline(end, color="lime", linewidth=1.5, zorder=2)

            # Draw text
            ax.text(
                (start + end) / 2,
                n_mels - 3,
                f"R{i}",
                ha="center",
                va="top",
                color="lime",
                fontweight="bold",
                zorder=3
            )

    elif plan["mode"] == "sustained":
        # For each selected frequency band, draw a box around it
        for i, band in enumerate(plan["bands"], 1):

            # Use the stored mel-bin boundaries directly
            low_y = band["low_mel_bin"] - 0.5
            high_y = band["high_mel_bin"] - 0.5

            # Draw a rectangle around the selected frequency band
            rect = Rectangle(
                (0, low_y),
                duration,
                high_y - low_y,
                fill=False,
                edgecolor="lime",
                linewidth=2,
                zorder=2
            )
            ax.add_patch(rect)

            # Draw text
            ax.text(
                0.03,
                min(high_y, n_mels - 0.5),
                f"B{i}",
                va="top",
                color="lime",
                fontweight="bold",
                zorder=3
            )
    else:
        raise ValueError(f"Unknown mode: {plan['mode']}")

    ax.set_title(f"Grad-CAM audio selection — {plan['mode']}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Mel bin")
    ax.set_xlim(0, duration)
    ax.set_ylim(-0.5, n_mels - 0.5)
    fig.tight_layout()
    fig.savefig(folder / "xai_regions_overlay.png", dpi=200)
    plt.close(fig)


def extract_xai_regions(
    folder: str | Path,
    heatmap: np.ndarray,
    spectrogram: np.ndarray,
    config: PipelineConfig,
) -> dict:
    # Load the original audio
    folder = Path(folder)
    info = sf.info(folder / "original.wav")
    sr = int(info.samplerate)
    n_samples = int(info.frames)
    duration = n_samples / sr

    if heatmap.shape != spectrogram.shape:
        raise ValueError("Heatmap and spectrogram shapes do not match")

    heatmap = np.maximum(heatmap, 0)

    if heatmap.max() <= 0:
        raise ValueError("Empty Grad-CAM heatmap")

    # Normalize
    heatmap /= float(heatmap.max())

    # Measure how much of the track is covered by moderate or high Grad cam score
    broad_coverage = float(np.any(heatmap >= config.broad_threshold, axis=0).mean())
    high_coverage = float(np.any(heatmap >= config.high_threshold, axis=0).mean())

    # Get the longest region of high grad cam score
    regions = connected_regions(heatmap, sr, duration, config)
    longest = max((r["end_s"] - r["start_s"] for r in regions), default=0.0)

    # Chech if the prediction is attributed to a sustained pattern throughout the track
    # Or a few localized regions
    sustained = (
        broad_coverage >= config.sustained_broad_coverage
        and high_coverage >= config.sustained_high_coverage
        and longest >= config.sustained_min_connected_duration * duration
    ) if config.forced_plan is None else config.forced_plan == "sustained"

    plan = {
        "mode": "sustained" if sustained else "localized",
        "duration_s": duration,
        "broad_time_coverage": round(broad_coverage, 4),
        "high_time_coverage": round(high_coverage, 4),
    }
    if sustained:
        plan.update({
            "bands": select_important_frequency_bands(heatmap, sr, config),
        })
    else:
        intervals = []
        # Select up to X most important regions, and add a bit of context to each side
        for r in regions[:config.max_regions]:
            # Convert the start and end times to sample indices
            a = max(0, int(np.floor((r["start_s"] - config.context_s) * sr)))
            b = min(n_samples, int(np.ceil((r["end_s"] + config.context_s) * sr)))
            intervals.append({
                "start_sample": a,
                "end_sample": b,
                "importance_share": round(r["importance_share"], 4)
            })
        # Merge overlapping intervals
        merged = merge_intervals(intervals)
        if not merged:
            raise ValueError("No localized attribution intervals were selected")

        plan.update({
            "intervals": merged,
        })

    # Create visualization of the selected regions
    visualize_xai_regions(folder, spectrogram, plan, sr)
    return plan
