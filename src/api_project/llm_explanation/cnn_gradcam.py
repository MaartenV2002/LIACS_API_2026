import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from api_project.data_preprocessing.dataset import PROJECT_ROOT, load_metadata
from api_project.data_preprocessing.spectrograms import extract_log_mel_spectrogram
from api_project.neural.models import AudioClassifier
from api_project.xai.neural import GradCAM


DEFAULT_CHECKPOINT = PROJECT_ROOT / "models/neural/cnn_optuna.pt"
OVERLAY_ALPHA = 0.4


def save_images(
    folder: str | Path,
    spectrogram: np.ndarray,
    heatmap: np.ndarray,
):
    folder = Path(folder)

    plt.imsave(
        folder / "heatmap.png",
        heatmap,
        cmap="jet",
        vmin=0,
        vmax=1,
        origin="lower",
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    # Original spectrogram
    ax.imshow(
        spectrogram,
        origin="lower",
        aspect="auto",
        cmap="magma",
    )
    ax.set_title("Log-Mel Spectrogram")
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel bins")

    plt.tight_layout()
    plt.savefig(folder / "spectrogram.png", dpi=200)

    # Add the heatmap overlay on the same axes
    ax.imshow(
        heatmap,
        origin="lower",
        aspect="auto",
        cmap="jet",
        alpha=OVERLAY_ALPHA,
        vmin=0,
        vmax=1,
    )
    ax.set_title("Grad-CAM Overlay")

    plt.tight_layout()
    plt.savefig(folder / "heatmap_overlay.png", dpi=200)

    plt.close(fig)


def run_cnn_gradcam(
    folder: str | Path):
    folder = Path(folder)
    audio_path = folder / "original.wav"

    # Load audio
    audio, sr = sf.read(audio_path, dtype="float32")

    # Create the log-mel spectrogram for input
    spectrogram = extract_log_mel_spectrogram(
        audio=audio,
        sample_rate=sr,
    )

    # Load trained CNN
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(
        DEFAULT_CHECKPOINT,
        map_location=device,
        weights_only=True,
    )
    model = AudioClassifier(
        num_classes=checkpoint["num_classes"],
        channels=tuple(checkpoint["channels"]),
        dropout=checkpoint["dropout"],
        kernel_size=checkpoint["kernel_size"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Prepare the input for the model
    mean = checkpoint["normalization_mean"]
    std = checkpoint["normalization_std"]
    normalized = (spectrogram - mean) / (std + 1e-8)

    # Expects input shape (batch_size, channels, height, width), batch size = 1 and we only have channel
    x = torch.from_numpy(
        normalized.astype(np.float32)
    )[None, None].to(device)

    # CNN prediction
    with torch.no_grad():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)

        class_id = int(probabilities.argmax(dim=1).item())
        confidence = float(probabilities[0, class_id].item())

    # Get the actual category name
    df = load_metadata()

    class_names = (
        df.drop_duplicates("target")
        .set_index("target")["category"]
    )

    predicted_class = str(class_names.loc[class_id])

    # Get the actual class name
    filename = f"{folder.name}.wav"
    row = df.loc[df["filename"] == filename]

    if row.empty:
        raise ValueError(f"Can't find recording: {filename} in metadata")

    actual_class = str(row.iloc[0]["category"])
    actual_class_id = int(row.iloc[0]["target"])

    # Generate the Grad-CAM heatmap
    explainer = GradCAM(model)

    try:
        heatmap, _ = explainer.generate(
            x,
            target_class=class_id,
        )
    finally:
        explainer.close()

    heatmap = np.asarray(heatmap, dtype=np.float32)

    if heatmap.shape != spectrogram.shape:
        raise ValueError(
            f"Heatmap shape {heatmap.shape} does not match "
            f"spectrogram shape {spectrogram.shape}"
        )


    # Save image
    save_images(
        folder=folder,
        spectrogram=spectrogram,
        heatmap=heatmap,
    )
    prediction = {
        "predicted_class_id": class_id,
        "actual_class_id": actual_class_id,
        "predicted_class": predicted_class,
        "actual_class": actual_class,
        "confidence": round(confidence, 4),
        "xai_method": "Grad-CAM",
    }
    (folder / "prediction.json").write_text(
        json.dumps(prediction, indent=2),
        encoding="utf-8",
    )

    return prediction, heatmap, spectrogram
