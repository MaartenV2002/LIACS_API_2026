import argparse
from pathlib import Path

from api_project.llm_explanation.config import PipelineConfig
from api_project.llm_explanation.prepare_audio import prepare_audio
from api_project.llm_explanation.cnn_gradcam import run_cnn_gradcam
from api_project.llm_explanation.xai_regions import extract_xai_regions
from api_project.llm_explanation.focus_audio import create_focus_audio
from api_project.llm_explanation.audio_llm import (
    describe_focus_audio,
    describe_original_audio,
)


def run_pipeline(
    audio_path,
    config: PipelineConfig | None = None,
    llm_approach: str = "focus",
    audio_override: str | Path | None = None,
    original_prompt: str = "comparison",
):
    if config is None:
        config = PipelineConfig()

    folder = prepare_audio(audio_path)
    prediction, heatmap, spectrogram = run_cnn_gradcam(folder)
    plan = extract_xai_regions(folder, heatmap, spectrogram, config)
    focus_path = create_focus_audio(folder, plan, config)

    if llm_approach == "focus":
        description = describe_focus_audio(folder)

    elif llm_approach == "original":
        description = describe_original_audio(
            folder,
            prediction,
            plan,
            audio_override=audio_override,
            prompt_type=original_prompt,
        )

    else:
        raise ValueError(f"Unknown llm_approach: {llm_approach}")

    return {
        "folder": folder,
        "prediction": prediction,
        "plan": plan,
        "focus_path": focus_path,
        "description": description,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    run_pipeline(args.audio)