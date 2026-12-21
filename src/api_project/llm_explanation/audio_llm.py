import json
from pathlib import Path
from typing import Literal

from api_project.llm_explanation.audio_llm_client import (
    DEFAULT_URL,
    describe_audio,
)


FOCUSED_PROMPT = """
You are helping explain the prediction of an audio classification CNN to someone without technical knowledge.

The audio you receive has been processed using Grad-CAM, an explainable AI method that highlights parts of a recording that are important to the CNN's prediction.

Depending on the recording:
- Important time intervals have been extracted.
- Or important frequency ranges have been emphasized.

Your task is to describe the audible characteristics in this Grad-CAM-focused audio, helping the listener understand what acoustic evidence has been selected for inspection.

Focus on:
- Timing: continuous, intermittent, or repeated sounds and their rhythm.
- Texture: sharp, soft, rough, smooth, noisy, or tonal characteristics.
- Pitch: high, low, or changing frequencies.
- Dynamics: changes in loudness and intensity.

Rules:
- Describe only characteristics that are clearly audible.
- Do not guess the sound source, animal, object, or activity.
- Do not invent details that cannot be heard.
- Do not claim that these characteristics definitively caused the CNN's prediction.
- Do not claim to know how the focused audio differs from the original recording.
- Use simple, everyday language without technical jargon.
- Write 1-2 concise sentences.

Start your explanation with:
"The Grad-CAM-focused audio highlights..."

Output only the explanation.
"""


COMPARISON_PROMPT = """
You are explaining the prediction of an audio classification CNN.

CNN prediction:
{predicted_class}

The CNN was analyzed using Grad-CAM, which estimates which
time-frequency regions contributed to its prediction.

The following JSON summarizes the Grad-CAM analysis:
{xai_information}

How to interpret this information:

- "mode" indicates how important audio evidence was selected.
- If "mode" is "localized", the "intervals" contain selected time
  regions, represented by start and end sample indices.
- If "mode" is "sustained", the "bands" contain selected frequency
  ranges, represented by their lower and upper frequencies in Hz.
- "broad_time_coverage" and "high_time_coverage" describe how
  widely Grad-CAM activation is distributed across the recording.
- "importance_share" or "attribution_share" estimates the
  proportion of Grad-CAM activation associated with a region.

Listen to the provided audio recording.

Use the Grad-CAM information to identify which parts of the
recording the CNN emphasized.

Relate these important regions to the sounds you actually hear.
Describe their timing, pitch, texture, and intensity, and explain
how they might relate to the predicted class.

Write 2-3 sentences in simple language.
"""


AUDIO_ONLY_PROMPT = """
Listen to the provided audio recording.

Describe the sounds you actually hear.

Answer in 1-2 sentences.
"""


def describe_focus_audio(
    folder: str | Path,
    url: str = DEFAULT_URL,
) -> str:
    folder = Path(folder)

    description = describe_audio(
        folder / "xai_focus.wav",
        FOCUSED_PROMPT,
        url=url,
    )

    (folder / "acoustic_description.txt").write_text(
        description + "\n",
        encoding="utf-8",
    )

    return description


def describe_original_audio(
    folder: str | Path,
    prediction: dict,
    plan: dict,
    url: str = DEFAULT_URL,
    audio_override: str | Path | None = None,
    prompt_type: Literal["comparison", "audio_only"] = "comparison",
) -> str:
    folder = Path(folder)

    audio_path = (
        Path(audio_override)
        if audio_override is not None
        else folder / "original.wav"
    )

    if prompt_type == "comparison":
        prompt = COMPARISON_PROMPT.format(
            predicted_class=prediction["predicted_class"],
            xai_information=json.dumps(plan, indent=2),
        )
    elif prompt_type == "audio_only":
        prompt = AUDIO_ONLY_PROMPT
    else:
        raise ValueError(f"Unknown prompt type: {prompt_type}")

    return describe_audio(
        audio_path,
        prompt,
        url=url,
    )
