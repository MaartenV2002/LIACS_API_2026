from dataclasses import asdict
import json
from pathlib import Path

import streamlit as st

from api_project.data_preprocessing.dataset import PROJECT_ROOT
from api_project.llm_explanation.config import PipelineConfig
from api_project.llm_explanation.pipeline import run_pipeline
from api_project.llm_explanation.audio_llm import (
    AUDIO_ONLY_PROMPT,
    COMPARISON_PROMPT,
    FOCUSED_PROMPT,
)
from api_project.llm_explanation.audio_llm_client import describe_audio


STYLE = """
<style>
    h1 { font-size: 4rem !important; }
    h2, h3 { font-size: 2.8rem !important; }
    .stMarkdown p { font-size: 1.7rem !important; }
    [data-testid="stWidgetLabel"] p { font-size: 1.5rem !important; }
    [data-testid="stMetricValue"] { font-size: 3rem !important; }
    [data-testid="stMetricLabel"] p { font-size: 1.5rem !important; }
</style>
"""


class Dashboard:
    AUDIO_DIR = PROJECT_ROOT / "data" / "ESC-50" / "audio"
    STRATEGIES = {"Automatic": None, "Localized": "localized", "Sustained": "sustained"}
    VIEWS = {
        "Spectrogram": "spectrogram.png",
        "Grad-CAM only": "heatmap.png",
        "Spectrogram + Grad-CAM": "heatmap_overlay.png",
    }

    def __init__(self):
        index_path = PROJECT_ROOT / "data" / "audio_index.json"
        with index_path.open(encoding="utf-8") as file:
            self.audio_index = json.load(file)
    
        defaults = asdict(PipelineConfig())
        for name, value in defaults.items():
            if name != "forced_plan" and name not in st.session_state:
                st.session_state[name] = value

        if "strategy" not in st.session_state:
            st.session_state["strategy"] = "Automatic"

    @staticmethod
    def reset_config():
        for name, value in asdict(PipelineConfig()).items():
            if name != "forced_plan":
                st.session_state[name] = value
        st.session_state["strategy"] = "Automatic"

    def display_llm_prompt(self, approach: str) -> None:
        prompts = {
            "focus": FOCUSED_PROMPT,
            "original": COMPARISON_PROMPT,
            "audio_only": AUDIO_ONLY_PROMPT,
        }
        with st.expander("Audio LLM prompt"):
            st.code(prompts[approach], language="text")

    def select_recording(self, label: str, key: str) -> Path:
        class_label = "Sound class" if key == "cnn" else f"{label} sound class"
        recording_label = "Recording" if key == "cnn" else f"{label} recording"

        class_col, recording_col = st.columns(2)
        with class_col:
            sound_class = st.selectbox(
                class_label,
                list(self.audio_index),
                format_func=lambda value: value.replace("_", " ").title(),
                key=f"{key}_class",
                width="stretch",
            )

        recordings = self.audio_index[sound_class]
        with recording_col:
            recording_title = st.selectbox(
                recording_label,
                list(recordings),
                key=f"{key}_recording",
                width="stretch",
            )
        return self.AUDIO_DIR / recordings[recording_title]

    def select_llm_options(self) -> tuple[str, Path | None, str]:
        approach_col, override_col = st.columns(2, vertical_alignment="bottom")
        with approach_col:
            approach = st.selectbox(
                "Audio LLM approach",
                [
                    "Current (Grad-CAM-focused audio)",
                    "Original (full audio + XAI information)",
                    "Describe sound only (no CNN or Grad-CAM)",
                ],
                width="stretch",
            )
        if approach.startswith("Current"):
            return "focus", None, "comparison"
        if approach.startswith("Describe sound only"):
            return "audio_only", None, "audio_only"

        audio_override = None
        with override_col:
            override_enabled = st.checkbox("Use different audio for the Audio LLM")
        if override_enabled:
            audio_override = self.select_recording("Audio LLM", "llm")
            st.audio(audio_override)

        return "original", audio_override, "comparison"

    def configure_xai(self) -> PipelineConfig:
        with st.expander("XAI configuration"):
            st.selectbox("XAI strategy", list(self.STRATEGIES), key="strategy")

            region_col, frequency_col, automatic_col = st.columns(3, gap="large")

            with region_col:
                st.subheader("Region selection")
                st.slider("High activation threshold", 0.0, 1.0, step=0.05, key="high_threshold")
                st.number_input("Minimum region pixels", min_value=1, key="min_region_pixels")
                st.number_input("Maximum regions", min_value=1, key="max_regions")
                st.slider("Context around intervals (seconds)", 0.0, 1.0, step=0.05, key="context_s")
                st.slider("Silence between intervals (seconds)", 0.0, 1.0, step=0.05, key="separator_s")

            with frequency_col:
                st.subheader("Frequency selection")
                st.slider("Band importance threshold", 0.0, 1.0, step=0.05, key="band_importance_threshold")
                st.number_input("Minimum band width (mel bins)", min_value=1, key="min_band_mels")
                st.number_input("Maximum frequency bands", min_value=1, key="max_bands")
                st.slider("Selected frequencies gain (dB)", -20.0, 20.0, step=0.5, key="gain_db_selected")
                st.slider("Other frequencies gain (dB)", -30.0, 10.0, step=0.5, key="gain_db_elsewhere")

            with automatic_col:
                st.subheader("Automatic strategy selection")
                st.slider("Broad activation threshold", 0.0, 1.0, step=0.05, key="broad_threshold")
                st.slider("Required broad time coverage", 0.0, 1.0, step=0.05, key="sustained_broad_coverage")
                st.slider("Required high time coverage", 0.0, 1.0, step=0.05, key="sustained_high_coverage")
                st.slider(
                    "Minimum connected duration (fraction)",
                    0.0, 1.0, step=0.05,
                    key="sustained_min_connected_duration",
                )

            st.button("Reset to defaults", on_click=self.reset_config)

        values = {
            name: st.session_state[name]
            for name in asdict(PipelineConfig())
            if name != "forced_plan"
        }
        return PipelineConfig(
            **values,
            forced_plan=self.STRATEGIES[st.session_state["strategy"]],
        )

    def run_analysis(
        self,
        audio_path: Path,
        config: PipelineConfig,
        approach: str,
        audio_override: Path | None,
        original_prompt: str,
    ):
        if st.button("Run analysis"):
            with st.spinner("Analyzing audio..."):
                if approach == "audio_only":
                    result = {
                        "folder": None,
                        "description": describe_audio(audio_path, AUDIO_ONLY_PROMPT),
                    }
                else:
                    result = run_pipeline(
                        audio_path,
                        config,
                        llm_approach=approach,
                        audio_override=audio_override,
                        original_prompt=original_prompt,
                    )
                result.update(
                    filename=audio_path.name,
                    llm_approach=approach,
                    original_prompt=original_prompt,
                    audio_override=audio_override,
                )
                st.session_state["result"] = result

    @staticmethod
    def display_results(result: dict):
        if result["llm_approach"] == "audio_only":
            st.caption(f"Analysis of: {result['filename']}")
            st.subheader("Listen to the audio")
            st.audio(Dashboard.AUDIO_DIR / result["filename"])
            st.subheader("Audio LLM explanation")
            st.write(result["description"])
            return

        folder = Path(result["folder"])
        plan = result["plan"]
        prediction = result["prediction"]

        st.caption(f"Analysis of: {result['filename']}")

        st.subheader("CNN prediction")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted class", prediction["predicted_class"].replace("_", " ").title())
        with col2:
            st.metric("Confidence", f"{prediction['confidence'] * 100:.2f}%")
        with col3:
            st.metric("Ground truth", prediction["actual_class"].replace("_", " ").title())

        st.subheader("XAI selection")
        if plan["mode"] == "localized":
            st.write("**Strategy:** Localized time intervals")
            st.write(
                "Grad-CAM identified specific moments of interest. "
                "These intervals were extracted with a small amount of surrounding context."
            )
            st.write(f"**Selected intervals:** {len(plan['intervals'])}")
        else:
            st.write("**Strategy:** Sustained frequency emphasis")
            st.write(
                "Grad-CAM highlighted evidence spread across the recording. "
                "Important frequency ranges were emphasized while other frequencies were reduced."
            )
            st.write(f"**Selected frequency bands:** {len(plan['bands'])}")

        with st.expander("XAI Plan (JSON)"):
            st.json(plan)

        st.subheader("Grad-CAM visualizations")
        view = st.selectbox("Visualization", list(Dashboard.VIEWS), index=2, width=250)
        col1, col2 = st.columns(2)
        with col1:
            st.image(folder / Dashboard.VIEWS[view], width="stretch")
        with col2:
            st.image(folder / "xai_regions_overlay.png", width="stretch")

        st.subheader("Listen to the audio")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Original audio")
            st.audio(folder / "original.wav")
        with col2:
            st.write("Grad-CAM-focused audio")
            st.audio(folder / "xai_focus.wav")

        st.subheader("Audio LLM explanation")
        if result["llm_approach"] == "focus":
            approach_label = "Current — Grad-CAM-focused audio"
        else:
            approach_label = "Original — Full audio + CNN prediction + XAI information"
        st.write(f"**Approach:** {approach_label}")

        if result.get("audio_override") is not None:
            st.caption(f"Audio LLM input overridden with: {Path(result['audio_override']).name}")

        st.write(result["description"])

    def run(self):
        st.title("XAI-Guided Audio Explanation")
        st.write("Explore the acoustic evidence selected by Grad-CAM.")

        audio_path = self.select_recording("CNN", "cnn")
        approach, audio_override, original_prompt = self.select_llm_options()
        self.display_llm_prompt(approach)
        config = self.configure_xai()

        self.run_analysis(audio_path, config, approach, audio_override, original_prompt)

        if "result" in st.session_state:
            self.display_results(st.session_state["result"])


if __name__ == "__main__":
    st.set_page_config(page_title="XAI Audio Explanation", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    Dashboard().run()
