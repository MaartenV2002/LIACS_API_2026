# Explainable Environmental Sound Classification Using Audio Language Models
Audio Processing and Indexing - Final Project

## Running the dashboard

### 1. Install dependencies
Install [uv](https://docs.astral.sh/uv/) and [llama.cpp](https://github.com/ggml-org/llama.cpp) that supports LFM3-Audio.

From the project root, run:

```bash
uv sync
```

### 2. Download ESC-50
Download the [ESC-50 dataset](https://github.com/karolpiczak/ESC-50) and create the dashboard index:

```bash
mkdir -p data
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git data/ESC-50
uv run python -m api_project.dashboard.create_index
```

The trained CNN checkpoint should already be present in the models/neural/cnn_optuna.pt.

### 3. Start the audio language model
Run the following command:

```bash
llama-server \
    -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M \
    --alias lfm3-audio \
    --temp 0 \
    --port 8080 \
    -ngl 0
```

Keep the server running while using the dashboard

### 4. Start the Streamlit Dashboard
Open a second terminal and run:

```bash
uv run streamlit run src/api_project/dashboard/app.py
```

After starting, the URL is displayed in the terminal (normally http://localhost:8501).


`start_demo.sh` is a convenience script for the original Linux setup and requires `ptyxis` and a `llama.cpp` executable located at ~/llama.cpp/build/bin/llama-server. It can be used to perform steps 3 and 4 simultaneously.

## Project Structure

```text
src/api_project/
├── analysis/            # Experimental results and visualizations
├── classical/           # Classical classifiers
├── dashboard/           # Streamlit dashboard
├── data_preprocessing/  # Audio feature extraction
├── llm_explanation/     # Focused audio and language explanations
├── neural/              # CNN training and optimization
└── xai/                 # Explainability methods and evaluation

data/                    # Dataset and preprocessed features
models/                  # Trained classification models
results/                 # Experimental results
```