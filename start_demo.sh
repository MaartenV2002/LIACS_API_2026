#!/usr/bin/env bash

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Terminal 1: LFM3-Audio
ptyxis --new-window -- bash -c "
    ~/llama.cpp/build/bin/llama-server \
        -hf LiquidAI/LFM3-Audio-2B-GGUF:Q4_K_M \
        --alias lfm3-audio \
        --temp 0 \
        --port 8080 \
        -ngl 0
    exec bash
" &

# Terminal 2: Streamlit
ptyxis --new-window -- bash -c "
    cd '$PROJECT_DIR'
    uv run streamlit run src/api_project/dashboard/app.py
    exec bash
" &