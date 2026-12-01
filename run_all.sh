#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  ScratchLLM Capstone - One-Click Verification & Pipeline"
echo "============================================================"

python -m unittest discover -s tests -v
python scripts/train_local_smoke.py
python scripts/build_kaggle_notebook.py

if [ -f "checkpoints/tokenizer.json" ]; then
    echo "Running checkpoint evaluation & plot generation..."
    python scripts/run_eval.py
else
    echo "[INFO] No local Kaggle checkpoints found yet; skipping full checkpoint eval."
fi

echo "============================================================"
echo "  All checks passed! Launch Gradio demo with:"
echo "    python app/gradio_demo.py"
echo "============================================================"
