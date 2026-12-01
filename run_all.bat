@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo   ScratchLLM Capstone - One-Click Verification ^& Pipeline
echo ============================================================

python -m unittest discover -s tests -v
if errorlevel 1 exit /b 1

python scripts/train_local_smoke.py
if errorlevel 1 exit /b 1

python scripts/build_kaggle_notebook.py
if errorlevel 1 exit /b 1

if exist "checkpoints\tokenizer.json" (
    echo Running checkpoint evaluation ^& plot generation...
    python scripts/run_eval.py
    if errorlevel 1 exit /b 1
) else (
    echo [INFO] No local Kaggle checkpoints found yet; skipping full checkpoint eval.
)

echo ============================================================
echo   All checks passed! Launch Gradio demo with:
echo     python app/gradio_demo.py
echo ============================================================
