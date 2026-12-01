"""Unified one-click pipeline orchestrator for local verification, eval, and notebook build."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click ScratchLLM Capstone pipeline.")
    parser.add_argument(
        "--mode",
        choices=("smoke", "eval", "build-notebook", "all"),
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--save-smoke", action="store_true", help="Save smoke outputs if running smoke.")
    args = parser.parse_args()

    py = sys.executable

    if args.mode in ("smoke", "all"):
        _run([py, "-m", "unittest", "discover", "-s", "tests", "-v"])
        smoke_cmd = [py, "scripts/train_local_smoke.py"]
        if args.save_smoke:
            smoke_cmd.append("--save")
        _run(smoke_cmd)

    if args.mode in ("build-notebook", "all"):
        _run([py, "scripts/build_kaggle_notebook.py"])

    if args.mode in ("eval", "all"):
        ckpt_tok = PROJECT_ROOT / "checkpoints" / "tokenizer.json"
        if ckpt_tok.exists():
            _run([py, "scripts/run_eval.py"])
        else:
            print(
                "\n[INFO] No checkpoints/tokenizer.json found locally; skipping full checkpoint eval "
                "(run Kaggle notebook first or run --mode smoke)."
            )

    print("\n[PIPELINE COMPLETE]")


if __name__ == "__main__":
    main()
