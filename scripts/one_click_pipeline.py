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
    parser.add_argument("--offline", action="store_true", help="Run evaluation with offline deterministic datasets.")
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
        ckpt_dir = PROJECT_ROOT / "checkpoints"
        ckpt_tok = ckpt_dir / "tokenizer.json"
        model_ckpts = [
            ckpt_dir / fname
            for fname in ("base_pretrained.pt", "sft_full_ft.pt", "sft_lora_r8.pt", "sft_dora_r8.pt", "dpo_aligned.pt")
        ]
        has_model = any(p.exists() for p in model_ckpts)
        if ckpt_tok.exists() and has_model:
            eval_cmd = [py, "scripts/run_eval.py"]
            if args.offline:
                eval_cmd.append("--offline")
            _run(eval_cmd)
        else:
            msg = (
                "\n[INFO] Thiếu checkpoints/tokenizer.json hoặc tệp trọng số .pt trong checkpoints/.\n"
                "Hãy tải lại từ Kaggle bằng lệnh:\n"
                "  kaggle kernels output vnchngnguyn/capstone-llm-alignment-from-scratch -p kaggle_out\n"
                "rồi copy các tệp trong kaggle_out/checkpoints/ vào checkpoints/ trước khi chạy --mode eval."
            )
            if args.mode == "eval":
                print(msg)
                sys.exit(1)
            print(msg + "\nBỏ qua bước eval trong --mode all (chỉ giữ smoke & build-notebook).")

    print("\n[PIPELINE COMPLETE]")


if __name__ == "__main__":
    main()
