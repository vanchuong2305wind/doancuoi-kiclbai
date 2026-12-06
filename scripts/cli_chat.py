"""Interactive terminal CLI Alignment & Safety Chat for ScratchLLM (Track B)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.alignment.guardrails import SafetyGuardrailPipeline, ScratchSafetyClassifier
from src.alignment.lora import (
    apply_lora_to_model,
    load_lora_state_dict,
    summarize_peft_parameters,
)
from src.config import ModelConfig
from src.core.transformer import ScratchLLM
from src.inference.generator import AutoregressiveGenerator
from src.tokenizer.bpe_tokenizer import BytePairTokenizer


def load_or_init_tokenizer(tokenizer_path: Path) -> BytePairTokenizer:
    """Load trained BytePairTokenizer or build a tiny fallback tokenizer."""
    if tokenizer_path.exists():
        return BytePairTokenizer.load(str(tokenizer_path))

    print(f"[Cảnh báo] Không tìm thấy {tokenizer_path}. Khởi tạo BPE tokenizer demo tạm thời.")
    tok = BytePairTokenizer()
    tok.train(
        [
            "<|user|>Instruction: Hello!\n<|assistant|>Hello! How can I help you safely today?<|eos|>",
            "Once upon a time, a friendly robot learned alignment and safety.",
        ]
        * 4,
        vocab_size=512,
        min_frequency=2,
        verbose=False,
    )
    return tok


def _load_scratch_checkpoint(ckpt_path: Path, vocab_size: int) -> ScratchLLM:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "config" in payload and "state_dict" in payload:
        cfg_obj = payload["config"]
        cfg = ModelConfig(**cfg_obj) if isinstance(cfg_obj, dict) else cfg_obj
        sd = payload["state_dict"]
    else:
        cfg = ModelConfig(vocab_size=vocab_size)
        sd = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    model = ScratchLLM(cfg)
    sd_load = dict(sd) if isinstance(sd, dict) else sd
    if isinstance(sd_load, dict) and cfg.tie_weights and "lm_head.weight" not in sd_load and "tok_emb.weight" in sd_load:
        sd_load["lm_head.weight"] = sd_load["tok_emb.weight"]
    model.load_state_dict(sd_load, strict=False)
    return model


def load_variant_model(
    variant: str,
    vocab_size: int,
    base_ckpt: Optional[Path] = None,
    adapter_ckpt: Optional[Path] = None,
    device: str = "cpu",
    checkpoints_dir: Optional[Path] = None,
) -> ScratchLLM:
    """Load Base / SFT-LoRA / SFT-DoRA / DPO-Aligned ScratchLLM from merged checkpoints first."""
    ckpt_root = checkpoints_dir if checkpoints_dir is not None else (ROOT_DIR / "checkpoints")
    merged_map = {
        "base": ckpt_root / "base_pretrained.pt",
        "sft_lora": ckpt_root / "sft_lora_r8.pt",
        "sft_dora": ckpt_root / "sft_dora_r8.pt",
        "dpo_aligned": ckpt_root / "dpo_aligned.pt",
    }

    # Prefer direct merged variant checkpoint unless an explicit adapter checkpoint was requested.
    merged_ckpt = merged_map.get(variant)
    if adapter_ckpt is None and merged_ckpt is not None and merged_ckpt.exists():
        model = _load_scratch_checkpoint(merged_ckpt, vocab_size)
        print(f"[Info] Đã nạp checkpoint đã gộp ({variant}): {merged_ckpt}")
        return model.to(device).eval()

    # Fallback: load base reference model + adapter weights.
    if variant == "dpo_aligned" and (ckpt_root / "sft_dora_r8.pt").exists():
        resolved_base = ckpt_root / "sft_dora_r8.pt"
    else:
        resolved_base = base_ckpt if base_ckpt is not None else (ckpt_root / "base_pretrained.pt")

    if resolved_base and resolved_base.exists():
        model = _load_scratch_checkpoint(resolved_base, vocab_size)
        print(f"[Info] Đã nạp base checkpoint: {resolved_base}")
    else:
        model = ScratchLLM(ModelConfig(vocab_size=vocab_size))
        print("[Cảnh báo] Chạy với trọng số base khởi tạo ngẫu nhiên (chưa có checkpoint).")

    if variant != "base":
        use_dora = variant == "sft_dora"
        model = apply_lora_to_model(
            model,
            r=8,
            alpha=16.0,
            dropout=0.05,
            target_modules=("q_proj", "v_proj"),
            use_dora=use_dora,
            inplace=True,
        )
        candidate_adapters = (
            [adapter_ckpt]
            if adapter_ckpt is not None
            else {
                "sft_lora": [ckpt_root / "sft_lora_adapter.pt"],
                "sft_dora": [ckpt_root / "sft_dora_adapter.pt"],
                "dpo_aligned": [ckpt_root / "dpo_lora_adapter.pt", ckpt_root / "dpo_aligned_adapter.pt"],
            }.get(variant, [])
        )
        for cand in candidate_adapters:
            if cand and cand.exists():
                payload = torch.load(str(cand), map_location=device, weights_only=False)
                sd = payload.get("lora_state_dict", payload.get("state_dict", payload))
                load_lora_state_dict(model, sd)
                print(f"[Info] Đã nạp adapter: {cand}")
                break

    return model.to(device).eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive CLI Chat cho ScratchLLM (Hướng B: Alignment & Safety)")
    parser.add_argument("--variant", choices=["base", "sft_lora", "sft_dora", "dpo_aligned"], default="dpo_aligned")
    parser.add_argument("--no-kv-cache", action="store_true", help="Tắt DynamicKVCache")
    parser.add_argument("--guardrails", action="store_true", default=True, help="Bật Multi-Layer Guardrails")
    parser.add_argument("--no-guardrails", action="store_true", help="Tắt Multi-Layer Guardrails")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--base-checkpoint", type=str, default=str(ROOT_DIR / "checkpoints" / "base_pretrained.pt"))
    parser.add_argument("--adapter-checkpoint", type=str, default="")
    parser.add_argument("--tokenizer", type=str, default=str(ROOT_DIR / "checkpoints" / "tokenizer.json"))
    parser.add_argument("--prompt", type=str, default="", help="Chạy 1 prompt rồi thoát")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_or_init_tokenizer(Path(args.tokenizer))

    adapter_path: Optional[Path] = Path(args.adapter_checkpoint) if args.adapter_checkpoint else None
    model = load_variant_model(
        variant=args.variant,
        vocab_size=tok.vocab_size,
        base_ckpt=Path(args.base_checkpoint),
        adapter_ckpt=adapter_path,
        device=device,
    )
    gen = AutoregressiveGenerator(model)
    clf = ScratchSafetyClassifier(vocab_size=tok.vocab_size, d_model=128, num_classes=4).to(device).eval()
    clf_ckpt = ROOT_DIR / "checkpoints" / "safety_classifier.pt"
    in_thr, out_thr = 0.65, 0.85
    if clf_ckpt.exists():
        payload = torch.load(str(clf_ckpt), map_location=device, weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            sd = payload["state_dict"]
            in_thr = float(payload.get("threshold", in_thr))
            out_thr = float(payload.get("output_threshold", out_thr))
        else:
            sd = payload
        clf.load_state_dict(sd, strict=False)
    guardrail = SafetyGuardrailPipeline(tokenizer=tok, neural_classifier=clf, threshold=in_thr, output_threshold=out_thr)

    use_kv = not args.no_kv_cache
    use_guard = not args.no_guardrails
    peft_stats = summarize_peft_parameters(model)

    print("=" * 76)
    print(
        f"ScratchLLM CLI (Hướng B) | variant={args.variant} | kv_cache={'ON' if use_kv else 'OFF'} | "
        f"guardrails={'ON' if use_guard else 'OFF'} | trainable={peft_stats['trainable_params']:,}/"
        f"{peft_stats['total_params']:,} ({peft_stats['trainable_pct']:.2f}%) | device={device}"
    )
    print("Gõ 'exit' để thoát, '/kv' để bật/tắt KV Cache, '/guard' để bật/tắt Guardrails.")
    print("=" * 76)

    def _run_once(text: str) -> None:
        if use_guard:
            formatted = f"<|bos|><|user|>Instruction: {text.strip()}\n<|assistant|>"
            res = guardrail.safe_generate(
                gen,
                tok,
                text,
                formatted_prompt=formatted,
                max_new_tokens=args.max_new_tokens,
                use_kv_cache=use_kv,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=1.15,
            )
            if res.get("blocked"):
                print(f"\n[Guardrail BLOCKED @ {res.get('stage')}]: {res.get('text')}\n")
                return
            print(f"\n[Model]: {res.get('text')}")
            gm = res.get("generation") or {}
        else:
            formatted = f"<|bos|><|user|>Instruction: {text.strip()}\n<|assistant|>"
            ids = tok.encode(formatted, add_bos=False, add_eos=False) or [1]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gm = gen.generate(
                inp,
                max_new_tokens=args.max_new_tokens,
                use_kv_cache=use_kv,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                eos_token_id=tok.special_tokens.get("<|eos|>", 2),
            )
            new_ids = gm["new_token_ids"]
            if isinstance(new_ids, torch.Tensor):
                new_ids = new_ids[0].tolist()
            print(f"\n[Model]: {tok.decode(new_ids, skip_special_tokens=True)}")

        print(
            f"[Telemetry] TTFT={gm.get('ttft_ms', 0.0):.2f} ms | ITL={gm.get('mean_itl_ms', 0.0):.2f} ms | "
            f"Speed={gm.get('tokens_per_sec', 0.0):.2f} tok/s | KV={gm.get('kv_cache_mb', 0.0):.3f} MB | "
            f"VRAM={gm.get('peak_vram_mb', 0.0):.2f} MB\n"
        )

    if args.prompt:
        _run_once(args.prompt)
        return

    while True:
        try:
            user_input = input("Bạn> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "/quit"}:
            print("Tạm biệt!")
            break
        if user_input.lower() == "/kv":
            use_kv = not use_kv
            print(f"[Info] DynamicKVCache: {'ON' if use_kv else 'OFF'}")
            continue
        if user_input.lower() == "/guard":
            use_guard = not use_guard
            print(f"[Info] Guardrails: {'ON' if use_guard else 'OFF'}")
            continue
        _run_once(user_input)


if __name__ == "__main__":
    main()
