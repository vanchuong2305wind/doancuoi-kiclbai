"""KV Cache inference profiling and Full-FT vs LoRA/DoRA training memory/throughput profiling."""

from __future__ import annotations

import copy
import time
from typing import Any, Sequence

import torch

from src.alignment.lora import apply_lora_to_model, summarize_peft_parameters
from src.core.kv_cache import DynamicKVCache
from src.core.primitives import ScratchAdamW
from src.inference.generator import AutoregressiveGenerator


def verify_kv_cache_equivalence(
    model: torch.nn.Module,
    prompt_len: int = 64,
    gen_tokens: int = 32,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify numerical logit equivalence (FP32) and 100% greedy token match between KV Cache ON vs OFF."""
    dev = torch.device(device)
    model_f32 = copy.deepcopy(model).float().to(dev).eval()
    cfg = model_f32.config
    vocab_size = int(getattr(cfg, "vocab_size", 4096))
    prompt_ids = _make_prompt_ids(int(prompt_len), vocab_size, dev)

    gen = AutoregressiveGenerator(model_f32)
    with torch.no_grad():
        res_on = gen.generate(prompt_ids, max_new_tokens=int(gen_tokens), use_kv_cache=True, temperature=0.0)
        res_off = gen.generate(prompt_ids, max_new_tokens=int(gen_tokens), use_kv_cache=False, temperature=0.0)

    on_ids = list(res_on["new_token_ids"])
    off_ids = list(res_off["new_token_ids"])
    n_tok = min(len(on_ids), len(off_ids))
    matched = sum(1 for a, b in zip(on_ids[:n_tok], off_ids[:n_tok]) if a == b)
    exact_match_pct = 100.0 * matched / max(1, n_tok)

    # Step-by-step FP32 logit difference check
    full_seq = torch.tensor([res_off["output_ids"]], dtype=torch.long, device=dev)
    cache = DynamicKVCache(
        n_layers=int(cfg.n_layers),
        max_batch_size=1,
        n_kv_heads=int(cfg.n_kv_heads),
        head_dim=int(cfg.head_dim),
        init_capacity=max(128, int(full_seq.shape[1]) + 16),
        dtype=torch.float32,
        device=dev,
    )
    max_diff = 0.0
    with torch.no_grad():
        full_logits = model_f32(full_seq)["logits"]
        prefill_logits = model_f32(full_seq[:, :prompt_len], kv_cache=cache, start_pos=0)["logits"]
        max_diff = max(max_diff, float((prefill_logits - full_logits[:, :prompt_len, :]).abs().max().item()))
        for pos in range(prompt_len, int(full_seq.shape[1])):
            step_logits = model_f32(full_seq[:, pos : pos + 1], kv_cache=cache, start_pos=pos)["logits"]
            step_diff = float((step_logits[:, 0, :] - full_logits[:, pos, :]).abs().max().item())
            if step_diff > max_diff:
                max_diff = step_diff

    del model_f32
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "prompt_len": int(prompt_len),
        "gen_tokens": int(n_tok),
        "max_abs_logit_diff": float(max_diff),
        "greedy_exact_match_pct": float(exact_match_pct),
        "greedy_tokens_matched": int(matched),
    }


def _make_prompt_ids(seq_len: int, vocab_size: int, device: str | torch.device) -> torch.Tensor:
    low = 6 if vocab_size > 20 else 1
    g = torch.Generator(device="cpu")
    g.manual_seed(1337 + seq_len)
    ids = torch.randint(low=low, high=vocab_size, size=(1, seq_len), generator=g, dtype=torch.long)
    return ids.to(device)


def profile_kv_cache(
    model: torch.nn.Module,
    prompt_lengths: Sequence[int] = (128, 512, 1024, 2048),
    gen_tokens: int = 32,
    device: str | torch.device = "cpu",
    warmup_runs: int = 1,
) -> list[dict[str, Any]]:
    """Benchmark KV Cache ON vs OFF across prompt lengths L in [128, 512, 1024, 2048]."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    vocab_size = int(getattr(model.config, "vocab_size", 4096))
    generator = AutoregressiveGenerator(model)

    if warmup_runs > 0:
        warm_ids = _make_prompt_ids(min(32, min(prompt_lengths)), vocab_size, dev)
        for _ in range(warmup_runs):
            with torch.no_grad():
                generator.generate(warm_ids, max_new_tokens=4, use_kv_cache=True, temperature=0.0)

    records: list[dict[str, Any]] = []
    for seq_len in prompt_lengths:
        prompt_ids = _make_prompt_ids(int(seq_len), vocab_size, dev)
        for use_cache in (True, False):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)

            with torch.no_grad():
                stats = generator.generate(
                    prompt_ids,
                    max_new_tokens=int(gen_tokens),
                    use_kv_cache=use_cache,
                    temperature=0.0,
                )

            records.append(
                {
                    "seq_len": int(seq_len),
                    "use_kv_cache": bool(use_cache),
                    "gen_tokens": int(len(stats.get("new_token_ids", []))),
                    "tokens_per_sec": float(stats["tokens_per_sec"]),
                    "ttft_ms": float(stats["ttft_ms"]),
                    "mean_itl_ms": float(stats["mean_itl_ms"]),
                    "total_time_s": float(stats["total_time_s"]),
                    "peak_vram_mb": float(stats["peak_vram_mb"]),
                    "kv_cache_mb": float(stats["kv_cache_mb"]),
                }
            )
    return records


def profile_peft_training(
    base_model: torch.nn.Module,
    batch_size: int = 8,
    seq_len: int = 256,
    num_steps: int = 5,
    ranks: Sequence[int] = (4, 8, 16),
    device: str | torch.device = "cpu",
) -> list[dict[str, Any]]:
    """Profile Full-FT vs LoRA (r=4,8,16) vs DoRA (r=8) training speed, trainable params, and VRAM."""
    dev = torch.device(device)
    vocab_size = int(getattr(base_model.config, "vocab_size", 4096))

    g = torch.Generator(device="cpu").manual_seed(2025)
    x = torch.randint(6, vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long).to(dev)
    y = torch.randint(6, vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long).to(dev)

    variants: list[tuple[str, bool, int, bool]] = [("Full-FT", False, 0, False)]
    for r in ranks:
        variants.append((f"LoRA-r{r}", True, int(r), False))
    variants.append(("DoRA-r8", True, 8, True))

    rows: list[dict[str, Any]] = []
    for label, is_peft, r, use_dora in variants:
        if not is_peft:
            m = copy.deepcopy(base_model).to(dev)
            for p in m.parameters():
                p.requires_grad_(True)
        else:
            m = apply_lora_to_model(
                base_model,
                r=r,
                alpha=float(r * 2),
                dropout=0.05,
                target_modules=("q_proj", "v_proj"),
                use_dora=use_dora,
                inplace=False,
            ).to(dev)

        peft_summary = summarize_peft_parameters(m)
        trainable_params_list = [p for p in m.parameters() if p.requires_grad]
        opt = ScratchAdamW(trainable_params_list, lr=3e-4, weight_decay=0.01)
        m.train()

        # Warmup step
        opt.zero_grad()
        out = m(x, targets=y)
        out["loss"].backward()
        opt.step()

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for _ in range(num_steps):
            opt.zero_grad()
            out = m(x, targets=y)
            out["loss"].backward()
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = max(1e-9, time.perf_counter() - t0)

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
            if dev.type == "cuda"
            else 0.0
        )

        rows.append(
            {
                "method": label,
                "total_params": int(peft_summary["total_params"]),
                "trainable_params": int(peft_summary["trainable_params"]),
                "trainable_pct": float(peft_summary["trainable_pct"]),
                "trainable_mb": float(peft_summary["trainable_mb"]),
                "total_mb": float(peft_summary["total_mb"]),
                "step_time_ms": float((elapsed / num_steps) * 1000.0),
                "train_tokens_per_sec": float((batch_size * seq_len * num_steps) / elapsed),
                "peak_vram_mb": peak_vram_mb,
            }
        )
        del opt, m
    return rows
