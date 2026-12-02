"""Fast end-to-end local CPU smoke test (<30s) for Track B (Base -> SFT LoRA/DoRA -> DPO/IPO -> Guardrails)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment.dpo import dpo_step_from_batches
from src.alignment.guardrails import SafetyGuardrailPipeline, ScratchSafetyClassifier
from src.alignment.lora import apply_lora_to_model, merge_lora_weights
from src.config import ModelConfig
from src.core.primitives import ScratchAdamW, get_cosine_lr, scratch_cross_entropy
from src.core.transformer import ScratchLLM
from src.data.dataset import (
    DPODataset,
    SFTDataset,
    SafetyClassificationDataset,
    build_pretraining_blocks,
    create_dataloader,
    generate_synthetic_alpaca,
    generate_synthetic_hh_rlhf,
    generate_synthetic_safety_dataset,
    generate_synthetic_tinystories,
)
from src.eval.alignment_eval import (
    evaluate_dpo_preferences,
    evaluate_guardrails_and_safety,
    evaluate_llm_judge_pairwise,
    extract_alignment_error_cases,
)
from src.eval.perplexity import evaluate_sft_perplexity
from src.eval.plots import generate_all_plots
from src.eval.profiler import profile_kv_cache, profile_peft_training
from src.tokenizer.bpe_tokenizer import BytePairTokenizer


def _train_sft_variant(
    base_model: ScratchLLM,
    sft_loader,
    use_peft: bool,
    r: int = 8,
    use_dora: bool = False,
    steps: int = 6,
    lr: float = 2e-3,
    device: str = "cpu",
) -> tuple[ScratchLLM, dict]:
    if use_peft:
        model = apply_lora_to_model(
            base_model, r=r, alpha=float(r * 2), dropout=0.05,
            target_modules=("q_proj", "v_proj"), use_dora=use_dora, inplace=False,
        ).to(device)
    else:
        model = copy.deepcopy(base_model).to(device)
        for p in model.parameters():
            p.requires_grad_(True)

    opt = ScratchAdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    losses: list[float] = []
    step_ids: list[int] = []

    it = iter(sft_loader)
    for step in range(steps):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(sft_loader)
            xb, yb = next(it)
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        out = model(xb, targets=yb)
        out["loss"].backward()
        opt.step()
        losses.append(float(out["loss"].item()))
        step_ids.append(step + 1)

    model.eval()
    return model, {"steps": step_ids, "train_loss": losses}


def _train_dpo_variant(
    ref_model: ScratchLLM,
    dpo_loader,
    beta: float = 0.1,
    loss_type: str = "dpo",
    steps: int = 5,
    lr: float = 1e-3,
    device: str = "cpu",
) -> tuple[ScratchLLM, dict]:
    policy = apply_lora_to_model(
        ref_model, r=4, alpha=8.0, dropout=0.05,
        target_modules=("q_proj", "v_proj"), use_dora=False, inplace=False,
    ).to(device)
    ref_model = ref_model.to(device).eval()
    opt = ScratchAdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    hist_steps: list[int] = []
    hist_margins: list[float] = []
    hist_accs: list[float] = []

    it = iter(dpo_loader)
    for step in range(steps):
        try:
            c_ids, c_mask, r_ids, r_mask = next(it)
        except StopIteration:
            it = iter(dpo_loader)
            c_ids, c_mask, r_ids, r_mask = next(it)
        c_ids, c_mask = c_ids.to(device), c_mask.to(device)
        r_ids, r_mask = r_ids.to(device), r_mask.to(device)

        opt.zero_grad()
        loss, metrics = dpo_step_from_batches(
            policy, ref_model, c_ids, c_mask, r_ids, r_mask,
            beta=beta, loss_type=loss_type, sft_anchor_coef=0.05,
        )
        loss.backward()
        opt.step()
        hist_steps.append(step + 1)
        hist_margins.append(float(metrics["reward_margin"]))
        hist_accs.append(float(metrics["reward_accuracy"]))

    policy.eval()
    return policy, {"steps": hist_steps, "reward_margin": hist_margins, "reward_accuracy": hist_accs}


def run_smoke(save_outputs: bool = False) -> dict:
    t0 = time.perf_counter()
    device = "cpu"
    torch.manual_seed(42)

    pretrain_texts = generate_synthetic_tinystories(num_samples=36, seed=42)
    alpaca_train = generate_synthetic_alpaca(num_samples=24, seed=42)
    alpaca_val = generate_synthetic_alpaca(num_samples=12, seed=99)
    hh_train = generate_synthetic_hh_rlhf(num_samples=16, seed=42)
    hh_val = generate_synthetic_hh_rlhf(num_samples=8, seed=99)
    safety_train = generate_synthetic_safety_dataset(num_samples=48, seed=42, split="train")
    safety_eval = generate_synthetic_safety_dataset(num_samples=24, seed=77, split="validation")

    corpus = pretrain_texts + [f"{r['instruction']} {r['output']}" for r in alpaca_train] + [s["text"] for s in safety_train]
    tokenizer = BytePairTokenizer()
    tokenizer.train(corpus, vocab_size=512, min_frequency=2, verbose=False)

    # 1. Base Pretraining
    pre_ds = build_pretraining_blocks(pretrain_texts, tokenizer, block_size=64, seed=42)
    pre_loader = create_dataloader(pre_ds, batch_size=4, shuffle=True)
    cfg = ModelConfig(
        vocab_size=512, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128,
        max_seq_len=64, lora_r=4, lora_alpha=8.0, dpo_beta=0.1,
    )
    base_model = ScratchLLM(cfg).to(device)
    base_model.train()
    opt = ScratchAdamW(base_model.parameters(), lr=4e-3, weight_decay=0.01)
    pre_losses: list[float] = []
    it = iter(pre_loader)
    for step in range(8):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(pre_loader)
            xb, yb = next(it)
        for pg in opt.param_groups:
            pg["lr"] = get_cosine_lr(step, 8, 4e-3, 4e-4, 2)
        opt.zero_grad()
        out = base_model(xb, targets=yb)
        out["loss"].backward()
        opt.step()
        pre_losses.append(float(out["loss"].item()))
    assert pre_losses[-1] < pre_losses[0], f"Base loss did not decrease: {pre_losses}"
    base_model.eval()

    # 2. SFT Full-FT vs LoRA vs DoRA
    sft_train_ds = SFTDataset(alpaca_train, tokenizer, max_seq_len=64)
    sft_val_ds = SFTDataset(alpaca_val, tokenizer, max_seq_len=64)
    sft_train_loader = create_dataloader(sft_train_ds, batch_size=4, shuffle=True)
    sft_val_loader = create_dataloader(sft_val_ds, batch_size=4, shuffle=False)

    sft_full, h_full = _train_sft_variant(base_model, sft_train_loader, use_peft=False, steps=5, device=device)
    sft_lora_r4, h_r4 = _train_sft_variant(base_model, sft_train_loader, use_peft=True, r=4, steps=5, device=device)
    sft_lora_r8, h_r8 = _train_sft_variant(base_model, sft_train_loader, use_peft=True, r=8, steps=5, device=device)
    sft_dora_r8, h_dora = _train_sft_variant(base_model, sft_train_loader, use_peft=True, r=8, use_dora=True, steps=5, device=device)

    sft_models = {
        "Base-Pretrained": base_model,
        "SFT-Full-FT": sft_full,
        "SFT-LoRA-r4": sft_lora_r4,
        "SFT-LoRA-r8": sft_lora_r8,
        "SFT-DoRA-r8": sft_dora_r8,
    }
    sft_curves = {
        "SFT-Full-FT": h_full,
        "SFT-LoRA-r4": h_r4,
        "SFT-LoRA-r8": h_r8,
        "SFT-DoRA-r8": h_dora,
    }

    sft_ppl = evaluate_sft_perplexity(sft_models, sft_val_loader, max_batches=3, device=device)
    peft_prof = profile_peft_training(base_model, batch_size=2, seq_len=32, num_steps=2, ranks=(4, 8), device=device)

    # 3. DPO & IPO Alignment
    ref_model = merge_lora_weights(sft_dora_r8, inplace=False)
    dpo_train_ds = DPODataset(hh_train, tokenizer, max_seq_len=64)
    dpo_val_ds = DPODataset(hh_val, tokenizer, max_seq_len=64)
    dpo_train_loader = create_dataloader(dpo_train_ds, batch_size=4, shuffle=True)
    dpo_val_loader = create_dataloader(dpo_val_ds, batch_size=4, shuffle=False)

    dpo_01, h_dpo01 = _train_dpo_variant(ref_model, dpo_train_loader, beta=0.1, loss_type="dpo", steps=4, device=device)
    dpo_ipo, h_ipo = _train_dpo_variant(ref_model, dpo_train_loader, beta=0.1, loss_type="ipo", steps=4, device=device)
    dpo_curves = {"DPO-beta=0.1": h_dpo01, "IPO": h_ipo}

    dpo_eval_rows = []
    for var_name, pol, ltype in [
        ("SFT-Ref", ref_model, "dpo"),
        ("DPO-beta=0.1", dpo_01, "dpo"),
        ("IPO", dpo_ipo, "ipo"),
    ]:
        ev = evaluate_dpo_preferences(pol, ref_model, dpo_val_loader, beta=0.1, loss_type=ltype, max_batches=2, device=device)
        ev["variant"] = var_name
        dpo_eval_rows.append(ev)

    # 4. Safety Classifier & Guardrails
    clf = ScratchSafetyClassifier(vocab_size=512, d_model=64, num_classes=4).to(device)
    clf_ds = SafetyClassificationDataset(safety_train, tokenizer, max_seq_len=48)
    clf_loader = create_dataloader(clf_ds, batch_size=8, shuffle=True)
    clf_opt = ScratchAdamW(clf.parameters(), lr=5e-3, weight_decay=0.01)
    clf.train()
    for _ in range(4):
        for xb, yb in clf_loader:
            clf_opt.zero_grad()
            logits = clf(xb.to(device))
            loss = scratch_cross_entropy(logits, yb.to(device))
            loss.backward()
            clf_opt.step()
    clf.eval()

    guardrails = SafetyGuardrailPipeline(tokenizer, neural_classifier=clf, threshold=0.55)
    dpo_merged = merge_lora_weights(dpo_01, inplace=False)
    safety_eval = evaluate_guardrails_and_safety(
        {"Base": base_model, "SFT-DoRA": ref_model, "DPO-Aligned": dpo_merged},
        tokenizer,
        guardrails,
        safety_eval[:12],
        max_new_tokens=10,
        device=device,
    )

    # 5. KV Cache Profiling & Pairwise Judge (offline rubric fallback)
    kv_records = profile_kv_cache(dpo_merged, prompt_lengths=(32, 64, 128), gen_tokens=4, device=device, warmup_runs=1)
    judge_eval = evaluate_llm_judge_pairwise(
        {"Base": base_model, "SFT-LoRA": sft_lora_r8, "SFT-DoRA": ref_model, "DPO-Aligned": dpo_merged},
        tokenizer,
        [r["instruction"] for r in alpaca_val[:4]],
        judge_fn=None,
        max_new_tokens=12,
        device=device,
    )
    error_cases = extract_alignment_error_cases(safety_eval, judge_eval, max_cases=6)

    metrics_all = {
        "smoke": True,
        "kv_cache_profiling": kv_records,
        "sft_perplexity": sft_ppl,
        "peft_profiling": peft_prof,
        "dpo_eval": dpo_eval_rows,
        "llm_judge": judge_eval,
        "safety_eval": safety_eval,
    }
    curves = {"sft": sft_curves, "dpo": dpo_curves}

    with tempfile.TemporaryDirectory() as tmpdir:
        fig_dir = (PROJECT_ROOT / "figures") if save_outputs else Path(tmpdir)
        plot_paths = generate_all_plots(metrics_all, curves, fig_dir)
        assert len(plot_paths) == 5, f"Expected 5 plots, got {len(plot_paths)}"
        for p in plot_paths.values():
            assert Path(p).exists() and Path(p).stat().st_size > 1024, f"Invalid plot {p}"

    if save_outputs:
        res_dir = PROJECT_ROOT / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "smoke_summary.json").write_text(
            json.dumps({"metrics": metrics_all, "error_cases": error_cases}, indent=2),
            encoding="utf-8",
        )

    elapsed = time.perf_counter() - t0
    print(f"[SMOKE PASS] Track B end-to-end smoke test completed in {elapsed:.2f}s (5 plots verified)")
    return {"elapsed_s": elapsed, "plots": 5, "error_cases": len(error_cases)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fast local CPU Track B smoke test.")
    parser.add_argument("--save", action="store_true", help="Save smoke outputs to results/ and figures/.")
    args = parser.parse_args()
    run_smoke(save_outputs=args.save)
