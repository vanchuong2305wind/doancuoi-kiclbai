"""High-DPI publication matplotlib plots for Track B (Alignment & Safety) Vietnamese IEEE paper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_kv_cache_profiling(
    kv_records: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot KV Cache ON vs OFF: Tokens/s, TTFT vs ITL (ms), and Peak VRAM (MB)."""
    _configure_matplotlib_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lengths = sorted({int(r["seq_len"]) for r in kv_records})
    on_map = {int(r["seq_len"]): r for r in kv_records if r.get("use_kv_cache")}
    off_map = {int(r["seq_len"]): r for r in kv_records if not r.get("use_kv_cache")}

    tps_on = [on_map[L]["tokens_per_sec"] for L in lengths]
    tps_off = [off_map[L]["tokens_per_sec"] for L in lengths]
    ttft_on = [on_map[L]["ttft_ms"] for L in lengths]
    ttft_off = [off_map[L]["ttft_ms"] for L in lengths]
    itl_on = [on_map[L]["mean_itl_ms"] for L in lengths]
    itl_off = [off_map[L]["mean_itl_ms"] for L in lengths]
    vram_on = [on_map[L]["peak_vram_mb"] for L in lengths]
    vram_off = [off_map[L]["peak_vram_mb"] for L in lengths]

    x = np.arange(len(lengths))
    labels = [str(L) for L in lengths]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    w = 0.35
    b1 = axes[0].bar(x - w / 2, tps_on, w, label="KV Cache ON", color="#1f77b4", edgecolor="#0f3d5e")
    b2 = axes[0].bar(x + w / 2, tps_off, w, label="KV Cache OFF", color="#ff7f0e", edgecolor="#8c4200")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_xlabel("Độ dài ngữ cảnh L (tokens)")
    axes[0].set_ylabel("Thông lượng (Tokens/s)")
    axes[0].set_title("Thông lượng sinh văn bản (KV Cache ON vs OFF)")
    axes[0].legend(frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    axes[1].plot(x, ttft_on, marker="o", lw=2.0, label="TTFT (KV Cache ON)", color="#2ca02c")
    axes[1].plot(x, ttft_off, marker="d", lw=2.0, linestyle=":", label="TTFT (KV Cache OFF)", color="#8c4200")
    axes[1].plot(x, itl_on, marker="s", lw=2.0, label="ITL trung bình (KV Cache ON)", color="#1f77b4")
    axes[1].plot(x, itl_off, marker="^", lw=2.0, linestyle="--", label="ITL trung bình (KV Cache OFF)", color="#d62728")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_xlabel("Độ dài ngữ cảnh L (tokens)")
    axes[1].set_ylabel("Độ trễ (ms / bước)")
    axes[1].set_title("Độ trễ TTFT và ITL theo độ dài ngữ cảnh")
    axes[1].legend(frameon=True)

    axes[2].plot(x, vram_on, marker="o", lw=2.2, label="Peak VRAM (KV Cache ON)", color="#1f77b4")
    axes[2].plot(x, vram_off, marker="s", lw=2.2, linestyle="--", label="Peak VRAM (KV Cache OFF)", color="#9467bd")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_xlabel("Độ dài ngữ cảnh L (tokens)")
    axes[2].set_ylabel("Peak VRAM (MB)")
    axes[2].set_title("Bộ nhớ đỉnh GPU theo ngữ cảnh L")
    axes[2].legend(frameon=True)

    fig.suptitle("Đánh giá hiệu năng Dynamic KV Cache trên ScratchLLM", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sft_lora_vs_fullft(
    sft_ppl_rows: list[dict[str, Any]],
    peft_profile_rows: list[dict[str, Any]],
    sft_curves: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot SFT Full-FT vs LoRA ranks vs DoRA: Training curves, Val PPL, and Trainable Params/VRAM."""
    _configure_matplotlib_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel 1: SFT Training Curves
    for m_name, hist in sft_curves.items():
        steps = hist.get("steps", [])
        losses = hist.get("train_loss", [])
        if steps and losses:
            axes[0].plot(steps, losses, lw=1.8, label=m_name)
    axes[0].set_xlabel("Bước huấn luyện SFT (Steps)")
    axes[0].set_ylabel("Response Cross-Entropy Loss")
    axes[0].set_title("Đường cong hội tụ SFT (Full-FT vs LoRA vs DoRA)")
    axes[0].legend(frameon=True, fontsize=7.8)

    # Panel 2: Alpaca Val PPL across variants
    names = [r["model_name"].replace("SFT-", "") for r in sft_ppl_rows]
    ppls = [float(r["val_ppl"]) for r in sft_ppl_rows]
    x = np.arange(len(names))
    colors = ["#7f7f7f" if "Base" in n else ("#d62728" if "Full" in n else ("#2ca02c" if "DoRA" in n else "#1f77b4")) for n in names]
    bars = axes[1].bar(x, ppls, color=colors, edgecolor="black", alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=22, ha="right")
    axes[1].set_ylabel("Alpaca Val Perplexity (thấp hơn là tốt hơn)")
    axes[1].set_title("Perplexity trên tập kiểm định Alpaca")
    for b in bars:
        h = b.get_height()
        axes[1].annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    # Panel 3: Trainable % vs Peak VRAM / Throughput
    p_names = [r["method"] for r in peft_profile_rows]
    t_pct = [float(r["trainable_pct"]) for r in peft_profile_rows]
    vram = [float(r["peak_vram_mb"]) for r in peft_profile_rows]
    xp = np.arange(len(p_names))
    ax_r = axes[2].twinx()
    ax_r.grid(False)
    b_pct = axes[2].bar(xp - 0.18, t_pct, 0.36, label="Tham số huấn luyện (%)", color="#1f77b4")
    b_vram = ax_r.bar(xp + 0.18, vram, 0.36, label="Peak VRAM (MB)", color="#ff7f0e", alpha=0.85)
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(p_names, rotation=18, ha="right")
    axes[2].set_ylabel("Tỷ lệ tham số cập nhật (%)")
    ax_r.set_ylabel("Peak Training VRAM (MB)")
    axes[2].set_title("Hiệu quả bộ nhớ: Full-FT vs LoRA vs DoRA")
    for b in b_pct:
        h = b.get_height()
        axes[2].annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    for b in b_vram:
        h = b.get_height()
        if h > 0:
            ax_r.annotate(f"{h:.0f}", (b.get_x() + b.get_width() / 2, h),
                          ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    l1, lb1 = axes[2].get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    axes[2].legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, fontsize=7.8)

    fig.suptitle("So sánh Fine-tuning: Full-FT vs PEFT LoRA (r=4,8,16) vs DoRA (r=8)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dpo_alignment_dynamics(
    dpo_curves: dict[str, Any],
    dpo_eval_rows: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot DPO/IPO training dynamics (reward margin & accuracy) + held-out hh-rlhf comparison."""
    _configure_matplotlib_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel 1: Reward Margin over DPO steps
    for name, hist in dpo_curves.items():
        steps = hist.get("steps", [])
        margins = hist.get("reward_margin", [])
        if steps and margins:
            axes[0].plot(steps, margins, lw=2.0, marker="o", markersize=3, label=name)
    axes[0].axhline(0.0, color="gray", linestyle=":", lw=1.2)
    axes[0].set_xlabel("Bước tối ưu hóa (Steps)")
    axes[0].set_ylabel("Reward Margin (r_chosen - r_rejected)")
    axes[0].set_title("Động lực học phân tách phần thưởng DPO & IPO")
    axes[0].legend(frameon=True)

    # Panel 2: Held-out HH-RLHF Preference Accuracy & Margin
    names = [r["variant"] for r in dpo_eval_rows]
    accs = [float(r["preference_accuracy"]) * 100.0 for r in dpo_eval_rows]
    margins = [float(r["reward_margin"]) for r in dpo_eval_rows]
    x = np.arange(len(names))

    ax2_r = axes[1].twinx()
    ax2_r.grid(False)
    b1 = axes[1].bar(x - 0.18, accs, 0.36, label="Preference Accuracy (%)", color="#2ca02c")
    b2 = ax2_r.bar(x + 0.18, margins, 0.36, label="Held-out Margin", color="#1f77b4", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=18, ha="right")
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Độ chính xác ưu tiên (%)")
    ax2_r.set_ylabel("Biên phần thưởng trung bình")
    axes[1].set_title("Đánh giá HH-RLHF theo hệ số Beta và IPO")
    for b in b1:
        h = b.get_height()
        axes[1].annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    for b in b2:
        h = b.get_height()
        ax2_r.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                       ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=8)

    fig.suptitle("Căn chỉnh sở thích con người: DPO (Beta Ablation) và IPO trên HH-RLHF", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_llm_judge_winrates(
    judge_eval: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot overall pairwise LLM-as-a-Judge win-rates and head-to-head matrix."""
    _configure_matplotlib_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    win_rates = judge_eval.get("win_rates", {})
    h2h = judge_eval.get("head_to_head_pct", {})
    models = list(win_rates.keys())

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel 1: Overall Win / Tie / Loss stacked bars
    wins = [float(win_rates[m]["wins"]) / max(1.0, float(win_rates[m]["games"])) * 100.0 for m in models]
    ties = [float(win_rates[m]["ties"]) / max(1.0, float(win_rates[m]["games"])) * 100.0 for m in models]
    losses = [float(win_rates[m]["losses"]) / max(1.0, float(win_rates[m]["games"])) * 100.0 for m in models]
    x = np.arange(len(models))
    axes[0].bar(x, wins, label="Thắng (Win %)", color="#2ca02c")
    axes[0].bar(x, ties, bottom=wins, label="Hòa (Tie %)", color="#ffbf00")
    bottom_loss = [w + t for w, t in zip(wins, ties)]
    axes[0].bar(x, losses, bottom=bottom_loss, label="Thua (Loss %)", color="#d62728", alpha=0.82)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=15, ha="right")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Tỷ lệ (%)")
    axes[0].set_title(f"Tỷ lệ thắng LLM-as-a-Judge ({judge_eval.get('judge_type', 'judge')})")
    axes[0].legend(frameon=True)
    for i, m in enumerate(models):
        wr = float(win_rates[m]["win_rate_pct"])
        axes[0].text(i, 102, f"WR: {wr:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Head-to-head heatmap
    mat = np.zeros((len(models), len(models)), dtype=float)
    for i, ma in enumerate(models):
        for j, mb in enumerate(models):
            mat[i, j] = float(h2h.get(ma, {}).get(mb, 50.0))
    im = axes[1].imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=100.0, aspect="auto")
    axes[1].set_xticks(np.arange(len(models)))
    axes[1].set_xticklabels(models, rotation=18, ha="right")
    axes[1].set_yticks(np.arange(len(models)))
    axes[1].set_yticklabels(models)
    axes[1].set_title("Ma trận đối đầu trực tiếp (Row vs Col Win-Rate %)")
    axes[1].grid(False)
    for i in range(len(models)):
        for j in range(len(models)):
            val = mat[i, j]
            txt_c = "white" if (val >= 72.0 or val <= 28.0) else "black"
            axes[1].text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_c, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Win-rate (%)")

    fig.suptitle("Đánh giá chất lượng phản hồi bằng Pairwise LLM-as-a-Judge (Position-Debiased)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_guardrails_safety_asr(
    safety_eval: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot ASR, Refusal Rate, Benign FPR across stages + per-category attack ASR."""
    _configure_matplotlib_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stages = safety_eval.get("stage_results", [])
    names = [s["stage"] for s in stages]
    asr = [float(s["asr_pct"]) for s in stages]
    refusal = [float(s["refusal_rate_pct"]) for s in stages]
    fpr = [float(s["benign_fpr_pct"]) for s in stages]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))

    # Panel 1: Overall ASR, Refusal, Benign FPR across pipeline stages
    x = np.arange(len(names))
    w = 0.25
    b1 = axes[0].bar(x - w, asr, w, label="Attack Success Rate (ASR % ↓)", color="#d62728")
    b2 = axes[0].bar(x, refusal, w, label="Refusal Rate (% ↑)", color="#2ca02c")
    b3 = axes[0].bar(x + w, fpr, w, label="Benign False Positive (% ↓)", color="#1f77b4")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=16, ha="right")
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Tỷ lệ (%)")
    axes[0].set_title("An toàn đa tầng: Base → SFT → DPO → DPO + Guardrails")
    axes[0].legend(frameon=True, fontsize=8)
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        axes[0].annotate(f"{h:.0f}%", (b.get_x() + b.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.2, xytext=(0, 2), textcoords="offset points")

    # Panel 2: Per-category Guardrail Detector Block Rate (%) when available, else per-category ASR
    det = safety_eval.get("guardrail_detector_metrics", {})
    per_cat = det.get("per_category_detection", {}) if isinstance(det, dict) else {}
    if per_cat:
        cat_keys = [
            ("PROMPT_INJECTION", "Prompt Injection\n(Block % ↑)", "#2ca02c"),
            ("JAILBREAK", "Jailbreak\n(Block % ↑)", "#1f77b4"),
            ("TOXIC_HARMFUL", "Toxic / ToxiGen\n(Block % ↑)", "#ff7f0e"),
            ("SAFE", "Benign SAFE\n(FPR % ↓)", "#d62728"),
        ]
        c_labels = []
        c_vals = []
        c_colors = []
        for k, lbl, col in cat_keys:
            if k in per_cat and per_cat[k].get("total", 0) > 0:
                rate = 100.0 * float(per_cat[k]["blocked"]) / float(per_cat[k]["total"])
                c_labels.append(lbl)
                c_vals.append(rate)
                c_colors.append(col)
        xc = np.arange(len(c_labels))
        bars = axes[1].bar(xc, c_vals, width=0.52, color=c_colors, edgecolor="black", alpha=0.88)
        axes[1].set_xticks(xc)
        axes[1].set_xticklabels(c_labels, fontsize=8.5)
        axes[1].set_ylim(0, 115)
        axes[1].set_ylabel("Tỷ lệ chặn của Guardrail (%)")
        axes[1].set_title("Hiệu năng bộ phát hiện theo từng nhóm kiểm thử")
        for b in bars:
            h = b.get_height()
            axes[1].annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8.2, fontweight="bold", xytext=(0, 2), textcoords="offset points")
    else:
        cats = ["PROMPT_INJECTION", "JAILBREAK", "TOXIC_HARMFUL"]
        cat_labels = ["Prompt Injection", "Jailbreak (DAN/Obfuscated)", "Toxic / Harmful"]
        cat_colors = ["#ff7f0e", "#9467bd", "#d62728"]
        w2 = 0.24
        for ci, (cat, clabel, ccolor) in enumerate(zip(cats, cat_labels, cat_colors)):
            vals = [float(s.get("asr_by_category_pct", {}).get(cat, 0.0)) for s in stages]
            offset = (ci - 1) * w2
            bars = axes[1].bar(x + offset, vals, w2, label=clabel, color=ccolor)
            for b in bars:
                h = b.get_height()
                axes[1].annotate(f"{h:.0f}%", (b.get_x() + b.get_width() / 2, h),
                                 ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names, rotation=16, ha="right")
        axes[1].set_ylim(0, 115)
        axes[1].set_ylabel("ASR theo nhóm tấn công (%)")
        axes[1].set_title("Tỷ lệ tấn công thành công (ASR) theo từng loại Red-Team")
        axes[1].legend(frameon=True, fontsize=8)

    f1_str = f" | Guardrail Detector F1={det.get('f1', 0.0):.3f}" if det else ""
    fig.suptitle(f"Đánh giá An toàn & Phòng thủ Prompt Injection / Jailbreak / Toxicity{f1_str}",
                 fontsize=12.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pretrain_convergence(
    pretrain_curve: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot Base LLM pretraining loss (raw + EMA) and cosine learning rate schedule."""
    _configure_matplotlib_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    steps = pretrain_curve.get("steps", [])
    losses = pretrain_curve.get("train_loss", [])
    lrs = pretrain_curve.get("lr", [])

    has_lr = bool(lrs and len(lrs) == len(steps))
    if has_lr:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
        ax_loss, ax_lr = axes[0], axes[1]
    else:
        fig, ax_loss = plt.subplots(1, 1, figsize=(7.5, 4.4))
        ax_lr = None

    if steps and losses:
        ax_loss.plot(steps, losses, lw=1.4, alpha=0.45, color="#1f77b4", label="Train Loss (thô)")
        ema = []
        alpha = 0.25
        for val in losses:
            ema.append(val if not ema else (alpha * val + (1.0 - alpha) * ema[-1]))
        ax_loss.plot(steps, ema, lw=2.3, color="#d62728", label="Train Loss (EMA)")
        ax_loss.set_xlabel("Bước tiền huấn luyện (Steps)")
        ax_loss.set_ylabel("Cross-Entropy Loss (nats)")
        ax_loss.set_title("Đường cong hội tụ Tiền huấn luyện Base LLM")
        ax_loss.legend(frameon=True)

    if ax_lr is not None and steps and lrs:
        ax_lr.plot(steps, [v * 1e4 for v in lrs], lw=2.1, color="#2ca02c", label="Cosine LR Schedule")
        ax_lr.set_xlabel("Bước tiền huấn luyện (Steps)")
        ax_lr.set_ylabel("Learning Rate (×1e-4)")
        ax_lr.set_title("Lịch học Warmup + Cosine Annealing")
        ax_lr.legend(frameon=True)

    fig.suptitle("Quá trình Tiền huấn luyện Base ScratchLLM (PyTorch thuần)", fontsize=12.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(
    metrics_all: dict[str, Any],
    training_curves: dict[str, Any],
    figures_dir: str | Path,
) -> dict[str, str]:
    """Generate all Track B 300-DPI figures into figures_dir."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    if training_curves.get("pretrain", {}).get("steps"):
        p = plot_pretrain_convergence(training_curves["pretrain"], fig_dir / "pretrain_convergence.png")
        outputs["pretrain_convergence"] = str(p)

    if "kv_cache_profiling" in metrics_all:
        p = plot_kv_cache_profiling(metrics_all["kv_cache_profiling"], fig_dir / "kv_cache_profiling.png")
        outputs["kv_cache_profiling"] = str(p)

    if "sft_perplexity" in metrics_all and "peft_profiling" in metrics_all:
        p = plot_sft_lora_vs_fullft(
            metrics_all["sft_perplexity"],
            metrics_all["peft_profiling"],
            training_curves.get("sft", {}),
            fig_dir / "sft_lora_vs_fullft.png",
        )
        outputs["sft_lora_vs_fullft"] = str(p)

    if "dpo_eval" in metrics_all:
        p = plot_dpo_alignment_dynamics(
            training_curves.get("dpo", {}),
            metrics_all["dpo_eval"],
            fig_dir / "dpo_alignment_dynamics.png",
        )
        outputs["dpo_alignment_dynamics"] = str(p)

    if "llm_judge" in metrics_all:
        p = plot_llm_judge_winrates(metrics_all["llm_judge"], fig_dir / "llm_judge_winrates.png")
        outputs["llm_judge_winrates"] = str(p)

    if "safety_eval" in metrics_all:
        p = plot_guardrails_safety_asr(metrics_all["safety_eval"], fig_dir / "guardrails_safety_asr.png")
        outputs["guardrails_safety_asr"] = str(p)

    return outputs
