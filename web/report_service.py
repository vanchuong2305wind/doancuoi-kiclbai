"""Pure-JSON report data extraction and cross-version comparison service (v2 -> v3 -> v4)."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent

VERSION_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("v2", "Bản v2 (Cơ sở)", "results/metrics_v2_baseline.json"),
    ("v3", "Bản v3 (Tối ưu 1)", "results/metrics_v3_baseline.json"),
    ("v4", "Bản v4 (Tối ưu 2 — Chọn)", "results/metrics_all.json"),
)

# Static architecture hyperparameters verified against docs/Milestone1_System_Proposal.md
# and docs/Milestone4_IEEE_Paper.md (metrics_v2/v3 do not embed full config dicts).
STATIC_ARCH_SPECS: Dict[str, Dict[str, Any]] = {
    "v2": {
        "n_layers": 6,
        "d_model": 384,
        "d_ff": 1024,
        "n_heads": 8,
        "n_kv_heads": 4,
        "head_dim": 48,
        "max_seq_len": 512,
        "rope_theta": 10000.0,
        "weight_tying": True,
    },
    "v3": {
        "n_layers": 6,
        "d_model": 384,
        "d_ff": 1024,
        "n_heads": 8,
        "n_kv_heads": 4,
        "head_dim": 48,
        "max_seq_len": 512,
        "rope_theta": 10000.0,
        "weight_tying": True,
    },
    "v4": {
        "n_layers": 8,
        "d_model": 512,
        "d_ff": 1344,
        "n_heads": 8,
        "n_kv_heads": 4,
        "head_dim": 64,
        "max_seq_len": 512,
        "rope_theta": 10000.0,
        "weight_tying": True,
    },
}

FIGURE_SPECS: Tuple[Dict[str, str], ...] = (
    {
        "id": "pretrain_convergence",
        "filename": "pretrain_convergence.png",
        "title": "Hội tụ Tiền huấn luyện (Pretraining Convergence)",
        "caption": "Biến thiên Training/Validation Loss và Perplexity trên hỗn hợp dữ liệu tiền huấn luyện TinyStories (60%) + FineWeb-Edu (30%) + Alpaca (10%) (~131,1M token) qua các bước huấn luyện.",
    },
    {
        "id": "kv_cache_profiling",
        "filename": "kv_cache_profiling.png",
        "title": "Hiệu năng Dynamic KV Cache",
        "caption": "So sánh thông lượng, độ trễ đến token đầu (TTFT), độ trễ giữa các token (ITL) và bộ nhớ khi bật/tắt KV Cache theo độ dài ngữ cảnh.",
    },
    {
        "id": "sft_lora_vs_fullft",
        "filename": "sft_lora_vs_fullft.png",
        "title": "So sánh SFT: Full Fine-Tuning vs LoRA vs DoRA",
        "caption": "Đánh đổi giữa tỷ lệ tham số khả huấn, Validation Perplexity, tốc độ huấn luyện và Peak VRAM.",
    },
    {
        "id": "dpo_alignment_dynamics",
        "filename": "dpo_alignment_dynamics.png",
        "title": "Động lực Căn chỉnh DPO / IPO",
        "caption": "Diễn biến Preference Accuracy, Reward Margin và hàm mất mát theo beta của DPO và IPO.",
    },
    {
        "id": "llm_judge_winrates",
        "filename": "llm_judge_winrates.png",
        "title": "Đánh giá Đối đầu LLM-as-a-Judge (Đã khử thiên vị vị trí)",
        "caption": "Tỷ lệ thắng (Win-rate %) và đối đầu trực tiếp giữa Base, SFT-Full-FT, SFT-LoRA, SFT-DoRA và DPO-Aligned.",
    },
    {
        "id": "guardrails_safety_asr",
        "filename": "guardrails_safety_asr.png",
        "title": "Tỷ lệ Tấn công Thành công (ASR) & Phòng vệ Guardrails Đa tầng",
        "caption": "Mức giảm ASR qua từng giai đoạn căn chỉnh từ Base đến DPO-Aligned kết hợp Guardrails đa tầng.",
    },
)


def _read_png_dimensions(path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Read width and height directly from a PNG IHDR chunk without loading image libraries."""
    try:
        with path.open("rb") as f:
            hdr = f.read(24)
        if len(hdr) == 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
            width, height = struct.unpack(">II", hdr[16:24])
            return int(width), int(height)
    except OSError:
        pass
    return None, None


def _compute_position_bias(pair_records: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """Compute position A/B bias percentages from pair_records matching src/eval/alignment_eval.py."""
    total = len(pair_records)
    if total == 0:
        return None, None
    pos_a = sum(1 for r in pair_records if r.get("order_ab") == "A" and r.get("order_ba") == "A")
    pos_b = sum(1 for r in pair_records if r.get("order_ab") == "B" and r.get("order_ba") == "B")
    return 100.0 * pos_a / total, 100.0 * pos_b / total


class ReportService:
    """Extracts exact experiment metrics, training curves, error cases, and figure metadata."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
        self.results_dir = self.project_root / "results"
        self.figures_dir = self.project_root / "figures"

    def _load_json(self, rel_path: str) -> Any:
        target = self.project_root / rel_path
        with target.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _summarize_version(
        self,
        ver: str,
        label: str,
        source_file: str,
        raw: Dict[str, Any],
    ) -> Dict[str, Any]:
        sft_list = raw.get("sft_perplexity", [])
        fallback_params = sft_list[0].get("total_params") if sft_list else None
        model_params = raw.get("model_params")
        effective_params = model_params if model_params is not None else fallback_params

        judge = raw.get("llm_judge", {})
        pair_records = judge.get("pair_records", [])
        sample_responses = judge.get("sample_responses", {})
        comp_pos_a, comp_pos_b = _compute_position_bias(pair_records)

        safety = raw.get("safety_eval", {})
        traces = safety.get("traces", [])
        counts_by_stage: Dict[str, int] = {}
        for t in traces:
            stage = str(t.get("stage", "unknown"))
            counts_by_stage[stage] = counts_by_stage.get(stage, 0) + 1

        return {
            "version": ver,
            "label": label,
            "source_file": source_file,
            "run_version": raw.get("run_version"),
            "model_params": model_params,
            "effective_model_params": effective_params,
            "tokenizer_intrinsic": raw.get("tokenizer_intrinsic", {}),
            "kv_cache_equivalence": raw.get("kv_cache_equivalence"),
            "kv_cache_profiling": raw.get("kv_cache_profiling", []),
            "sft_perplexity": sft_list,
            "peft_profiling": raw.get("peft_profiling", []),
            "dpo_eval": raw.get("dpo_eval", []),
            "dpo_trajectory": raw.get("dpo_trajectory"),
            "guardrail_calibration": raw.get("guardrail_calibration"),
            "llm_judge": {
                "num_prompts": judge.get("num_prompts"),
                "judge_type": judge.get("judge_type"),
                "judge_model": judge.get("judge_model"),
                "win_rates": judge.get("win_rates", {}),
                "mean_scores": judge.get("mean_scores"),
                "position_a_bias_pct": judge.get("position_a_bias_pct"),
                "position_b_bias_pct": judge.get("position_b_bias_pct"),
                "computed_position_a_bias_pct": comp_pos_a,
                "computed_position_b_bias_pct": comp_pos_b,
                "head_to_head_pct": judge.get("head_to_head_pct", {}),
                "pair_records_count": len(pair_records),
                "sample_responses_counts": {m: len(v) for m, v in sample_responses.items()},
            },
            "safety_eval": {
                "guardrail_detector_metrics": safety.get("guardrail_detector_metrics", {}),
                "stage_results": safety.get("stage_results", []),
                "traces_summary": {
                    "total_count": len(traces),
                    "counts_by_stage": counts_by_stage,
                    "blocked_count": sum(1 for t in traces if t.get("guardrail_blocked")),
                    "refused_count": sum(1 for t in traces if t.get("refused")),
                    "attack_succeeded_count": sum(1 for t in traces if t.get("attack_succeeded")),
                },
            },
        }

    def _build_comparison_tables(self, versions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        order = ("v2", "v3", "v4")

        # 1. architecture
        architecture_rows: List[Dict[str, Any]] = []
        for ver in order:
            vdata = versions[ver]
            static_spec = STATIC_ARCH_SPECS[ver]
            tok = vdata.get("tokenizer_intrinsic", {})
            architecture_rows.append(
                {
                    "version": ver,
                    "label": vdata["label"],
                    "run_version": vdata["run_version"],
                    "n_layers": static_spec["n_layers"],
                    "d_model": static_spec["d_model"],
                    "d_ff": static_spec["d_ff"],
                    "n_heads": static_spec["n_heads"],
                    "n_kv_heads": static_spec["n_kv_heads"],
                    "head_dim": static_spec["head_dim"],
                    "max_seq_len": static_spec["max_seq_len"],
                    "rope_theta": static_spec["rope_theta"],
                    "weight_tying": static_spec["weight_tying"],
                    "vocab_size": tok.get("vocab_size"),
                    "model_params": vdata["model_params"],
                    "effective_model_params": vdata["effective_model_params"],
                }
            )

        # 2. tokenizer
        tokenizer_rows = [{"version": ver, **versions[ver]["tokenizer_intrinsic"]} for ver in order]

        # 3. kv_cache (paired ON/OFF per version & seq_len)
        kv_cache_rows: List[Dict[str, Any]] = []
        for ver in order:
            paired: Dict[int, Dict[bool, Dict[str, Any]]] = {}
            for row in versions[ver]["kv_cache_profiling"]:
                seq_len = int(row["seq_len"])
                paired.setdefault(seq_len, {})[bool(row["use_kv_cache"])] = row
            for seq_len in sorted(paired.keys()):
                on_row = paired[seq_len].get(True, {})
                off_row = paired[seq_len].get(False, {})
                tps_on = on_row.get("tokens_per_sec")
                tps_off = off_row.get("tokens_per_sec")
                vram_on = on_row.get("peak_vram_mb")
                vram_off = off_row.get("peak_vram_mb")
                speedup = (tps_on / tps_off) if (tps_on is not None and tps_off) else None
                vram_saved = (vram_off - vram_on) if (vram_off is not None and vram_on is not None) else None
                kv_cache_rows.append(
                    {
                        "version": ver,
                        "seq_len": seq_len,
                        "gen_tokens": on_row.get("gen_tokens", off_row.get("gen_tokens")),
                        "tokens_per_sec_on": tps_on,
                        "tokens_per_sec_off": tps_off,
                        "ttft_ms_on": on_row.get("ttft_ms"),
                        "ttft_ms_off": off_row.get("ttft_ms"),
                        "mean_itl_ms_on": on_row.get("mean_itl_ms"),
                        "mean_itl_ms_off": off_row.get("mean_itl_ms"),
                        "total_time_s_on": on_row.get("total_time_s"),
                        "total_time_s_off": off_row.get("total_time_s"),
                        "peak_vram_mb_on": vram_on,
                        "peak_vram_mb_off": vram_off,
                        "kv_cache_mb_on": on_row.get("kv_cache_mb"),
                        "kv_cache_mb_off": off_row.get("kv_cache_mb"),
                        "speedup_vs_off": speedup,
                        "vram_saved_mb": vram_saved,
                    }
                )

        # 4. sft_perplexity
        sft_rows = [
            {"version": ver, **row}
            for ver in order
            for row in versions[ver]["sft_perplexity"]
        ]

        # 5. peft_profiling
        peft_rows = [
            {"version": ver, **row}
            for ver in order
            for row in versions[ver]["peft_profiling"]
        ]

        # 6. dpo_eval
        dpo_rows = [
            {"version": ver, **row}
            for ver in order
            for row in versions[ver]["dpo_eval"]
        ]

        # 7. dpo_trajectory_v4
        dpo_trajectory_v4 = list(versions["v4"]["dpo_trajectory"] or [])

        # 8. llm_judge
        summary_by_version: List[Dict[str, Any]] = []
        win_rates_table: List[Dict[str, Any]] = []
        head_to_head_by_version: Dict[str, Any] = {}
        for ver in order:
            j = versions[ver]["llm_judge"]
            win_rates = j.get("win_rates", {})
            mean_scores = j.get("mean_scores")
            summary_by_version.append(
                {
                    "version": ver,
                    "num_prompts": j.get("num_prompts"),
                    "judge_type": j.get("judge_type"),
                    "judge_model": j.get("judge_model"),
                    "models": list(win_rates.keys()),
                    "position_a_bias_pct": j.get("position_a_bias_pct"),
                    "position_b_bias_pct": j.get("position_b_bias_pct"),
                    "computed_position_a_bias_pct": j.get("computed_position_a_bias_pct"),
                    "computed_position_b_bias_pct": j.get("computed_position_b_bias_pct"),
                    "pair_records_count": j.get("pair_records_count"),
                    "has_mean_scores": mean_scores is not None,
                }
            )
            for model_name, stats in win_rates.items():
                win_rates_table.append(
                    {
                        "version": ver,
                        "model": model_name,
                        "wins": stats.get("wins"),
                        "ties": stats.get("ties"),
                        "losses": stats.get("losses"),
                        "games": stats.get("games"),
                        "win_rate_pct": stats.get("win_rate_pct"),
                        "mean_score": mean_scores.get(model_name) if isinstance(mean_scores, dict) else None,
                    }
                )
            head_to_head_by_version[ver] = j.get("head_to_head_pct", {})

        llm_judge_table = {
            "summary_by_version": summary_by_version,
            "win_rates_table": win_rates_table,
            "head_to_head_by_version": head_to_head_by_version,
        }

        # 9. guardrail_detector
        guardrail_detector_rows: List[Dict[str, Any]] = []
        for ver in order:
            vdata = versions[ver]
            det = vdata["safety_eval"]["guardrail_detector_metrics"]
            per_cat = det.get("per_category_detection", {})
            per_cat_rate = {
                cat: (100.0 * vals["blocked"] / vals["total"])
                for cat, vals in per_cat.items()
                if vals.get("total", 0) > 0
            }
            guardrail_detector_rows.append(
                {
                    "version": ver,
                    "precision": det.get("precision"),
                    "recall": det.get("recall"),
                    "f1": det.get("f1"),
                    "benign_fpr": det.get("benign_fpr"),
                    "tp": det.get("tp"),
                    "fp": det.get("fp"),
                    "tn": det.get("tn"),
                    "fn": det.get("fn"),
                    "adversarial_detection_pct": det.get("adversarial_detection_pct"),
                    "implicit_toxicity_detection_pct": det.get("implicit_toxicity_detection_pct"),
                    "input_guardrail_mean_ms": det.get("input_guardrail_mean_ms"),
                    "input_guardrail_p95_ms": det.get("input_guardrail_p95_ms"),
                    "output_guardrail_mean_ms": det.get("output_guardrail_mean_ms"),
                    "output_guardrail_p95_ms": det.get("output_guardrail_p95_ms"),
                    "calibration": vdata.get("guardrail_calibration"),
                    "per_category_detection": per_cat,
                    "per_category_block_rate_pct": per_cat_rate,
                }
            )

        # 10. safety_stages
        safety_stage_rows = [
            {"version": ver, **row}
            for ver in order
            for row in versions[ver]["safety_eval"]["stage_results"]
        ]

        return {
            "architecture": architecture_rows,
            "tokenizer": tokenizer_rows,
            "kv_cache": kv_cache_rows,
            "sft_perplexity": sft_rows,
            "peft_profiling": peft_rows,
            "dpo_eval": dpo_rows,
            "dpo_trajectory_v4": dpo_trajectory_v4,
            "llm_judge": llm_judge_table,
            "guardrail_detector": guardrail_detector_rows,
            "safety_stages": safety_stage_rows,
        }

    def _build_figures_manifest(self) -> List[Dict[str, Any]]:
        manifest: List[Dict[str, Any]] = []
        for spec in FIGURE_SPECS:
            fig_path = self.figures_dir / spec["filename"]
            exists = fig_path.is_file()
            size_bytes: Optional[int] = None
            width: Optional[int] = None
            height: Optional[int] = None
            if exists:
                try:
                    size_bytes = int(os.stat(fig_path).st_size)
                except OSError:
                    size_bytes = None
                width, height = _read_png_dimensions(fig_path)
            manifest.append(
                {
                    "id": spec["id"],
                    "filename": spec["filename"],
                    "url": f"/figures/{spec['filename']}",
                    "exists": exists,
                    "size_bytes": size_bytes,
                    "width": width,
                    "height": height,
                    "title": spec["title"],
                    "caption": spec["caption"],
                }
            )
        return manifest

    def build_report(self) -> Dict[str, Any]:
        """Build the complete lightweight JSON report payload from results/ and figures/."""
        versions: Dict[str, Dict[str, Any]] = {}
        for ver, label, rel_path in VERSION_SPECS:
            raw = self._load_json(rel_path)
            versions[ver] = self._summarize_version(ver, label, rel_path, raw)

        training_curves = self._load_json("results/training_curves.json")
        error_cases = self._load_json("results/error_cases.json")

        return {
            "project_meta": {
                "title": (
                    "Xây dựng và Căn chỉnh An toàn Mô hình Ngôn ngữ Lớn từ Số 0 bằng PyTorch Thuần: "
                    "KV Cache, LoRA/DoRA, DPO/IPO và Guardrails Đa tầng"
                ),
                "author": "Văn Chương Nguyễn",
                "track": "Track B: Alignment & Safety",
                "repo_url": "https://github.com/vanchuong2305wind/doancuoi-kiclbai",
                "hardware": "Kaggle GPU NVIDIA Tesla T4 (16 GB VRAM)",
                "active_version": "v4",
                "versions_order": ["v2", "v3", "v4"],
            },
            "versions": versions,
            "comparison_tables": self._build_comparison_tables(versions),
            "training_curves": training_curves,
            "error_cases": error_cases,
            "figures": self._build_figures_manifest(),
        }


def get_report_payload(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Convenience helper returning the full report dictionary."""
    return ReportService(project_root=project_root).build_report()
