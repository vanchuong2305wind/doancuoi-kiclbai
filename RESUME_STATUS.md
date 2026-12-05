# ✅ TRẠNG THÁI DỰ ÁN — HOÀN THÀNH 100% (BẢN TỐI ƯU v3)

> **Cập nhật lần cuối:** 2026-12-05 (GMT+7)  
> **Hướng chuyên sâu:** **Hướng B — Tinh chỉnh Hiệu quả, Căn chỉnh Hành vi & An toàn (Alignment & Safety)**  
> **Kaggle Kernel:** `vnchngnguyn/capstone-llm-alignment-from-scratch` (**v3 `COMPLETE`** trên GPU Tesla T4)

---

## Tổng hợp Hạng mục Hoàn thiện

| Hạng mục | Tệp / Đường dẫn | Kết quả kiểm chứng (v3) |
|---|---|---|
| **Tokenizer BPE thuần Python** | `src/tokenizer/bpe_tokenizer.py` | `vocab=4096`, compression `3,794`, `unk=0%`, `roundtrip=100%` |
| **Transformer & Dynamic KV Cache** | `src/core/`, `src/inference/generator.py` | 11,31M params, tăng tốc **8,60×** tại `L=2048` (`100,26` vs `11,66` tok/s), giảm `63,05 MB` VRAM, có `repetition_penalty` |
| **PEFT LoRA & Cải tiến DoRA** | `src/alignment/lora.py` | `SFT-DoRA (r=8)` (`0,597%` params) đạt Val PPL **41,14**, vượt `LoRA (r=16)` (`41,66`) |
| **DPO & IPO chuẩn hóa $\beta^2$** | `src/alignment/dpo.py` | `DPO (β=0.1)` Acc **57,6%**, Margin `+0,1151`, Benign FPR giảm còn `10,39%`; `IPO` loss **0,2677**, Acc **54,8%** |
| **LLM-as-a-Judge (`Qwen2.5-3B`)** | `src/eval/alignment_eval.py` | `DPO-Aligned` dẫn đầu (**51,25%**), Position-B bias giảm `40,0% → 26,25%` |
| **Guardrails N-gram & Calibration** | `src/alignment/guardrails.py` | Detector Precision **82,35%**, F1 **83,33%**, Benign FPR giảm `58,49% → 19,48%`; E2E FPR giảm `88,68% → 33,77%` |
| **Báo cáo IEEE LaTeX chuẩn** | `docs/Milestone4_IEEE_Paper.{tex,pdf,md}` | Biên dịch trực tiếp bằng `pdflatex` (`IEEEtran` + Tiếng Việt T5) |
| **Slide Thuyết trình & Phản biện** | `docs/Presentation_TrackB_Alignment.pptx`, `docs/Slide_Speaker_Notes_and_QA.md` | 13 slide 16:9 dựng bằng `scripts/build_slides.py` + 10 câu Q&A phản biện |
| **Kiểm thử & AST Gate** | `tests/` | **23/23 PASS** + `train_local_smoke.py` PASS |
