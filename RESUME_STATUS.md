# ✅ TRẠNG THÁI DỰ ÁN — HOÀN THÀNH 100% (BẢN TỐI ƯU v4 — 27,01M)

> **Cập nhật lần cuối:** 2026-12-06 (GMT+7)  
> **Hướng chuyên sâu:** **Hướng B — Tinh chỉnh Hiệu quả, Căn chỉnh Hành vi & An toàn (Alignment & Safety)**  
> **Kaggle Kernel:** `vnchngnguyn/capstone-llm-alignment-from-scratch` (**Version #6 / `v4` `COMPLETE`** trên GPU Tesla T4)

---

## Tổng hợp Hạng mục Hoàn thiện (`v4`)

| Hạng mục | Tệp / Đường dẫn | Kết quả kiểm chứng (`v4`) |
|---|---|---|
| **Tokenizer BPE thuần Python** | `src/tokenizer/bpe_tokenizer.py` | `vocab=8192`, compression `3,903`, `unk=0%`, `roundtrip=100%` |
| **Transformer & Dynamic KV Cache** | `src/core/`, `src/inference/generator.py` | **27,01M** params (8L, `d=512`, GQA 8/4), $\max|\Delta|=2{,}29\times 10^{-5}$ (`100%` Greedy), tăng tốc **`9,66×`** tại `L=2048` (`67,35` vs `6,97` tok/s), tiết kiệm `116,25 MB` VRAM |
| **PEFT LoRA & Cải tiến DoRA** | `src/alignment/lora.py` | `SFT-DoRA (r=8)` (`0,445%` params) đạt Val PPL **`18,04`** (giảm hơn nửa so với `v3` `41,14`), ngang `LoRA (r=16)` (`18,02`) |
| **DPO dừng sớm & IPO chuẩn hóa $\beta^2$** | `src/alignment/dpo.py` | `DPO (β=0.05)` Acc `52,3%`, `DPO (β=0.1)` chọn mốc dừng sớm **Step 200**, `IPO` loss **`0,2687`** |
| **LLM-as-a-Judge (`Qwen2.5-3B` + MT-Bench)** | `src/eval/alignment_eval.py` | `SFT-DoRA` #1 Win-Rate (**`53,31%`**, điểm `1,60` = `97,3%` `Full-FT`), cả `DoRA` và `DPO` thắng `Base` **`60,29%`**, Position-B bias giảm còn **`15,29%`** |
| **Guardrails N-gram & Calibration** | `src/alignment/guardrails.py` | Detector **Precision `100,0%`**, **Benign FPR `0,00%`** (`0/96`), chặn **`100%` Adversarial (`47/47`)**, độ trễ **`1,33 / 1,86 ms`**; **E2E FPR giảm còn `5,21%`**, ASR `0,00%` |
| **Báo cáo IEEE LaTeX chuẩn + TikZ** | `docs/Milestone4_IEEE_Paper.{tex,pdf,md}` | Biên dịch trực tiếp bằng `pdflatex` (`IEEEtran` + TikZ Hình 1 + 6 biểu đồ 300 DPI) |
| **Slide Thuyết trình & Phản biện** | `docs/Presentation_TrackB_Alignment.pptx`, `docs/Slide_Speaker_Notes_and_QA.md` | 13 slide 16:9 + 10 câu Q&A phản biện cập nhật trọn bộ số liệu `v4` |
| **Kiểm thử & AST Gate** | `tests/` | **24/24 PASS** + `train_local_smoke.py` PASS + CLI kiểm thử trực tiếp trên checkpoint `27,01M` |
