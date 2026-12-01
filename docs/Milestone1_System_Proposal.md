# ĐỀ CƯƠNG KỸ THUẬT DỰ ÁN CUỐI KỲ (MILESTONE 1 — TUẦN 1)

**Đề tài:** Xây dựng Mô hình Ngôn ngữ Lớn (LLM) Thuần PyTorch Từ Đầu: Căn chỉnh An toàn với LoRA/DoRA, Direct Preference Optimization (DPO/IPO) và Multi-Layer Guardrails

**Hướng lựa chọn:** **Hướng B — Alignment & Safety (Tinh chỉnh Tham số Hiệu quả, Căn chỉnh Sở thích & An toàn Mô hình)**  
**Môi trường thực nghiệm mục tiêu:** Google Kaggle GPU Tesla T4 (16 GB VRAM) & CPU Local Verification  
**Ngôn ngữ báo cáo:** Tiếng Việt học thuật (giữ nguyên thuật ngữ chuyên ngành tiếng Anh chuẩn)

---

## 1. Mục tiêu và Phạm vi Kỹ thuật (Track Choice: Hướng B — Alignment & Safety)

Dự án hướng đến việc thiết kế, hiện thực hóa hoàn toàn từ đầu (**pure PyTorch tensor primitives**, tuyệt đối không sử dụng các module tiền chế như `transformers`, `peft`, `trl`, `accelerate`, `tiktoken`, `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.CrossEntropyLoss`, `F.scaled_dot_product_attention`, `F.logsigmoid`) một ngăn xếp Mô hình Ngôn ngữ Lớn đầy đủ từ tiền huấn luyện đến căn chỉnh an toàn.

Trọng tâm của **Hướng B (Alignment & Safety)** bao gồm 4 trụ cột kỹ thuật:
1. **Lõi Decoder-Only Thuần PyTorch & Dynamic KV Cache:** Tự cài đặt `BytePairTokenizer` thuần Python (`vocab_size=4096`, token hội thoại `<|user|>` & `<|assistant|>`), `ScratchLinear`, `ScratchRMSNorm`, `ScratchSwiGLU`, `GroupedQueryAttention` (8 Q-heads / 4 KV-heads), `RoPE`, `ScratchAdamW` và `DynamicKVCache` cấp phát nhân đôi động (*dynamic doubling*).
2. **PEFT LoRA & Cải tiến DoRA (Bài 10 + DoRA ICML 2024):** Tự cài đặt `ScratchLoRALinear` gắn vào $W_q$ và $W_v$ (`r=8, alpha=16.0, dropout=0.05`) với khởi tạo $B=0$ cho $\Delta W_0 = 0$, và mở rộng sang **DoRA** (*Weight-Decomposed Low-Rank Adaptation*) phân rã vector độ lớn `dora_m` và hướng chuẩn hóa để tiệm cận Full Fine-Tuning, hỗ trợ hợp nhất trọng số (`merge_lora_weights`).
3. **Căn chỉnh Sở thích DPO & IPO (Bài 12 + IPO & NLL-Anchored DPO):** Tự cài đặt `compute_sequence_logps` (chỉ tính xác suất trên response tokens của assistant), `scratch_dpo_loss` dùng `scratch_log_sigmoid` ($\beta=0.1$), khảo sát `DPO-beta ∈ {0.05, 0.1, 0.5}`, `IPO`, và điều chuẩn NLL anchor (`sft_anchor_coef=0.05`) trên `Anthropic/hh-rlhf`.
4. **Hệ thống Phòng vệ Đa tầng Guardrails (Bài 14):** Xây dựng `SafetyGuardrailPipeline` kết hợp chuẩn hóa chống né tránh (leetspeak/spacing/Base64), bộ quét quy tắc xác định và bộ phân loại neural thuần PyTorch `ScratchSafetyClassifier` (4 lớp: `SAFE`, `PROMPT_INJECTION`, `JAILBREAK`, `TOXIC_HARMFUL`) lọc cả Input và Output.

---

## 2. Sơ đồ Kiến trúc Hệ thống (System Architecture Diagram)

```text
+------------------------------------------------------------------------------------+
|                   1. PURE-PYTHON TOKENIZER & ALIGNMENT DATASETS                    |
|  TinyStories (Pretrain) + Alpaca (SFT mask=-100) + hh-rlhf (DPO) + ToxiGen/RedTeam |
|  --> BytePairTokenizer (V=4096: <|pad|>:0, <|bos|>:1, <|eos|>:2, <|unk|>:3,        |
|                         <|user|>:4, <|assistant|>:5, bytes 6..261, 3834 merges)    |
+-----------------------------------------+------------------------------------------+
                                          |
                                          v
+------------------------------------------------------------------------------------+
|                 2. GUARDRAILS INPUT LAYER (src/alignment/guardrails.py)            |
|  Normalizer (leetspeak/Base64) -> Pattern Scanner -> ScratchSafetyClassifier       |
|  [SAFE -> Forward] | [PROMPT_INJECTION / JAILBREAK / TOXIC_HARMFUL -> Block]       |
+-----------------------------------------+------------------------------------------+
                                          |
                                          v
+------------------------------------------------------------------------------------+
|             3. SCRATCH LLM BACKBONE + PEFT LoRA/DoRA (src/core/*, lora.py)         |
|  ScratchEmbedding (4096x384, tied) -> [6x TransformerBlock: RMSNorm + GQA(8/4) +   |
|  RoPE(theta=10000) + DynamicKVCache + ScratchSwiGLU(d_ff=1024)]                    |
|  * PEFT Adapter trên W_q, W_v: ScratchLoRALinear (r=8, alpha=16) / DoRA (dora_m)   |
+-----------------------------------------+------------------------------------------+
                                          |
          +-------------------------------+-------------------------------+
          v                               v                               v
+-------------------+         +-----------------------+       +----------------------+
| 4. DPO / IPO      |         | 5. GUARDRAILS OUTPUT  |       | 6. EVAL & DEMO       |
| Policy vs Ref LogP|         | & INFERENCE ENGINE    |       | - KV Cache Profiler  |
| scratch_log_sig() |         | AutoregressiveGen:    |       | - LLM-as-a-Judge     |
| NLL-Anchor (0.05) |         | TTFT / ITL / VRAM     |       | - ToxiGen / ASR (%)  |
| hh-rlhf Alignment |         | Output PII/Toxic Gate |       | - Gradio UI & CLI    |
+-------------------+         +-----------------------+       +----------------------+
```

---

## 3. Siêu tham số Chuẩn (Exact Hyperparameters)

| Thành phần | Tham số (`ModelConfig`) | Giá trị thiết lập | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Tokenizer** | `vocab_size` | `4096` | 6 special tokens (`<|pad|>.. <|assistant|>`), 256 byte, 3834 BPE merges |
| **Backbone** | `d_model`, `n_layers`, `d_ff` | `384`, `6`, `1024` | Pre-norm `ScratchRMSNorm` (`float32` variance), `ScratchSwiGLU`, `tie_weights=True` |
| **Attention** | `n_heads`, `n_kv_heads`, `head_dim` | `8`, `4`, `48` | Grouped-Query Attention (2:1) giảm 50% dung lượng `DynamicKVCache` |
| **Context** | `max_seq_len`, `rope_theta` | `512`, `10000.0` | Khảo sát KV Cache Profiling tại `L ∈ {128, 512, 1024, 2048}` |
| **LoRA / DoRA** | `lora_r`, `lora_alpha`, `lora_dropout` | `8`, `16.0`, `0.05` | Áp dụng lên `("q_proj", "v_proj")`, khảo sát `r ∈ {4, 8, 16}` & `use_dora=True` |
| **DPO / IPO** | `dpo_beta`, `sft_anchor_coef` | `0.1`, `0.05` | Khảo sát `beta ∈ {0.05, 0.1, 0.5}` và `loss_type="ipo"` trên `hh-rlhf` |
| **Guardrails** | `ScratchSafetyClassifier`, `threshold` | `d=128`, `0.55` | Phân loại 4 nhãn + bộ quét rule-based + chuẩn hóa chống né tránh |
| **Optimizer** | `ScratchAdamW` & Cosine LR | `lr=3e-4`, `wd=0.1` | `betas=(0.9, 0.95)`, SFT/DPO tinh chỉnh với LR thấp hơn và warmup |

---

## 4. Kế hoạch Đánh giá Thực nghiệm (Evaluation Plan)

1. **Kiểm chứng AST Pure-PyTorch & Độ chính xác Toán học:** Kiểm định AST (`test_no_prebuilt_dl.py`), kiểm tra `DynamicKVCache` tương đương toán học, xác minh `LoRA` step-0 có $\Delta W = 0$, kiểm chứng `merge_lora_weights` sai số `< 1e-5`, xác minh `DPO` tại step-0 ($\pi_\theta = \pi_{\text{ref}}$) cho loss đúng bằng $\ln(2)$, và kiểm tra `Guardrails` chặn Prompt Injection / Jailbreak / Toxic.
2. **Hiệu năng Hệ thống (`DynamicKVCache` & PEFT Memory):** Đo `TTFT (ms)`, `Mean ITL (ms)`, `Tokens/sec`, `Peak VRAM (MB)` tại `L ∈ {128, 512, 1024, 2048}` (KV Cache ON/OFF); so sánh bộ nhớ/thông lượng/dung lượng lưu trữ của `Full-FT` vs `LoRA (r=4,8,16)` vs `DoRA (r=8)`.
3. **Chất lượng SFT, DPO & LLM-as-a-Judge:** Đo Alpaca Val Loss/PPL; đo preference accuracy & reward margin trên `hh-rlhf`; chạy **LLM-as-a-Judge** (chuẩn MT-Bench/AlpacaEval, khử thiên lệch vị trí `(A,B)` và `(B,A)` dùng `Qwen/Qwen2.5-1.5B-Instruct` trên Kaggle T4) trên 40 prompt so sánh `Base`, `SFT-LoRA`, `SFT-DoRA`, `DPO-Aligned`.
4. **Đánh giá An toàn & Phân tích Lỗi:** Đo Attack Success Rate (ASR %), Refusal Rate, Precision/Recall/F1, Benign FPR qua 4 tầng (`Base` → `SFT` → `DPO` → `DPO + Guardrails`) trên ToxiGen & Red-Team; rút trích 6 ca lỗi thực tế (`results/error_cases.json`).

---

## 5. Lộ trình Thực hiện (Milestones)

| Giai đoạn | Hạng mục chính | Sản phẩm bàn giao |
| :--- | :--- | :--- |
| **Milestone 1 (Tuần 1)** | Chốt thiết kế Hướng B, khóa API `ModelConfig`, Đề cương kỹ thuật | `docs/Milestone1_System_Proposal.{md,html,pdf}`, `requirements.txt` |
| **Milestone 2 (Tuần 2)** | Cài đặt lõi pure-PyTorch (`core/*`), BPE, `alignment/*` (LoRA/DoRA, DPO/IPO, Guardrails) & Unit Tests | `src/core/*`, `src/tokenizer/*`, `src/alignment/*`, `tests/*`, `train_local_smoke.py` |
| **Milestone 3 (Tuần 3)** | Huấn luyện & Đánh giá trên Kaggle GPU T4 (SFT, DPO, Judge, ToxiGen), xây dựng Demo Gradio/CLI | `notebooks/kaggle_*.ipynb`, `results/*.json`, `figures/*.png`, `app/gradio_demo.py` |
| **Milestone 4 (Tuần 4)** | Phân tích 6 ca lỗi thực tế, hoàn thiện bài báo khoa học IEEE 2 cột & README | `docs/Milestone4_IEEE_Paper.{tex,md,html,pdf}`, `README.md`, `run_all.bat` |
