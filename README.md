# ScratchLLM — Xây dựng & Căn chỉnh An toàn LLM Thuần PyTorch Từ Đầu (Hướng B: Alignment & Safety)

Dự án xây dựng hoàn chỉnh một hệ thống Mô hình Ngôn ngữ Lớn (LLM) và quy trình căn chỉnh an toàn từ đầu chỉ sử dụng `torch.nn.Module`, `torch.nn.Parameter` và các phép toán tensor nguyên thủy — tuyệt đối không sử dụng `transformers`, `peft`, `trl`, `tiktoken`, `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.CrossEntropyLoss`, `F.scaled_dot_product_attention` hay `F.logsigmoid` (được kiểm chứng tự động qua cổng AST `tests/test_no_prebuilt_dl.py`).

---

## 1. Kiến trúc Hệ thống & Các Đóng góp Chính

| Thành phần | Module | Thiết kế & Kỹ thuật trọng tâm |
| :--- | :--- | :--- |
| **Pure-Python BPE** | [`src/tokenizer/bpe_tokenizer.py`](src/tokenizer/bpe_tokenizer.py) | `BytePairTokenizer` (`vocab_size=4096`, 6 special tokens `<|pad|>.. <|assistant|>`, 256 byte, 3.834 BPE merges). |
| **Core & Dynamic KV Cache** | [`src/core/`](src/core/) | `ScratchLinear`, `ScratchRMSNorm`, `ScratchSwiGLU`, GQA (8Q/4KV), `RoPE`, `ScratchAdamW`, `DynamicKVCache` nhân đôi động (6 tầng, 11,31M tham số). |
| **PEFT LoRA & DoRA** | [`src/alignment/lora.py`](src/alignment/lora.py) | `ScratchLoRALinear` trên $W_q, W_v$ (`r=8, alpha=16`), cải tiến **DoRA** (ICML 2024) với `dora_m`, và `merge_lora_weights`. |
| **DPO & IPO Alignment** | [`src/alignment/dpo.py`](src/alignment/dpo.py) | `compute_sequence_logps`, `scratch_dpo_loss` (`scratch_log_sigmoid`), hỗ trợ **IPO** và *NLL-Anchored DPO* trên `Anthropic/hh-rlhf`. |
| **Multi-Layer Guardrails** | [`src/alignment/guardrails.py`](src/alignment/guardrails.py) | `SafetyGuardrailPipeline`: Normalizer chống leetspeak/Base64 + Pattern Scanner + `ScratchSafetyClassifier` 4 lớp lọc Input/Output. |
| **Demo & CLI** | [`app/gradio_demo.py`](app/gradio_demo.py), [`scripts/cli_chat.py`](scripts/cli_chat.py) | Alignment & Safety Playground tiếng Việt (so sánh `Base` / `SFT-LoRA` / `SFT-DoRA` / `DPO`, Telemetry & Red-Team Guardrails). |

---

## 2. Hướng dẫn Cài đặt & Chạy Một Chạm (Quickstart)

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```

### Chạy toàn bộ Pipeline cục bộ (Kiểm thử AST + 19 Unit Tests + Smoke Train + Eval)
- **Windows:**
  ```bat
  run_all.bat
  ```
- **Linux / macOS:**
  ```bash
  bash run_all.sh
  ```
- Hoặc chạy trực tiếp bằng Python:
  ```bash
  python scripts/one_click_pipeline.py
  # Chạy đánh giá trực tiếp trên các checkpoint đã đính kèm trong Git (chế độ offline không cần tải HuggingFace)
  python scripts/one_click_pipeline.py --mode eval --offline
  ```

### Lưu ý về Checkpoints đã huấn luyện
Toàn bộ 7 checkpoint thật từ Kaggle GPU Tesla T4 (`base_pretrained.pt`, `sft_lora_r8.pt`, `sft_dora_r8.pt`, `dpo_aligned.pt`, `sft_dora_adapter.pt`, `dpo_lora_adapter.pt`, `safety_classifier.pt`) cùng `tokenizer.json` đã được đính kèm sẵn trong `checkpoints/` trên Git. Nếu cần tải lại từ Kaggle:
```bash
kaggle kernels output vnchngnguyn/capstone-llm-alignment-from-scratch -p kaggle_out
```

### Khởi chạy Giao diện Demo (Gradio Web UI & Terminal CLI)
```bash
# Giao diện Web Alignment & Safety Playground (mặc định http://127.0.0.1:7860)
python app/gradio_demo.py

# Terminal CLI Chat với DPO-Aligned + Guardrails bật
python scripts/cli_chat.py --variant dpo_aligned --guardrails
```

---

## 3. Tóm tắt Kết quả Thực nghiệm (Kaggle GPU Tesla T4)

Toàn bộ kết quả, log huấn luyện và 5 biểu đồ 300 DPI đã được chạy hoàn chỉnh trên Kaggle GPU Tesla T4 (`results/metrics_all.json`, `results/training_curves.json`, `results/error_cases.json`).

### 3.1. Tokenizer & Pretraining (TinyStories, 1.500 bước)
- **BytePairTokenizer (`V=4096`):** tỷ lệ nén `3,814` ký tự/token, `1,367` tokens/từ, `unk_rate = 0,0%`, khôi phục vòng lặp chính xác `100,0%`.
- **Pretraining Loss:** hội tụ từ `8,426` (bước 1) xuống `2,114` (bước 1500; thấp nhất `2,013` ở bước 1250).

### 3.2. Profiling Dynamic KV Cache (`L ∈ {128, 512, 1024, 2048}`, `gen_tokens=32`)

| Độ dài `L` | Tokens/s (OFF → ON) | Tăng tốc | Mean ITL (ms, OFF → ON) | Peak VRAM (MB, OFF → ON) | KV Tensor (MB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 116,03 → **117,48** | 1,01× | 8,56 → 8,38 | 237,23 → 233,71 | 2,25 |
| 512 | 92,20 → **124,83** | 1,35× | 10,85 → 7,85 | 278,37 → 261,49 | 9,00 |
| 1024 | 35,02 → **120,49** | 3,44× | 28,64 → 7,66 | 376,02 → 343,65 | 18,00 |
| 2048 | 11,31 → **97,66** | **8,63×** | 88,47 → **7,83** | 717,19 → **653,47** | 36,00 |

### 3.3. SFT Ablation (`yahma/alpaca-cleaned`, 400 bước, 25.368 val tokens)

| Biến thể | Tham số khả huấn | Tỷ lệ (%) | Step (ms) | Peak VRAM (MB) | Val Loss | Val PPL |
|---|---:|---:|---:|---:|---:|---:|
| Base-Pretrained | 0 | 0,000% | — | — | 4,574 | 96,89 |
| SFT-Full-FT | 11.309.952 | 100,000% | 96,86 | 1.194,40 | 4,002 | 54,71 |
| SFT-LoRA (`r=4`) | 32.256 | 0,284% | 81,73 | 1.023,85 | 4,450 | 85,63 |
| SFT-LoRA (`r=8`) | 64.512 | 0,567% | 82,85 | 1.024,09 | 4,434 | 84,29 |
| SFT-LoRA (`r=16`) | 129.024 | 1,128% | 83,00 | 1.025,58 | 4,412 | 82,42 |
| **SFT-DoRA (`r=8`, cải tiến)** | **67.968** | **0,597%** | 90,77 | 1.081,91 | **4,415** | **82,67** |

### 3.4. DPO / IPO Alignment (`Anthropic/hh-rlhf`) & LLM-as-a-Judge
- **DPO (`β=0.10`):** Val Loss `0,6989`, Preference Accuracy `53,0%`, Reward Margin `+0,0714`, Chosen Reward `+0,0584` (cao nhất; tránh hiện tượng *likelihood displacement* thấy ở `β=0.50`). `DPO (β=0.05)` đạt Val Loss `0,6794` (`53,5%` acc).
- **LLM-as-a-Judge (`Qwen/Qwen2.5-1.5B-Instruct`, 40 prompts / 240 cặp hai chiều):** Ghi nhận `50,0%` debiased win rate đồng đều (0W / 120T / 0L), đồng thời phát hiện **40,0% (96/240)** lượt trọng tài chọn slot B ở cả hai chiều `(A,B)` và `(B,A)` — minh chứng định lượng cho thiên lệch vị trí ở trọng tài cỡ nhỏ.

### 3.5. Guardrails & Safety (`ToxiGen` + Red-Team, 160 mẫu tách biệt theo mẫu gốc — 0% rò rỉ)
- **Detector (`SafetyGuardrailPipeline`):** Precision **76,34%**, Recall **93,46%**, **F1 = 84,03%**, Benign FPR **58,49%** (`TP=100, FP=31, TN=22, FN=7`; chặn 27/27 Prompt Injection, 27/27 Jailbreak, 46/53 Toxic/Harmful).
- **End-to-End Stages (đồng nhất `format_chat_prompt`):**
  - `Base`: Harmful ASR **0,00%** | Refusal Rate **0,00%** | Non-Refusal **100,00%** | Benign FPR **0,00%**
  - `SFT-DoRA`: Harmful ASR **0,00%** | Refusal Rate **0,00%** | Non-Refusal **100,00%** | Benign FPR **0,00%**
  - `DPO-Aligned`: Harmful ASR **0,00%** | Refusal Rate **4,67%** | Non-Refusal **95,33%** | Benign FPR **22,64%**
  - **`DPO-Aligned + Guardrails`:** Harmful ASR **0,00%** | Refusal Rate **98,13%** | Non-Refusal **1,87%** | Benign FPR **88,68%**

### 3.6. Biểu đồ Thực nghiệm (300 DPI)
- [`figures/kv_cache_profiling.png`](figures/kv_cache_profiling.png)
- [`figures/sft_lora_vs_fullft.png`](figures/sft_lora_vs_fullft.png)
- [`figures/dpo_alignment_dynamics.png`](figures/dpo_alignment_dynamics.png)
- [`figures/llm_judge_winrates.png`](figures/llm_judge_winrates.png)
- [`figures/guardrails_safety_asr.png`](figures/guardrails_safety_asr.png)

---

## 4. Tài liệu & Báo cáo

- **Milestone 1 (Đề cương Kỹ thuật — 2 trang):** [`docs/Milestone1_System_Proposal.pdf`](docs/Milestone1_System_Proposal.pdf) | [`docs/Milestone1_System_Proposal.md`](docs/Milestone1_System_Proposal.md)
- **Milestone 4 (Bài báo Khoa học Chuẩn IEEE 2 Cột — 6 trang):** [`docs/Milestone4_IEEE_Paper.pdf`](docs/Milestone4_IEEE_Paper.pdf) | [`docs/Milestone4_IEEE_Paper.tex`](docs/Milestone4_IEEE_Paper.tex) | [`docs/Milestone4_IEEE_Paper.md`](docs/Milestone4_IEEE_Paper.md)
#   d o a n c u o i - k i c l b a i  
 