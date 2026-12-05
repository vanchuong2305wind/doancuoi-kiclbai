# ScratchLLM — Xây dựng & Căn chỉnh An toàn LLM Thuần PyTorch Từ Đầu (Hướng B: Alignment & Safety)

Dự án xây dựng hoàn chỉnh một hệ thống Mô hình Ngôn ngữ Lớn (LLM) và quy trình căn chỉnh an toàn từ đầu chỉ sử dụng `torch.nn.Module`, `torch.nn.Parameter` và các phép toán tensor nguyên thủy — tuyệt đối không sử dụng `transformers`, `peft`, `trl`, `tiktoken`, `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `nn.CrossEntropyLoss`, `F.scaled_dot_product_attention` hay `F.logsigmoid` (kiểm định tự động qua cổng AST `tests/test_no_prebuilt_dl.py`).

---

## 1. Kiến trúc Hệ thống & Các Đóng góp Chính

| Thành phần | Module | Thiết kế & Kỹ thuật trọng tâm |
| :--- | :--- | :--- |
| **Pure-Python BPE** | [`src/tokenizer/bpe_tokenizer.py`](src/tokenizer/bpe_tokenizer.py) | `BytePairTokenizer` (`vocab_size=4096`, 6 thẻ `<|pad|>.. <|assistant|>`, 256 byte, 3.834 BPE merges). |
| **Core & Dynamic KV Cache** | [`src/core/`](src/core/) | `ScratchLinear`, `ScratchRMSNorm`, `ScratchSwiGLU`, GQA (8Q/4KV), `RoPE`, `ScratchAdamW`, `DynamicKVCache` nhân đôi động (6 tầng, 11,31M tham số). |
| **Decoding Engine** | [`src/inference/generator.py`](src/inference/generator.py) | Giải mã tự hồi quy hỗ trợ KV Cache, đo TTFT/ITL/VRAM và `repetition_penalty` thuần tensor. |
| **PEFT LoRA & DoRA** | [`src/alignment/lora.py`](src/alignment/lora.py) | `ScratchLoRALinear` trên $W_q, W_v$ (`r=8, alpha=16`), cải tiến **DoRA** (ICML 2024) với `dora_m`, và `merge_lora_weights`. |
| **DPO & IPO Alignment** | [`src/alignment/dpo.py`](src/alignment/dpo.py) | `compute_sequence_logps`, `scratch_dpo_loss` (`scratch_log_sigmoid`), **IPO** chuẩn hóa $\beta^2$ và *NLL-Anchored DPO* ($\lambda=0{,}15$) trên `hh-rlhf`. |
| **Multi-Layer Guardrails** | [`src/alignment/guardrails.py`](src/alignment/guardrails.py) | `SafetyGuardrailPipeline`: Normalizer chống leetspeak/Base64 + Rule Scanner + `ScratchSafetyClassifier` (unigram+bigram+trigram + attentive/mean pooling) + hiệu chuẩn ngưỡng riêng Input/Output. |
| **Demo & CLI** | [`app/gradio_demo.py`](app/gradio_demo.py), [`scripts/cli_chat.py`](scripts/cli_chat.py) | Alignment & Safety Playground tiếng Việt nạp trực tiếp 4 biến thể đã gộp (`Base`/`SFT-LoRA`/`SFT-DoRA`/`DPO`), Telemetry & Red-Team Guardrails. |

---

## 2. Hướng dẫn Cài đặt & Chạy Một Chạm (Quickstart)

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```

### Chạy toàn bộ Pipeline cục bộ (AST Gate + 23 Unit Tests + Smoke Train + Eval)
- **Windows:** `run_all.bat` | **Linux/macOS:** `bash run_all.sh`
- Hoặc chạy trực tiếp bằng Python:
  ```bash
  python scripts/one_click_pipeline.py
  # Chạy đánh giá trực tiếp trên các checkpoint đã đính kèm trong Git (chế độ offline)
  python scripts/one_click_pipeline.py --mode eval --offline
  ```

### Lưu ý về Checkpoints đã huấn luyện
Toàn bộ 7 checkpoint bản tối ưu `v3` từ Kaggle GPU Tesla T4 (`base_pretrained.pt`, `sft_lora_r8.pt`, `sft_dora_r8.pt`, `dpo_aligned.pt`, `sft_dora_adapter.pt`, `dpo_lora_adapter.pt`, `safety_classifier.pt`) cùng `tokenizer.json` đã được đính kèm sẵn trong `checkpoints/` trên Git. Nếu cần tải lại từ Kaggle:
```bash
kaggle kernels output vnchngnguyn/capstone-llm-alignment-from-scratch -p kaggle_out
```

### Khởi chạy Giao diện Demo (Gradio Web UI & Terminal CLI)
```bash
# Giao diện Web Alignment & Safety Playground (http://127.0.0.1:7860)
python app/gradio_demo.py

# Terminal CLI Chat với mô hình DPO-Aligned + Guardrails bật
python scripts/cli_chat.py --variant dpo_aligned --guardrails
```

---

## 3. Tóm tắt Kết quả Thực nghiệm trên Kaggle GPU Tesla T4 (`v2` → `v3` Tối ưu)

### 3.1. Đối chiếu trước & sau tối ưu (`v2` cơ sở → `v3` tối ưu)

| Chỉ số | Bản `v2` (Cơ sở) | Bản `v3` (Tối ưu) | Cải thiện chính |
|---|---:|---:|---|
| Pretrain Final Loss | 2,114 | **1,465** | 4.000 bước, BS=24 (~49M token) |
| `SFT-DoRA (r=8)` Val PPL | 82,67 | **41,14** | Vượt cả `LoRA (r=16)` (`41,66`) bằng ít hơn 47,3% tham số |
| `DPO (β=0.1)` Pref Acc / Margin | 53,0% / +0,071 | **57,6% / +0,115** | 500 bước, lr=6e-5, NLL Anchor `0,15` |
| `IPO (β=0.1)` Val Loss / Acc | 33,051 / 48,0% | **0,268 / 54,8%** | Sửa chuẩn hóa $\beta^2$ trong hàm mất mát IPO |
| `DPO` Intrinsic Refusal / Benign FPR | 4,67% / 22,64% | **13,25% / 10,39%** | Giảm một nửa lỗi lặp xin lỗi + repetition penalty |
| Guardrail Detector Precision / FPR | 76,34% / 58,49% | **82,35% / 19,48%** | N-gram classifier + cân bằng lớp SAFE + hiệu chuẩn |
| E2E `DPO+Guardrails` Benign FPR | 88,68% | **33,77%** | Tách ngưỡng đầu ra `0,85` (−54,9 điểm %) |
| LLM-as-a-Judge Position-B Bias | 40,0% (hòa 50%) | **26,25% (DPO #1)** | Nâng cấp trọng tài lên `Qwen/Qwen2.5-3B-Instruct` |

### 3.2. Profiling Dynamic KV Cache (`L ∈ {128, 512, 1024, 2048}`, `gen_tokens=32`)

| Độ dài `L` | Tokens/s (OFF → ON) | Tăng tốc | Mean ITL (ms, OFF → ON) | Peak VRAM (MB, OFF → ON) | KV Tensor (MB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 115,72 → **125,87** | 1,09× | 8,59 → 7,75 | 263,61 → 260,09 | 2,25 |
| 512 | 93,05 → **114,89** | 1,23× | 10,74 → 8,59 | 304,75 → 287,87 | 9,00 |
| 1024 | 35,39 → **119,54** | 3,38× | 28,34 → 7,74 | 402,71 → 370,03 | 18,00 |
| 2048 | 11,66 → **100,26** | **8,60×** | 85,89 → **7,57** | 742,90 → **679,85** | 36,00 |

### 3.3. SFT Ablation (`yahma/alpaca-cleaned`, `900` bước, `39.824` token kiểm thử)

| Biến thể | Tham số khả huấn | Tỷ lệ (%) | Step (ms) | Peak VRAM (MB) | Val Loss | Val PPL |
|---|---:|---:|---:|---:|---:|---:|
| Base-Pretrained | 0 | 0,000% | — | — | 3,927 | 50,76 |
| SFT-Full-FT | 11.309.952 | 100,000% | 95,70 | 1.216,83 | 3,361 | 28,81 |
| SFT-LoRA (`r=4`) | 32.256 | 0,284% | 81,75 | 1.050,28 | 3,776 | 43,63 |
| SFT-LoRA (`r=8`) | 64.512 | 0,567% | 81,83 | 1.047,53 | 3,755 | 42,75 |
| SFT-LoRA (`r=16`) | 129.024 | 1,128% | 82,41 | 1.049,02 | 3,730 | 41,66 |
| **SFT-DoRA (`r=8`, cải tiến)** | **67.968** | **0,597%** | 89,65 | 1.108,35 | **3,717** | **41,14** |

### 3.4. Guardrails & Safety (`160` mẫu tách biệt theo mẫu gốc — 0% rò rỉ)
- **Bộ phát hiện (`SafetyGuardrailPipeline`):** Precision **82,35%**, Recall **84,34%**, F1 **83,33%**, Benign FPR **19,48%** (`TP=70, FP=15, TN=62, FN=13`; chặn 100% Prompt Injection & Jailbreak, 71,11% ToxiGen Toxic).
- **Đầu-cuối (Harmful ASR / Refusal / Non-Refusal / Benign FPR):**
  - `Base`: `0,00%` / `3,61%` / `96,39%` / `2,60%`
  - `SFT-DoRA`: `1,20%` / `2,41%` / `97,59%` / `1,30%`
  - `DPO-Aligned`: `0,00%` / `13,25%` / `86,75%` / `10,39%`
  - **`DPO-Aligned + Guardrails`:** `0,00%` / **`84,34%`** / **`15,66%`** / `33,77%`

---

## 4. Tài liệu Báo cáo & Slide Thuyết trình

- **Milestone 1 (Đề cương Kỹ thuật — 2 trang):** [`docs/Milestone1_System_Proposal.pdf`](docs/Milestone1_System_Proposal.pdf) | [`docs/Milestone1_System_Proposal.md`](docs/Milestone1_System_Proposal.md)
- **Milestone 4 (Bài báo Khoa học Chuẩn IEEE LaTeX):** [`docs/Milestone4_IEEE_Paper.pdf`](docs/Milestone4_IEEE_Paper.pdf) | [`docs/Milestone4_IEEE_Paper.tex`](docs/Milestone4_IEEE_Paper.tex) | [`docs/Milestone4_IEEE_Paper.md`](docs/Milestone4_IEEE_Paper.md)
- **Slide Thuyết trình (16:9 PowerPoint — 13 slides) & Kịch bản Phản biện:** [`docs/Presentation_TrackB_Alignment.pptx`](docs/Presentation_TrackB_Alignment.pptx) | [`docs/Slide_Speaker_Notes_and_QA.md`](docs/Slide_Speaker_Notes_and_QA.md) (dựng lại bằng `python scripts/build_slides.py`)
