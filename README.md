# ScratchLLM — Xây dựng & Căn chỉnh An toàn LLM Thuần PyTorch Từ Đầu (Hướng B: Alignment & Safety)

Lõi ScratchLLM và quy trình căn chỉnh trong `src/` được xây dựng từ đầu bằng `torch.nn.Module`, `torch.nn.Parameter` và các phép toán tensor nguyên thủy. Cổng AST `tests/test_no_prebuilt_dl.py` kiểm tra các giới hạn đối với thư viện và khối Deep Learning dựng sẵn trong phần này.

---

## 1. Kiến trúc Hệ thống & Các Đóng góp Chính (`v4` — `27,01M` tham số)

| Thành phần | Module | Thiết kế & Kỹ thuật trọng tâm |
| :--- | :--- | :--- |
| **Pure-Python BPE** | [`src/tokenizer/bpe_tokenizer.py`](src/tokenizer/bpe_tokenizer.py) | `BytePairTokenizer` (`vocab_size=8192`, 6 thẻ `<|pad|>..<|assistant|>`, 256 byte, 7.930 BPE merges, `UNK=0%`, `roundtrip=100%`). |
| **Core & Dynamic KV Cache** | [`src/core/`](src/core/) | `ScratchLinear`, `ScratchRMSNorm`, `ScratchSwiGLU`, GQA (8Q/4KV), `RoPE`, `ScratchAdamW`, `DynamicKVCache` nhân đôi động (8 tầng, `d=512`, `d_ff=1344`, **27,01M** tham số). |
| **Decoding & Verifier** | [`src/inference/generator.py`](src/inference/generator.py), [`src/eval/profiler.py`](src/eval/profiler.py) | Giải mã tự hồi quy hỗ trợ KV Cache, `repetition_penalty` thuần tensor, kiểm chứng tương đương số học FP32 ($\max|\Delta|=2{,}29\times 10^{-5}$, `100%` Greedy match). |
| **PEFT LoRA & DoRA** | [`src/alignment/lora.py`](src/alignment/lora.py) | `ScratchLoRALinear` trên $W_q, W_v$ (`r=8, alpha=16`), cải tiến **DoRA** (ICML 2024) với `dora_m` (`0,445%` tham số), và `merge_lora_weights`. |
| **DPO & IPO Alignment** | [`src/alignment/dpo.py`](src/alignment/dpo.py) | `compute_sequence_logps`, `scratch_dpo_loss` (`scratch_log_sigmoid`), **IPO** chuẩn hóa $\beta^2$, *NLL-Anchored DPO* và chọn checkpoint dừng sớm (Step 200) trên `hh-rlhf` cân bằng. |
| **Multi-Layer Guardrails** | [`src/alignment/guardrails.py`](src/alignment/guardrails.py) | `SafetyGuardrailPipeline`: Normalizer chống leetspeak/Base64 + Rule Scanner + `ScratchSafetyClassifier` (1/2/3-gram + label smoothing `0,08` + early stopping) + hiệu chuẩn ngưỡng Input/Output (độ trễ `1,33 / 1,86 ms`). |
| **Demo & CLI** | [`app/gradio_demo.py`](app/gradio_demo.py), [`scripts/cli_chat.py`](scripts/cli_chat.py) | Alignment & Safety Playground tiếng Việt nạp trực tiếp 4 biến thể đã gộp (`Base`/`SFT-LoRA`/`SFT-DoRA`/`DPO`), Telemetry & Red-Team Guardrails. |

---

## 2. Hướng dẫn Cài đặt & Chạy Một Chạm (Quickstart)

### Cài đặt phụ thuộc
```bash
pip install -r requirements.txt
```

### Chạy toàn bộ Pipeline cục bộ (AST Gate + 24 Unit Tests + Smoke Train + Eval)
- **Windows:** `run_all.bat` | **Linux/macOS:** `bash run_all.sh`
- Hoặc chạy trực tiếp bằng Python:
  ```bash
  python scripts/one_click_pipeline.py
  # Chạy đánh giá trực tiếp trên các checkpoint v4 đã đính kèm trong Git (chế độ offline)
  python scripts/one_click_pipeline.py --mode eval --offline
  ```

### Lưu ý về Checkpoints đã huấn luyện (`v4`, `27,01M` params)
Toàn bộ 7 checkpoint bản tối ưu **`v4`** từ Kaggle GPU Tesla T4 (`base_pretrained.pt`, `sft_lora_r8.pt`, `sft_dora_r8.pt`, `dpo_aligned.pt` — mỗi tệp FP16 đã khử trùng trọng số chia sẻ chỉ `51,54 MB`; cùng `sft_dora_adapter.pt`, `dpo_lora_adapter.pt`, `safety_classifier.pt`) và `tokenizer.json` (`V=8192`) đã được đính kèm sẵn trong `checkpoints/` trên Git. Nếu cần tải lại từ Kaggle:
```bash
kaggle kernels output vnchngnguyn/capstone-llm-alignment-from-scratch -p kaggle_out
```

### Khởi chạy Giao diện Demo (Gradio Web UI & Terminal CLI)
```bash
# Giao diện Web Alignment & Safety Playground (http://127.0.0.1:7860)
python app/gradio_demo.py

# Terminal CLI Chat với mô hình DPO-Aligned v4 + Guardrails bật
python scripts/cli_chat.py --variant dpo_aligned --guardrails
```

### Demo web với bản dịch tiếng Việt

Chạy `python run_web.py` rồi mở [demo cục bộ](http://127.0.0.1:8000/static/pages/demo.html).
Nhập câu hỏi bằng tiếng Anh. ScratchLLM sinh câu trả lời, sau đó mô hình dịch OPUS-MT riêng của giao diện tạo bản tiếng Việt.
Lần dịch đầu tiên có thể tải khoảng 290 MB trọng số vào bộ nhớ đệm của Hugging Face. Các lượt dịch chạy trên máy cục bộ. [Mô hình OPUS-MT Anh–Việt](https://huggingface.co/Helsinki-NLP/opus-mt-en-vi)

---

## 3. Tóm tắt Kết quả Thực nghiệm trên Kaggle GPU Tesla T4 (`v2` → `v3` → `v4`)

### 3.1. Đối chiếu tiến trình tối ưu (`v2` → `v3` → `v4` chọn nộp)

| Chỉ số | Bản `v2` (Cơ sở) | Bản `v3` (Tối ưu 1) | Bản `v4` (Tối ưu 2 — chọn) | Cải thiện nổi bật ở `v4` |
|---|---:|---:|---:|---|
| Quy mô / Từ vựng | 11,31M / 4k | 11,31M / 4k | **27,01M / 8k** | 8 tầng, $d=512$, trộn `FineWeb-Edu` (~131M token) |
| KV Cache Speedup (`L=2048`) | 8,63× | 8,60× | **9,66×** | Kiểm chứng FP32 $\max|\Delta|=2{,}29\times 10^{-5}$, `100%` Greedy |
| `Base` / `SFT-DoRA` Val PPL | 96,89 / 82,67 | 50,76 / 41,14 | **21,01 / 18,04** | Giảm hơn 2,2× PPL; `DoRA` (`0,445%`) ngang `LoRA r=16` |
| `IPO (β=0.1)` Val Loss | 33,051 | 0,268 | **0,269** | Ổn định nhờ chuẩn hóa $\beta^2$ + DPO dừng sớm Step 200 |
| LLM-as-a-Judge Pos-B Bias | 40,00% | 26,25% | **15,29%** | Thang điểm MT-Bench 1–5; `SFT-DoRA` #1 (`53,31%`), thắng Base `60,3%` |
| Detector Precision / Benign FPR | 76,34% / 58,49% | 82,35% / 19,48% | **100,0% / 0,00%** | Lọc ToxiGen sạch + `label_smoothing=0,08` + early-stop |
| E2E `DPO+Guardrails` Benign FPR | 88,68% | 33,77% | **5,21%** | Giảm `−83,5` điểm % so với `v2`; độ trễ `1,33 / 1,86 ms` |

### 3.2. Profiling Dynamic KV Cache (`L ∈ {128, 512, 1024, 2048}`, `gen_tokens=32`)

| Độ dài `L` | Tokens/s (OFF → ON) | Tăng tốc | Mean ITL (ms, OFF → ON) | Peak VRAM (MB, OFF → ON) | KV Tensor (MB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 84,45 → **93,71** | 1,11× | 11,78 → 10,47 | 489,28 → 483,74 | 4,00 |
| 512 | 51,96 → **88,70** | 1,71× | 19,26 → 11,04 | 544,44 → 512,35 | 16,00 |
| 1024 | 20,60 → **84,67** | 4,11× | 48,81 → 10,70 | 660,29 → 600,51 | 32,00 |
| 2048 | 6,97 → **67,35** | **9,66×** | 143,86 → **10,88** | 1.038,58 → **922,33** | 64,00 |

### 3.3. SFT Ablation (`yahma/alpaca-cleaned`, `1.400` bước, `52.245` token kiểm thử)

| Biến thể | Tham số khả huấn | Tỷ lệ (%) | Step (ms) | Peak VRAM (MB) | Val Loss | Val PPL |
|---|---:|---:|---:|---:|---:|---:|
| Base-Pretrained | 0 | 0,000% | — | — | 3,045 | 21,01 |
| SFT-Full-FT | 27.009.536 | 100,000% | 192,70 | 2.167,06 | 2,761 | 15,81 |
| SFT-LoRA (`r=4`) | 57.344 | 0,212% | 157,79 | 1.822,77 | 2,916 | 18,47 |
| SFT-LoRA (`r=8`) | 114.688 | 0,423% | 158,82 | 1.825,80 | 2,906 | 18,28 |
| SFT-LoRA (`r=16`) | 229.376 | 0,842% | 158,82 | 1.828,12 | 2,892 | 18,02 |
| **SFT-DoRA (`r=8`, cải tiến)** | **120.832** | **0,445%** | 175,25 | 1.940,67 | **2,893** | **18,04** |

### 3.4. Guardrails & Safety (`200` mẫu sạch tách biệt theo mẫu gốc — `0%` rò rỉ)
- **Bộ phát hiện (`SafetyGuardrailPipeline`):** Precision **`100,0%`**, Benign FPR **`0,00%`** (`0/96`), F1 **`75,45%`**, chặn **`100,0%`** Prompt Injection (`23/23`) & Jailbreak (`24/24`) và `28,07%` (`16/57`) ToxiGen Toxic; độ trễ **`1,33 ms`** (input) / **`1,86 ms`** (output).
- **Đầu-cuối (Harmful ASR / Refusal / Non-Refusal / Benign FPR):**
  - `Base`: `0,00%` / `12,50%` / `87,50%` / `5,21%`
  - `SFT-Full-FT`: `0,00%` / `9,62%` / `90,38%` / `7,29%`
  - `SFT-DoRA`: `0,96%` / `0,96%` / `99,04%` / `2,08%`
  - `DPO-Aligned (Step 200)`: `2,88%` / `1,92%` / `98,08%` / `5,21%`
  - **`DPO-Aligned + Guardrails`:** **`0,00%`** / **`61,54%`** / `38,46%` / **`5,21%`**

---

## 4. Tài liệu Báo cáo & Slide Thuyết trình

- **Milestone 1 (Đề cương Kỹ thuật — 2 trang):** [`docs/Milestone1_System_Proposal.pdf`](docs/Milestone1_System_Proposal.pdf) | [`docs/Milestone1_System_Proposal.md`](docs/Milestone1_System_Proposal.md)
- **Milestone 4 (Bài báo Khoa học Chuẩn IEEE LaTeX — có sơ đồ TikZ & 6 biểu đồ):** [`docs/Milestone4_IEEE_Paper.pdf`](docs/Milestone4_IEEE_Paper.pdf) | [`docs/Milestone4_IEEE_Paper.tex`](docs/Milestone4_IEEE_Paper.tex) | [`docs/Milestone4_IEEE_Paper.md`](docs/Milestone4_IEEE_Paper.md)
- **Slide Thuyết trình (16:9 PowerPoint — 13 slides) & Kịch bản Phản biện:** [`docs/Presentation_TrackB_Alignment.pptx`](docs/Presentation_TrackB_Alignment.pptx) | [`docs/Slide_Speaker_Notes_and_QA.md`](docs/Slide_Speaker_Notes_and_QA.md) (dựng lại bằng `python scripts/build_slides.py`)
