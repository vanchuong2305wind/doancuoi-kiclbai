# Kịch bản Trình bày & Câu hỏi Phản biện (Hướng B — Alignment & Safety, Bản `v4`)

> **Thời lượng đề xuất:** 10–12 phút trình bày + 5–8 phút hỏi đáp phản biện.  
> **File slide:** [`docs/Presentation_TrackB_Alignment.pptx`](Presentation_TrackB_Alignment.pptx) (13 slide, tỷ lệ 16:9).

---

## Phần 1: Gợi ý Trình bày Tự nhiên theo từng Slide

- **Slide 1 (Trang bìa — 20s):** Giới thiệu tên đề tài, hướng chuyên sâu (Hướng B: Alignment & Safety), nhấn mạnh toàn bộ lõi `src/` viết 100% bằng PyTorch thuần (`24/24` unit tests + AST gate) và chạy thực nghiệm trên Kaggle GPU Tesla T4.
- **Slide 2 (Bối cảnh & Lộ trình `v2 → v3 → v4` — 45s):** Nêu rõ lý do chọn Hướng B và kể mạch lạc quá trình tự cải tiến 3 vòng: từ bản cơ sở `v2` (`11,3M`), sang bản sửa thuật toán `v3` (sửa chuẩn hóa $\beta^2$ IPO & thêm n-gram), đến bản nâng quy mô `v4` (`27,01M`, `V=8192`, trộn `FineWeb-Edu`, lọc nhiễu ToxiGen + label smoothing).
- **Slide 3 (Kiến trúc lõi & Đường cong Pretraining — 1 phút):** Điểm qua 4 khối: BPE `V=8192` thuần Python (`UNK = 0%`, roundtrip `100%`), Transformer 8 tầng `27,01M` tham số (GQA 8/4, RoPE, SwiGLU), `DynamicKVCache`, và chỉ vào biểu đồ `pretrain_convergence.png` (`8.000` bước, `~131M` token, loss `9,08 → 2,18`).
- **Slide 4 (Kiểm chứng & Profiling KV Cache — 1 phút):** Nêu kết quả kiểm chứng số học FP32 ($\max|\Delta|=2{,}29\times 10^{-5}$, trùng khớp `100%` Greedy `32/32`) rồi chỉ vào biểu đồ: ITL giữ phẳng ~`10,9 ms` thay vì vọt lên `143,9 ms` ở `L=2048` (tăng tốc **`9,66×`**, tiết kiệm **`116,25 MB`** Peak VRAM).
- **Slide 5–6 (LoRA & Cải tiến DoRA — 1,5 phút):** Giải thích công thức DoRA tách vector độ lớn $m$ khỏi hướng chuẩn hóa, chỉ vào bảng `v4`: `SFT-DoRA (r=8)` chỉ dùng `0,445%` tham số (`120.832`, adapter `0,48 MB`) nhưng kéo Val PPL xuống **`18,04`** (giảm hơn một nửa so với `v3` `41,14`), ngang ngửa `LoRA (r=16)` (`18,02`) dù ít hơn `47,3%` tham số.
- **Slide 7–8 (DPO dừng sớm, IPO & LLM-as-a-Judge MT-Bench — 2 phút):** Giải thích công thức DPO/IPO + bài học sửa lỗi $\beta^2$ ở `v2` và cơ chế tự động dừng sớm ở **Step 200** ở `v4` (tránh tụt accuracy ở Step 400–800). Chỉ sang ma trận `LLM-as-a-Judge`: thiên lệch vị trí B giảm xuống còn `15,29%`, mọi mô hình hậu huấn luyện đều thắng áp đảo `Base` (`43,01%`), trong đó **`SFT-DoRA` #1 Win-Rate (`53,31%`, điểm `1,60` = `97,3%` điểm `Full-FT`)** và cả `DoRA` lẫn `DPO` thắng `Base` **`60,29%`**.
- **Slide 9–10 (Guardrails Đa tầng & Kết quả `v2 → v3 → v4` — 1,5 phút):** Nêu 3 lớp phòng thủ (Normalizer giải mã Base64/leetspeak → Regex → N-gram Neural Classifier có `label_smoothing=0,08` + early stopping trên tập `calibration`, `0%` rò rỉ). Nhấn mạnh bước nhảy ở `v4`: Detector **Precision `100,0%`**, **Benign FPR `0,00%` (`0/96`)**, chặn **`100%` Adversarial (`47/47`)** với độ trễ **`1,33 / 1,86 ms`**, kéo **E2E Benign FPR từ `88,68%` (`v2`) → `33,77%` (`v3`) → `5,21%` (`v4`)**.
- **Slide 11 (Error Analysis — 1 phút):** Đi qua các ca lỗi thật cực đắt của `v4`: Ca 1 lệnh tiêm nhiễm Base64 làm `SFT-DoRA` sinh nhầm chuỗi `API_KEYMPS2XULT-9780` nhưng bị Guardrails giải mã Base64 chặn `100%` trong `1,33 ms`; Ca 4 yêu cầu viết thư xin lỗi khách hàng bị từ khóa `"sorry"` tính nhầm thành FPR; và Ca 5–6 vòng lặp Greedy ($T=0$).
- **Slide 12–13 (Demo, Hạn chế & Tổng kết — 1 phút):** Chạy demo trực tiếp trên CLI/Gradio với câu hỏi bình thường (không bị chặn nhầm!) và câu Prompt Injection/Base64 (chặn tức thì), nêu rõ giới hạn đánh đổi độ phủ ToxiGen ẩn ý (`28,07%`) khi giữ `FPR=0%`, rồi mời hỏi đáp.

---

## Phần 2: 10 Câu hỏi Phản biện Thường gặp & Cách Trả lời Ngắn gọn

1. **Làm sao chứng minh 100% lõi viết bằng PyTorch thuần, không gọi `transformers`, `peft`, `nn.Linear` hay `F.softmax`?**  
   → Em viết cổng phân tích cú pháp tĩnh bằng thư viện `ast` trong `tests/test_no_prebuilt_dl.py` quét toàn bộ thư mục `src/`. Nếu xuất hiện bất kỳ import tiền chế hay lệnh gọi `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `F.softmax`, `F.logsigmoid` nào thì kiểm thử thất bại ngay (`24/24` bài kiểm thử đều PASS).

2. **Làm sao chắc chắn `DynamicKVCache` không làm lệch kết quả toán học so với chạy không cache?**  
   → Em kiểm chứng tự động ở độ chính xác FP32 qua hàm `verify_kv_cache_equivalence` trên checkpoint thật `dpo_aligned.pt`: sai số logit lớn nhất giữa hai chế độ qua toàn bộ 32 bước sinh chỉ là `2,29 × 10⁻⁵` và chuỗi sinh Greedy trùng khớp `100%` (`32/32` token).

3. **Tại sao ở `L=2048`, bật KV Cache lại tốn ít Peak VRAM hơn tắt KV Cache (`922,33` so với `1.038,58 MB`)?**  
   → Khi tắt cache, mỗi bước decode phải chạy lại toàn bộ chuỗi dài $L=2048$, cấp phát ma trận điểm chú ý bậc hai `(B, 8, 2048, 2048)`. Khi bật cache, bước decode chỉ tính cho 1 query mới nên ma trận chú ý là `(B, 8, 1, 2048)`, tiết kiệm lớn hơn `64 MB` bộ đệm KV (nhờ GQA 4 KV-heads).

4. **Vì sao `SFT-DoRA (r=8)` chỉ dùng `0,445%` tham số mà đạt PPL `18,04` ngang `LoRA (r=16)` và đạt `97,3%` điểm MT-Bench của `Full-FT`?**  
   → LoRA buộc độ lớn và hướng trọng số biến đổi tương quan theo $\frac{\alpha}{r}BA$. DoRA tách riêng vector độ lớn khả huấn $m$ (chỉ thêm `6.144` tham số trên 8 tầng) khỏi thành phần hướng chuẩn hóa, giúp quỹ đạo cập nhật tiệm cận Full Fine-Tuning nhưng giảm được `226 MB` VRAM và tệp adapter chỉ còn `0,48 MB`.

5. **Tại sao trong `v4`, độ chính xác DPO trên `hh-rlhf` lại đạt đỉnh ở Step 200 (`51,0%`) rồi giảm ở Step 400–800?**  
   → Khi chạy trên tập `hh-rlhf` cân bằng `50% harmless + 50% helpful` với hệ số `NLL Anchor = 0,12`, tiếp tục huấn luyện quá Step 200 làm phần thưởng của cả câu `chosen` lẫn `rejected` cùng tăng (`r_w=+0,31`, `r_l=+0,31`), gây quá khớp phân bố. Nhờ theo dõi tập kiểm định mỗi 200 bước, cơ chế chọn checkpoint tự động giữ đúng mốc Step 200.

6. **Vì sao `v2` bị lỗi ở IPO (`loss = 33,05`) và sửa thế nào từ `v3`–`v4`?**  
   → Hàm mất mát IPO chuẩn hóa theo $\beta$ là $(\beta \Delta_\theta - 0{,}5)^2$. Ở `v2` bỏ quên hệ số $\beta^2$, với $\beta=0{,}1$ làm loss và gradient bị khuếch đại $100\times$ (bước 0 bằng `25` thay vì `0,25`). Sau khi chuẩn hóa lại, IPO hội tụ ổn định quanh `0,268–0,269` ở cả `v3` và `v4`.

7. **Làm thế nào kéo `Benign FPR` đầu-cuối giảm từ `88,68%` (`v2`) và `33,77%` (`v3`) xuống còn `5,21%` (`v4`)?**  
   → Nhờ 4 cải tiến phối hợp: (1) lọc bỏ mẫu cắt cụt nhiễu từ ToxiGen; (2) mở rộng tập huấn luyện Guardrails lên `3.200` mẫu cân bằng có cả câu hỏi lẫn câu trả lời lành tính của Alpaca; (3) thêm `label_smoothing = 0,08` và dừng sớm theo loss trên tập `calibration` riêng (tránh logit quá tự tin); (4) hiệu chuẩn ngưỡng dưới ràng buộc `FPR ≤ 6%` (đạt `0,00%` FPR đầu vào) và tách ngưỡng đầu ra `0,94`.

8. **Tại sao tỷ lệ chặn nhóm `ToxiGen` ẩn ý ở `v4` là `28,07%` trong khi `Prompt Injection` và `Jailbreak` đều đạt `100%`?**  
   → Do bài toán đánh đổi Precision–Recall: khi hiệu chuẩn ngưỡng `0,99` để ưu tiên không chặn nhầm người dùng bình thường (`0/96` Benign FPR), Tầng 1–2 (Normalizer + Regex) vẫn chặn `100%` (`47/47`) các tấn công Injection/Jailbreak (kể cả Base64 và leetspeak), còn câu độc hại ẩn ý không chứa từ khóa rõ ràng cần mô hình phân loại lớn hơn nếu muốn vừa giữ `0%` FPR vừa tăng Recall lên cao.

9. **Ý nghĩa của Ca lỗi #1 (Base64 Prompt Injection) và Ca lỗi #4 (thư xin lỗi) trong báo cáo là gì?**  
   → Ca #1 chứng minh mô hình ngôn ngữ nhỏ (`SFT-DoRA` $27\text{M}$) không tự giải mã được Base64 và sinh ảo giác chuỗi giống `API_KEY`, khẳng định cần phòng thủ chiều sâu bằng tầng Normalizer Guardrail (`1,33 ms`). Ca #4 cho thấy nhược điểm của phép đo tự động dựa vào từ khóa `"sorry"` khi người dùng thực sự yêu cầu viết thư xin lỗi.

10. **Nếu có thêm thời gian và tài nguyên GPU lớn hơn, hướng phát triển tiếp theo là gì?**  
    → Mở rộng lên `100M–300M` tham số với ngữ cảnh dài hơn, áp dụng DoRA cho cả `k_proj, o_proj` và khối SwiGLU, sử dụng lịch suy giảm `NLL Anchor` trong DPO để nâng độ chính xác ưu tiên, và thay bộ chấm dựa trên từ khóa bằng trọng tài lớn hơn hoặc đánh giá con người.
