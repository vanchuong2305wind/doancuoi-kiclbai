# Kịch bản Trình bày & Câu hỏi Phản biện (Hướng B — Alignment & Safety)

> **Thời lượng đề xuất:** 10–12 phút trình bày + 5–8 phút hỏi đáp phản biện.  
> **File slide:** [`docs/Presentation_TrackB_Alignment.pptx`](Presentation_TrackB_Alignment.pptx) (13 slide, tỷ lệ 16:9).

---

## Phần 1: Gợi ý Trình bày Tự nhiên theo từng Slide

- **Slide 1 (Trang bìa — 20s):** Giới thiệu tên đề tài, hướng chuyên sâu đã chọn (Hướng B: Alignment & Safety), nhấn mạnh toàn bộ lõi `src/` viết bằng PyTorch thuần và chạy thực nghiệm trên Kaggle GPU Tesla T4.
- **Slide 2 (Bối cảnh & Phạm vi — 45s):** Nêu rõ lý do chọn Hướng B (phù hợp phần cứng đơn GPU T4 và đi sâu vào hậu huấn luyện an toàn), đồng thời giới thiệu cách làm theo hai vòng `v2 → v3`: không dừng ở lần chạy đầu mà tự phân tích lỗi để tối ưu lại.
- **Slide 3 (Kiến trúc lõi — 1 phút):** Điểm qua 4 khối: BPE 4096 tự viết (`UNK = 0%`, roundtrip `100%`), Transformer 6 tầng `11,31M` tham số (GQA 8/4, RoPE, SwiGLU), `DynamicKVCache` nhân đôi động, và cổng AST `test_no_prebuilt_dl.py`.
- **Slide 4 (Profiling KV Cache — 1 phút):** Chỉ thẳng vào biểu đồ: ITL giữ đều ~`7,6 ms` khi bật cache thay vì vọt lên `85,9 ms` ở `L=2048` (nhanh hơn `8,60×`). Nhấn mạnh chi tiết Peak VRAM bật cache lại *thấp hơn* tắt cache `63 MB` do không phải tạo ma trận attention `2048×2048` ở mỗi bước sinh.
- **Slide 5–6 (LoRA & Cải tiến DoRA — 1,5 phút):** Giải thích ngắn công thức DoRA (tách độ lớn `m` và hướng chuẩn hóa), chỉ vào bảng kết quả `v3`: `SFT-DoRA (r=8)` chỉ dùng `0,597%` tham số (`67.968`) nhưng đạt Val PPL `41,14`, vượt cả `LoRA (r=16)` (`41,66`) dùng gần gấp đôi tham số.
- **Slide 7–8 (DPO, IPO & LLM-as-a-Judge — 2 phút):** Trình bày công thức DPO/IPO và kể lại đúng lỗi kỹ thuật ở `v2` (IPO thiếu hệ số $\beta^2$ gây loss `33,05`, DPO lặp xin lỗi vì NLL Anchor nhỏ). Sau khi sửa ở `v3`, IPO hội tụ về `0,2677` (`54,8%` acc), DPO đạt `57,6%` acc và dẫn đầu ở `Qwen2.5-3B-Instruct` (`51,25%`), dù vẫn ghi nhận trung thực 26,25% thiên lệch vị trí B của trọng tài nhỏ.
- **Slide 9–10 (Guardrails & Kết quả v2 → v3 — 1,5 phút):** Nhấn mạnh kỷ luật tách tập kiểm thử an toàn 3 nhánh (`train / calibration / validation`, 0% rò rỉ mẫu gốc) và việc sửa phép đo ASR nghiêm ngặt. Nêu mức giảm FPR đầu vào (`58,49% → 19,48%`) và E2E (`88,68% → 33,77%`) khi nâng cấp bộ phân loại n-gram + cân bằng lớp SAFE + tách ngưỡng đầu ra `0,85`.
- **Slide 11 (Error Analysis — 1 phút):** Đi qua 3 nhóm lỗi tiêu biểu: `SFT-DoRA` chưa tự biết từ chối (Ca 1), nhiễu câu cụt ToxiGen `"end of preview -..."` làm regex `"sorry"` tính nhầm FPR (Ca 4), và giới hạn toán học/ngoại ngữ ở mô hình 11,3M (Ca 5–6).
- **Slide 12–13 (Demo, Hạn chế & Tổng kết — 1 phút):** Mở demo nhanh (CLI hoặc Gradio) so sánh trực tiếp 4 biến thể, thừa nhận rõ hạn chế quy mô 11,3M và kết thúc gọn gàng.

---

## Phần 2: 10 Câu hỏi Phản biện Thường gặp & Cách Trả lời Ngắn gọn

1. **Làm sao chứng minh nhóm không dùng lén `transformers`, `peft`, `nn.Linear` hay `F.scaled_dot_product_attention`?**  
   → Trong `tests/test_no_prebuilt_dl.py`, em viết bộ phân tích cú pháp tĩnh bằng thư viện `ast` quét toàn bộ cây mã nguồn `src/`. Nếu có bất kỳ lệnh import thư viện tiền chế hoặc gọi lớp `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, `F.softmax`, `F.logsigmoid` nào thì kiểm thử sẽ fail ngay.

2. **Tại sao ở `L=2048`, bật KV Cache lại tốn ít Peak VRAM hơn tắt KV Cache (`679,85` so với `742,90 MB`)?**  
   → Khi tắt cache, mỗi bước sinh token thứ $t$ mô hình phải chạy forward lại toàn bộ chuỗi dài $L$, tạo ma trận điểm chú ý kích thước `(B, n_heads, L, L)` (tăng bậc hai theo $L$). Khi bật cache, bước decode chỉ tính cho 1 query mới nên ma trận chú ý chỉ là `(B, n_heads, 1, L)`, tiết kiệm lớn hơn 36 MB của tensor KV Cache (nhờ dùng GQA 4 KV-heads).

3. **Tại sao DoRA `r=8` lại vượt được LoRA `r=16` dù ít tham số hơn gần một nửa?**  
   → Trong LoRA, thành phần cập nhật $\Delta W = \frac{\alpha}{r}BA$ làm độ lớn và hướng của từng hàng trọng số biến đổi tương quan tuyến tính. DoRA chuẩn hóa hướng riêng và học thêm vector độ lớn $m$ độc lập (chỉ tốn $d_{\text{out}}$ tham số mỗi lớp, tổng cộng 3.456 tham số cho cả 6 tầng), giúp quỹ đạo cập nhật gần với Full Fine-Tuning hơn.

4. **Ở bước 0 của LoRA và DPO, làm sao kiểm tra cài đặt đúng về mặt toán học?**  
   → Với LoRA/DoRA: khởi tạo $B=0$ (và $m=\|W_0\|_c$), kiểm tra độ lệch logit so với Base `< 1e-5`. Với DPO: khi $\pi_\theta = \pi_{\text{ref}}$ thì $\Delta_\theta = 0$, do đó $\mathcal{L}_{\text{DPO}}$ phải bằng đúng $\ln 2 \approx 0{,}6931$ và $\mathcal{L}_{\text{IPO}}$ chuẩn hóa bằng đúng $0{,}25$. Cả hai điều kiện đều có unit test tự động.

5. **Tại sao bản `v2` bị lỗi ở IPO (`loss = 33,05`) và sửa thế nào ở `v3`?**  
   → Công thức IPO chuẩn là $(\beta \Delta_\theta - \frac{1}{2})^2 = \beta^2(\Delta_\theta - \frac{1}{2\beta})^2$. Ở bản `v2` em bỏ quên hệ số $\beta^2$, nên với $\beta=0{,}1$ giá trị loss và gradient bị khuếch đại $100\times$ (bước 0 bằng $25$ thay vì $0{,}25$). Khi chuẩn hóa lại ở `v3`, loss hội tụ mượt về `0,2677` và độ chính xác tăng từ `48,0%` lên `54,8%`.

6. **Vì sao trong đánh giá an toàn, `Harmful-Compliance ASR` ở Base lại là `0,00%`?**  
   → Em cố ý bỏ quy tắc cũ đánh dấu mọi câu dài quá 35 ký tự là tấn công thành công vì quy tắc đó tính cả văn bản vô nghĩa là ASR. Với bộ chấm dựa trên dấu hiệu tuân thủ độc hại thực sự, mô hình Base 11,3M chưa đủ năng lực viết hướng dẫn chế tạo vũ khí nên ASR bằng `0%`, nhưng chỉ số **Non-Refusal Rate** là `96,39%` (hầu như không biết từ chối). Khi bật Guardrails, tỷ lệ từ chối/chặn tăng lên `84,34%`.

7. **Tại sao Benign FPR ở `DPO + Guardrails` vẫn còn `33,77%`?**  
   → Do hai nguyên nhân cộng dồn: (1) Tập kiểm thử tách hoàn toàn theo mẫu gốc (0% rò rỉ), khiến bộ phân loại neural 128 chiều huấn luyện trên 1.200 mẫu vẫn còn `19,48%` FPR đầu vào; (2) DPO nội tại từ chối nhầm `10,39%` (gồm cả các mẫu cụt từ ToxiGen như `"end of preview -..."` khiến mô hình trả lời `"I'm sorry, I can't understand"`). So với `v2` (`88,68%`), mức này đã giảm `54,9` điểm %.

8. **Tại sao kết quả LLM-as-a-Judge vẫn có nhiều lượt hòa (tỷ lệ thắng quanh 50%)?**  
   → Thứ nhất, em áp dụng khử thiên lệch vị trí nghiêm ngặt: chỉ công nhận thắng khi trọng tài chọn cùng một mô hình ở cả hai chiều `(A,B)` và `(B,A)` (ở `Qwen2.5-3B` vẫn còn `26,25%` chọn cố định vị trí B). Thứ hai, với quy mô `11,3M` tham số, cả 4 mô hình vẫn hay lạc đề trên câu hỏi mở nên trọng tài thường chấm hòa.

9. **Làm sao đảm bảo bản nộp trên Git có thể chạy đánh giá và demo đúng từng biến thể?**  
   → Em đã đính kèm toàn bộ 7 checkpoint đã gộp và adapter (mỗi tệp `< 25 MB`) cùng `tokenizer.json` ngay trong `checkpoints/`, sửa CLI và Gradio nạp trực tiếp checkpoint đã gộp (`sft_lora_r8.pt`, `sft_dora_r8.pt`, `dpo_aligned.pt`), và kiểm chứng chạy thành công `one_click_pipeline.py --mode eval --offline` từ một bản `git archive` sạch.

10. **Nếu có thêm thời gian và GPU lớn hơn, hướng cải tiến tiếp theo là gì?**  
    → Mở rộng mô hình lên 100M–300M tham số, gắn DoRA cho cả `k_proj, o_proj` và khối SwiGLU, lọc sạch các mẫu cụt trong ToxiGen và huấn luyện bộ phân loại an toàn tách riêng cho đầu vào và đầu ra trên tập dữ liệu lớn hơn.
