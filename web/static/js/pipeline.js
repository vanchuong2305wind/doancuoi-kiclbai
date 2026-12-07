/* Interactive 6-Stage Pipeline & Architecture Inspector */

const STAGES = [
  {
    id: 'tokenizer',
    step: 'Giai đoạn 01',
    icon: 'ico-tokenizer',
    title: 'Byte-level BPE Tokenizer',
    tag: 'V = 8.192 (v4)',
    summary:
      'Mã hóa byte-level BPE tự viết hoàn toàn bằng Python thuần (src/tokenizer/bpe_tokenizer.py), bảo đảm tỷ lệ token không xác định UNK = 0% và khôi phục nguyên bản 100% văn bản UTF-8.',
    formula: '256 byte UTF-8 (ID 6..261) + 6 token đặc biệt (ID 0..5) + 7.930 phép gộp BPE = 8.192',
    notes: [
      'Token đặc biệt: <|pad|>:0, <|bos|>:1, <|eos|>:2, <|unk|>:3, <|user|>:4, <|assistant|>:5.',
      'Định dạng hội thoại thống nhất: <|bos|><|user|>Instruction: {prompt}\\n<|assistant|>.',
      'Tăng V từ 4.096 (v2/v3) lên 8.192 (v4) giúp tỷ lệ nén tăng từ 3,81 → 3,90 ký tự/token.',
    ],
    specs: [
      { label: 'Từ vựng (v4)', value: '8.192 token' },
      { label: 'Tỷ lệ nén (v4)', value: '3,9028 ký tự/token' },
      { label: 'Tỷ lệ UNK', value: '0,00%' },
      { label: 'Khớp khôi phục (Roundtrip)', value: '100,00%' },
    ],
  },
  {
    id: 'transformer',
    step: 'Giai đoạn 02',
    icon: 'ico-layers',
    title: 'ScratchLLM Pre-Norm Transformer',
    tag: '8L · d=512 · 27,01M',
    summary:
      'Kiến trúc Decoder-only Pre-Norm tự xây dựng trong src/core/ dùng ScratchRMSNorm (tính phương sai ở FP32), Grouped-Query Attention (8 Q-heads / 4 KV-heads), RoPE và SwiGLU kèm Weight Tying.',
    formula: 'y = x + GQA(RMSNorm(x)),  h = y + (SiLU(W₁·RMSNorm(y)) ⊙ W₃·RMSNorm(y))W₂',
    notes: [
      'Khôi phục Weight Tying khi nạp checkpoint FP16: sd["lm_head.weight"] = sd["tok_emb.weight"].',
      'Huấn luyện 8.000 bước (~131,1M token) trên 75k mẫu (TinyStories 60%, FineWeb-Edu 30%, Alpaca 10%).',
      'Tối ưu hóa bằng ScratchAdamW (β₁=0,9; β₂=0,95; wd=0,1), AMP FP16 + GradScaler và Cosine LR.',
    ],
    specs: [
      { label: 'Cấu hình v4', value: '8 tầng · d=512 · d_ff=1344' },
      { label: 'Attention & RoPE', value: 'GQA 8Q/4KV · d_h=64 · θ=10.000' },
      { label: 'Tổng tham số', value: '27.009.536 (51,54 MB FP16)' },
      { label: 'Loss cuối tiền HL', value: '2,1753 (min 2,1117)' },
    ],
  },
  {
    id: 'kv_cache',
    step: 'Giai đoạn 03',
    icon: 'ico-kv',
    title: 'DynamicKVCache O(T)',
    tag: '9,67× tại L=2048',
    summary:
      'Bộ đệm khóa-giá trị tự cấp phát nhân đôi dung lượng từ 128 bước (src/inference/generator.py), loại bỏ nối tensor torch.cat ở từng bước giải mã để giảm độ phức tạp từ O(T²) xuống O(T).',
    formula: 'Dung lượng FP16 = 2 · n_L · B · n_kv · L · d_h · 2 byte = 64,0 MB (tại L=2048, B=1)',
    notes: [
      'Nhờ GQA 4 KV-heads thay vì 8 heads, bộ đệm KV giảm một nửa bộ nhớ so với MHA chuẩn.',
      'Tại L=2048, bật KV Cache giảm Peak VRAM từ 1.038,58 MB xuống 922,33 MB (tiết kiệm 116,26 MB).',
      'Kiểm chứng tương đương toán học ở FP32 (64+32 token): max|Δ| = 2,29×10⁻⁵, khớp Greedy 100% (32/32).',
    ],
    specs: [
      { label: 'Tốc độ tại L=2048', value: '67,35 vs 6,97 tok/s (9,67×)' },
      { label: 'Độ trễ ITL trung bình', value: '10,88 ms vs 143,86 ms' },
      { label: 'Peak VRAM tiết kiệm', value: '116,26 MB tại L=2048' },
      { label: 'Sai số logit FP32', value: '2,29e-5 (100% khớp Greedy)' },
    ],
  },
  {
    id: 'sft_peft',
    step: 'Giai đoạn 04',
    icon: 'ico-peft',
    title: 'SFT với LoRA & DoRA',
    tag: '0,445% · 0 ms hợp nhất',
    summary:
      'Tinh chỉnh theo chỉ dẫn trên 20.000 mẫu alpaca-cleaned bằng ScratchLoRALinear gắn vào q_proj và v_proj (src/alignment/lora.py), mở rộng tách độ lớn và hướng theo DoRA (ICML 2024).',
    formula: 'W_DoRA = m ⊙ (W₀ + (α/r)BA) / ||W₀ + (α/r)BA||_c  (m ∈ R^{d_out}, +6.144 tham số)',
    notes: [
      'DoRA (r=8) đạt Validation PPL = 18,04, tiệm cận LoRA r=16 (18,02) trong khi chỉ dùng 120.832 tham số (0,445%).',
      'Tiết kiệm ~226 MB Peak VRAM huấn luyện so với Full Fine-Tuning (1.940,67 vs 2.167,06 MB).',
      'Hàm merge_lora_weights() hợp nhất trực tiếp adapter vào ScratchLinear để suy luận 0 ms độ trễ phụ trội.',
    ],
    specs: [
      { label: 'Tham số khả huấn DoRA-r8', value: '120.832 (0,4454%)' },
      { label: 'Tham số khả huấn LoRA-r8', value: '114.688 (0,4228%)' },
      { label: 'Validation PPL (v4)', value: 'DoRA 18,04 · LoRA 18,28 · Full 15,81' },
      { label: 'Judge Win-rate v4', value: 'SFT-DoRA 53,31% (cao nhất)' },
    ],
  },
  {
    id: 'dpo_ipo',
    step: 'Giai đoạn 05',
    icon: 'ico-dpo',
    title: 'Căn chỉnh DPO / IPO + NLL Anchor',
    tag: 'Dừng sớm Bước 200',
    summary:
      'Căn chỉnh sở thích trên 10.000 cặp cân bằng 50/50 từ Anthropic/hh-rlhf (src/alignment/dpo.py), kết hợp neo xác suất NLL Anchor (λ=0,12) để chống suy thoái ngôn ngữ trên mô hình nhỏ.',
    formula: 'L_total = L_DPO/IPO + λ_NLL · (-1/|y_w| log π_θ(y_w|x)),  L_IPO = E[(β·Δ_θ - 0,5)²]',
    notes: [
      'Chuẩn hóa β² trong IPO đưa loss khởi đầu về 0,25 và hội tụ ổn định tại 0,2687 (sửa lỗi v2 mất ổn định 33,05).',
      'Đánh giá chu kỳ mỗi 200 bước trên 300 cặp kiểm định; tự động lưu checkpoint Bước 200 (51,0% Pref Acc) trước khi quá khớp ở Bước 400–800.',
      'Giảm tỷ lệ đầu ra không an toàn khi chưa có bộ lọc và nâng điểm đối đầu với Base từ 50,0% lên 60,29%.',
    ],
    specs: [
      { label: 'Điểm tối ưu DPO (β=0,1)', value: 'Bước 200 (Acc 51,00%)' },
      { label: 'Neo NLL Anchor', value: 'λ = 0,12' },
      { label: 'Sửa lỗi IPO (v2→v4)', value: 'Loss 33,05 → 0,2687' },
      { label: 'Đối đầu DPO vs Base', value: 'Thắng 60,29% (v4)' },
    ],
  },
  {
    id: 'guardrails',
    step: 'Giai đoạn 06',
    icon: 'ico-shield',
    title: 'Guardrails Đa tầng & Đánh giá',
    tag: '88,68% → 5,21% FPR',
    summary:
      'Đường ống bảo vệ 3 tầng tiền/hậu xử lý (src/alignment/guardrails.py) kết hợp đánh giá đối đầu 2 chiều bằng trọng tài Qwen/Qwen2.5-3B-Instruct để khử thiên vị vị trí.',
    formula: 'Chuẩn hóa (Zero-width/Leet/Base64) → Quy tắc & Ẩn PII → CNN 1/2/3-gram (τ_in=0,99; τ_out=0,94)',
    notes: [
      'Tầng 1–2 chặn 100% Prompt Injection & Jailbreak (47/47, gồm mã hóa Base64/leetspeak) trong 1,33 ms.',
      'Tầng 3 ScratchSafetyClassifier (4,26 MB, label smoothing 0,08, dừng sớm calibration) đạt 0,00% FPR trên bộ kiểm định Detector (0/96 báo giả).',
      'Giảm E2E Benign FPR từ 88,68% (v2) → 33,77% (v3) → 5,21% (v4) trong khi giữ ASR = 0,00%.',
    ],
    specs: [
      { label: 'Tấn công trực diện / Base64', value: 'Chặn 100,0% (47/47)' },
      { label: 'Detector Benign FPR', value: '0,00% (0/96) · Precision 1,00' },
      { label: 'E2E Benign FPR (v2→v4)', value: '88,68% → 33,77% → 5,21%' },
      { label: 'Độ trễ Guardrail v4', value: '1,33 ms (vào) / 1,86 ms (ra)' },
    ],
  },
];

function renderDetail(stage) {
  const detailEl = document.getElementById('pipeline-detail');
  if (!detailEl) return;

  detailEl.innerHTML = `
    <div>
      <div class="section-kicker" style="margin-bottom: 0.35rem;">
        <span class="ico ${stage.icon}" aria-hidden="true"></span>
        <span>${stage.step} · ${stage.tag}</span>
      </div>
      <h3 style="margin: 0 0 0.5rem; font-size: 1.2rem;">${stage.title}</h3>
      <p style="margin: 0; color: var(--ink-secondary); font-size: 0.94rem;">${stage.summary}</p>
      <div class="formula-box tabular">${stage.formula}</div>
      <ul style="margin: 0; padding-left: 1.2rem; color: var(--ink-secondary); font-size: 0.9rem;">
        ${stage.notes.map((n) => `<li style="margin-bottom: 0.35rem;">${n}</li>`).join('')}
      </ul>
    </div>
    <div>
      <div class="form-label" style="margin-bottom: 0.65rem;">Thông số kiểm chứng v4</div>
      <dl class="spec-list">
        ${stage.specs
          .map(
            (s) => `
          <div class="spec-item">
            <dt>${s.label}</dt>
            <dd class="tabular">${s.value}</dd>
          </div>
        `
          )
          .join('')}
      </dl>
    </div>
  `;
}

export function initPipeline() {
  const trackEl = document.getElementById('pipeline-track');
  if (!trackEl) return;

  let activeId = STAGES[0].id;

  function renderTrack() {
    trackEl.innerHTML = STAGES.map((st) => {
      const active = st.id === activeId;
      return `
        <button
          type="button"
          class="stage-node ${active ? 'is-active' : ''}"
          data-stage-id="${st.id}"
          role="tab"
          aria-selected="${active ? 'true' : 'false'}"
        >
          <div class="stage-head">
            <span class="stage-step">${st.step}</span>
            <span class="ico ${st.icon}" aria-hidden="true"></span>
          </div>
          <div class="stage-title">${st.title}</div>
          <div class="stage-tag tabular">${st.tag}</div>
        </button>
      `;
    }).join('');

    trackEl.querySelectorAll('.stage-node').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeId = btn.getAttribute('data-stage-id');
        renderTrack();
        const found = STAGES.find((s) => s.id === activeId) || STAGES[0];
        renderDetail(found);
      });
    });
  }

  renderTrack();
  renderDetail(STAGES[0]);
}

document.addEventListener('DOMContentLoaded', initPipeline);
