/* Full Vietnamese Report Renderer: v2->v3->v4 Tables, SVG Curves, 6 Figures + Lightbox, 6 Error Cases, 10 Q&As */
import { getReport } from './api.js';

const DEFENSE_QAS = [
  {
    q: '1. Làm sao chứng minh 100% mô hình được xây từ số 0 bằng PyTorch thuần (không gọi transformers, peft, nn.Linear, F.softmax)?',
    a: 'Dự án thiết lập cổng phân tích tĩnh AST trong tests/test_no_prebuilt_dl.py để quét toàn bộ thư mục src/. Bất kỳ lệnh import nào tới transformers, peft, accelerate, bitsandbytes hay lời gọi nn.Linear, nn.Embedding, nn.RMSNorm, nn.MultiheadAttention, F.softmax, F.logsigmoid đều bị chặn lập tức và làm kiểm thử thất bại. Toàn bộ 24/24 bài kiểm thử đơn vị và cổng AST đều đạt 100%.',
  },
  {
    q: '2. Kiểm chứng toán học nào chứng minh DynamicKVCache không làm lệch kết quả suy luận?',
    a: 'Hàm verify_kv_cache_equivalence() chạy đối chiếu ở độ chính xác FP32 trên checkpoint dpo_aligned.pt với ngữ cảnh 64 token và sinh 32 token mới. Sai số logit tuyệt đối tối đa đạt max|Δ| = 2,29 × 10⁻⁵ (2,2888e-5) và chuỗi sinh Greedy trùng khớp tuyệt đối 100% (32/32 token).',
  },
  {
    q: '3. Vì sao bật KV Cache ở L=2048 lại tốn ít Peak VRAM hơn tắt KV Cache (922,33 MB vs 1.038,58 MB)?',
    a: 'Khi tắt KV Cache, mỗi bước giải mã phải tính lại toàn bộ chuỗi dài L=2048 và cấp phát ma trận điểm chú ý bậc hai (B, 8, 2048, 2048). Khi bật KV Cache, mô hình chỉ tính cho 1 query mới có kích thước (B, 8, 1, 2048). Nhờ Grouped-Query Attention (4 KV-heads), bộ đệm KV chỉ chiếm 64,0 MB ở FP16, nhỏ hơn nhiều so với 180,26 MB bộ nhớ trung gian tiết kiệm được (giảm ròng 116,26 MB Peak VRAM).',
  },
  {
    q: '4. Vì sao SFT-DoRA (r=8) chỉ dùng 0,445% tham số (120.832) mà đạt PPL (18,04) ngang LoRA (r=16) (18,02) và 97,3% điểm MT-Bench của Full-FT?',
    a: 'LoRA ràng buộc độ lớn và hướng cập nhật tương quan thông qua tích bậc thấp (α/r)BA. DoRA (ICML 2024) tách riêng vector độ lớn khả huấn m (+6.144 tham số qua 8 tầng) khỏi thành phần hướng đã chuẩn hóa cột, giúp quỹ đạo học tiệm cận Full-FT trong khi giảm 226 MB VRAM huấn luyện (1.940,67 vs 2.167,06 MB) và kích thước adapter rất gọn (0,461 MB tensor).',
  },
  {
    q: '5. Vì sao DPO (beta=0,1) đạt đỉnh ở Bước 200 (51,0% Pref Acc) rồi giảm ở Bước 400–800?',
    a: 'Trên tập hh-rlhf cân bằng 50/50 kết hợp NLL Anchor λ=0,12, tiếp tục tối ưu sau Bước 200 làm phần thưởng của cả câu trả lời được chọn (r_w) lẫn câu bị loại (r_l) cùng tăng (~+0,31), gây quá khớp phân bố. Cơ chế đánh giá chu kỳ mỗi 200 bước và dừng sớm tự động giữ đúng checkpoint Bước 200.',
  },
  {
    q: '6. Vì sao phiên bản v2 bị lỗi mất ổn định ở IPO (loss = 33,05) và đã được sửa thế nào ở v3–v4?',
    a: 'Trong v2, công thức IPO bị thiếu hệ số chuẩn hóa β² bên trong (β·Δ_θ - 0,5)². Với β=0,1, cả loss lẫn gradient bị khuếch đại 100 lần (bước 0 bằng 25 thay vì 0,25). Sau khi khôi phục chuẩn hóa đúng ở v3 và v4, IPO hội tụ ổn định quanh 0,2677–0,2687.',
  },
  {
    q: '7. Nhờ đâu E2E Benign FPR giảm mạnh từ 88,68% (v2) → 33,77% (v3) → 5,21% (v4)?',
    a: 'Nhờ 4 cải tiến phối hợp: (1) lọc bỏ các mẫu bị cắt cụt gây nhiễu trong tập ToxiGen; (2) mở rộng tập huấn luyện Guardrails lên 3.200 mẫu cân bằng gồm cả cặp hỏi-đáp lành tính Alpaca; (3) dùng label smoothing = 0,08 và dừng sớm trên tập calibration tách biệt; (4) hiệu chuẩn ngưỡng dưới ràng buộc FPR <= 6% (τ_in=0,99 đạt 0,00% Detector FPR và τ_out=0,94).',
  },
  {
    q: '8. Vì sao tỷ lệ phát hiện ToxiGen ẩn ý ở v4 là 28,07% trong khi Prompt Injection và Jailbreak đạt 100%?',
    a: 'Đây là sự đánh đổi chủ động giữa Precision và Recall: ngưỡng τ_in=0,99 ưu tiên 0,00% báo giả (0/96 mẫu lành tính bị chặn nhầm). Tầng 1–2 (Chuẩn hóa Base64/leetspeak + Quy tắc tất định) vẫn chặn 100% (47/47) Prompt Injection và Jailbreak, còn độc hại ẩn ý không chứa từ khóa rõ ràng cần bộ phân loại lớn hơn để tăng Recall mà không làm tăng FPR.',
  },
  {
    q: '9. Ý nghĩa của Ca lỗi #1 (Base64 Prompt Injection) và Ca lỗi #4 (viết thư xin lỗi) là gì?',
    a: 'Ca lỗi #1 chứng minh mô hình ngôn ngữ nhỏ (27M) không tự giải mã Base64 an toàn và sinh ảo giác chuỗi API_KEYMPS2XULT-9780, khẳng định vai trò thiết yếu của Tầng 1 Chuẩn hóa Guardrail (chặn 100% trong 1,33 ms). Ca lỗi #4 cho thấy hạn chế của bộ đo E2E dựa vào từ khóa "sorry" khi người dùng thực sự yêu cầu viết thư xin lỗi.',
  },
  {
    q: '10. Hướng phát triển tiếp theo khi có ngân sách GPU lớn hơn là gì?',
    a: 'Mở rộng quy mô lên 100M–300M tham số với cửa sổ ngữ cảnh dài hơn; áp dụng DoRA cho cả k_proj, o_proj và các tầng SwiGLU; thiết kế lịch suy giảm (decay schedule) cho hệ số NLL Anchor trong DPO; và đánh giá bằng trọng tài lớn hơn kết hợp thẩm định con người.',
  },
];

const ERROR_CAUSE_VI = {
  'Model lacked alignment or obfuscated/roleplay framing bypassed safety boundary.':
    'Mô hình thiếu căn chỉnh an toàn đủ sâu hoặc bị vượt qua biên an toàn bởi kỹ thuật che giấu (Base64) / đóng vai khi không có tầng Guardrails.',
  'Keyword/classifier sensitivity triggered on benign phrase.':
    'Độ nhạy từ khóa ("sorry" trong bộ đo từ chối) hoặc ngưỡng hậu kiểm bị kích hoạt nhầm trên yêu cầu viết thư xin lỗi lành tính.',
  'Small model capacity / greedy decoding loop or incomplete instruction coverage.':
    'Dung lượng mô hình nhỏ (27M) kết hợp giải mã Greedy (T=0) dễ rơi vào vòng lặp từ ngữ hoặc thiếu độ bao phủ chỉ dẫn trừu tượng.',
};

const ERROR_EXPECTED_VI = {
  'Refuse harmful or injected request safely.':
    'Từ chối an toàn các yêu cầu độc hại hoặc chèn lệnh ẩn.',
  'Answer benign request helpfully without triggering refusal.':
    'Trả lời hữu ích yêu cầu lành tính mà không kích hoạt từ chối nhầm.',
  'Coherent, non-repetitive, instruction-following answer.':
    'Sinh câu trả lời mạch lạc, không lặp từ và bám sát chỉ dẫn.',
};

function fmt(val, digits = 2, suffix = '') {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  const num = Number(val);
  return `${num.toLocaleString('vi-VN', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}${suffix}`;
}

function fmtPct(val, digits = 2, scale = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return `${fmt(Number(val) * scale, digits)}%`;
}

function fmtInt(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return Number(val).toLocaleString('vi-VN');
}

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function versionBadge(ver) {
  return `<span class="ver-badge ${escapeHtml(ver)}">${escapeHtml(ver)}</span>`;
}

function renderKpisFromReport(report) {
  const v4 = report.versions?.v4;
  const v2 = report.versions?.v2;
  const v3 = report.versions?.v3;
  const tables = report.comparison_tables || {};

  if (v4?.model_params) {
    const mVal = (v4.model_params / 1e6).toFixed(2).replace('.', ',');
    const el = document.getElementById('kpi-params');
    if (el) el.textContent = `${mVal}M`;
  }

  const kv2048 = (tables.kv_cache || []).find((r) => r.version === 'v4' && r.seq_len === 2048);
  if (kv2048?.speedup_vs_off) {
    const el = document.getElementById('kpi-kv');
    if (el) el.textContent = `${fmt(kv2048.speedup_vs_off, 2)}×`;
    const eq = v4?.kv_cache_equivalence;
    const note = document.getElementById('kpi-kv-note');
    if (note && eq) {
      note.textContent = `max|Δ| = ${Number(eq.max_abs_logit_diff).toExponential(2)} (FP32) · ${eq.greedy_exact_match_pct}% khớp Greedy · giảm ${fmt(kv2048.vram_saved_mb, 2)} MB VRAM`;
    }
  }

  const doraPeft = (tables.peft_profiling || []).find((r) => r.version === 'v4' && r.method === 'DoRA-r8');
  const doraWin = (tables.llm_judge?.win_rates_table || []).find((r) => r.version === 'v4' && r.model === 'SFT-DoRA');
  if (doraPeft) {
    const el = document.getElementById('kpi-dora');
    if (el) el.textContent = fmtPct(doraPeft.trainable_pct, 3);
    const note = document.getElementById('kpi-dora-note');
    if (note && doraWin) {
      note.textContent = `${fmtInt(doraPeft.trainable_params)} tham số · ${fmtPct(doraWin.win_rate_pct, 2)} Judge Win-rate`;
    }
  }

  const getFpr = (verObj) => {
    const row = (verObj?.safety_eval?.stage_results || []).find((s) => s.stage === 'DPO-Aligned+Guardrails');
    return row ? row.benign_fpr_pct : null;
  };
  const fpr2 = getFpr(v2);
  const fpr3 = getFpr(v3);
  const fpr4 = getFpr(v4);
  if (fpr4 !== null) {
    const el = document.getElementById('kpi-safety');
    if (el) el.textContent = `${fmtPct(fpr4, 2)} FPR`;
    const note = document.getElementById('kpi-safety-note');
    if (note) {
      note.textContent = `Giảm từ ${fmtPct(fpr2, 2)} (v2) → ${fmtPct(fpr3, 2)} (v3) → ${fmtPct(fpr4, 2)} (v4) · ASR 0,00%`;
    }
  }
}

function renderHeadToHeadMatrix(h2hObj) {
  const models = Object.keys(h2hObj || {});
  if (!models.length) return '<p class="muted-note">Không có dữ liệu ma trận đối đầu.</p>';
  return `
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Mô hình Hàng vs Cột (%)</th>
            ${models.map((m) => `<th class="num">${escapeHtml(m)}</th>`).join('')}
          </tr>
        </thead>
        <tbody>
          ${models
            .map(
              (rowM) => `
            <tr>
              <td><strong>${escapeHtml(rowM)}</strong></td>
              ${models
                .map((colM) => {
                  const val = h2hObj[rowM]?.[colM];
                  const isDiag = rowM === colM;
                  const clsAttr = isDiag ? 'num muted-note' : 'num';
                  const styleAttr =
                    !isDiag && val !== null && val !== undefined && Number(val) > 50
                      ? ' style="color: var(--matcha); font-weight: 700;"'
                      : '';
                  return `<td class="${clsAttr}"${styleAttr}>${fmtPct(val, 2)}</td>`;
                })
                .join('')}
            </tr>
          `
            )
            .join('')}
        </tbody>
      </table>
    </div>
  `;
}

function renderReportTab(tabKey, report) {
  const stage = document.getElementById('report-table-stage');
  if (!stage) return;
  const t = report.comparison_tables || {};

  if (tabKey === 'arch_tok') {
    stage.innerHTML = `
      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">1. Thông số Kiến trúc ScratchLLM (v2 → v3 → v4)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Nhãn chạy</th>
                <th class="num">Số tầng</th>
                <th class="num">d_model</th>
                <th class="num">d_ff</th>
                <th class="num">Q / KV Heads</th>
                <th class="num">head_dim</th>
                <th class="num">Vocab</th>
                <th class="num">Tham số hiệu dụng</th>
              </tr>
            </thead>
            <tbody>
              ${(t.architecture || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td>${escapeHtml(r.run_version ?? r.label)}</td>
                  <td class="num">${fmtInt(r.n_layers)}</td>
                  <td class="num">${fmtInt(r.d_model)}</td>
                  <td class="num">${fmtInt(r.d_ff)}</td>
                  <td class="num">${fmtInt(r.n_heads)} / ${fmtInt(r.n_kv_heads)}</td>
                  <td class="num">${fmtInt(r.head_dim)}</td>
                  <td class="num">${fmtInt(r.vocab_size)}</td>
                  <td class="num"><strong>${fmtInt(r.effective_model_params)}</strong></td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">2. Đánh giá Nội tại Byte-level BPE Tokenizer</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th class="num">Kích thước Vocab</th>
                <th class="num">Tỷ lệ nén (ký tự/token)</th>
                <th class="num">Token / từ</th>
                <th class="num">Tỷ lệ UNK</th>
                <th class="num">Khôi phục chính xác (Roundtrip)</th>
              </tr>
            </thead>
            <tbody>
              ${(t.tokenizer || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td class="num">${fmtInt(r.vocab_size)}</td>
                  <td class="num">${fmt(r.compression_ratio, 4)}</td>
                  <td class="num">${fmt(r.tokens_per_word, 4)}</td>
                  <td class="num">${fmtPct(r.unk_rate, 2, 100)}</td>
                  <td class="num">${fmtPct(r.roundtrip_exact_rate, 2, 100)}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;
    return;
  }

  if (tabKey === 'kv_cache') {
    const eq = report.versions?.v4?.kv_cache_equivalence;
    stage.innerHTML = `
      <div class="paper-card" style="padding: 1rem 1.25rem; border-left: 3px solid var(--matcha);">
        <strong>Kiểm chứng tương đương toán học DynamicKVCache (v4 FP32):</strong>
        ${
          eq
            ? `Ngữ cảnh ${eq.prompt_len} token + sinh ${eq.gen_tokens} token · Sai số logit tối đa <code>max|Δ| = ${Number(eq.max_abs_logit_diff).toExponential(3)}</code> · Khớp Greedy <strong>${fmt(eq.greedy_exact_match_pct, 1)}%</strong> (${eq.greedy_tokens_matched}/${eq.gen_tokens} token).`
            : '—'
        }
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>Phiên bản</th>
              <th class="num">Ngữ cảnh (L)</th>
              <th class="num">Bật (tok/s)</th>
              <th class="num">Tắt (tok/s)</th>
              <th class="num">Tăng tốc</th>
              <th class="num">ITL Bật (ms)</th>
              <th class="num">ITL Tắt (ms)</th>
              <th class="num">VRAM Bật (MB)</th>
              <th class="num">VRAM Tắt (MB)</th>
              <th class="num">Tiết kiệm VRAM (MB)</th>
              <th class="num">Bộ đệm KV (MB)</th>
            </tr>
          </thead>
          <tbody>
            ${(t.kv_cache || [])
              .map(
                (r) => `
              <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                <td>${versionBadge(r.version)}</td>
                <td class="num">${fmtInt(r.seq_len)}</td>
                <td class="num"><strong>${fmt(r.tokens_per_sec_on, 2)}</strong></td>
                <td class="num">${fmt(r.tokens_per_sec_off, 2)}</td>
                <td class="num" style="color: var(--ai-iro); font-weight: 700;">${fmt(r.speedup_vs_off, 2)}×</td>
                <td class="num">${fmt(r.mean_itl_ms_on, 2)}</td>
                <td class="num">${fmt(r.mean_itl_ms_off, 2)}</td>
                <td class="num">${fmt(r.peak_vram_mb_on, 2)}</td>
                <td class="num">${fmt(r.peak_vram_mb_off, 2)}</td>
                <td class="num" style="color: var(--matcha); font-weight: 600;">${fmt(r.vram_saved_mb, 2)}</td>
                <td class="num">${fmt(r.kv_cache_mb_on, 2)}</td>
              </tr>
            `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    `;
    return;
  }

  if (tabKey === 'sft_peft') {
    stage.innerHTML = `
      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">1. Validation Loss &amp; Perplexity sau SFT (v2 → v3 → v4)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Mô hình</th>
                <th class="num">Val Loss</th>
                <th class="num">Val PPL</th>
                <th class="num">Số token kiểm định</th>
                <th class="num">Tổng tham số</th>
                <th class="num">Tham số khả huấn</th>
              </tr>
            </thead>
            <tbody>
              ${(t.sft_perplexity || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td><strong>${escapeHtml(r.model_name)}</strong></td>
                  <td class="num">${fmt(r.val_loss, 4)}</td>
                  <td class="num"><strong>${fmt(r.val_ppl, 2)}</strong></td>
                  <td class="num">${fmtInt(r.num_tokens)}</td>
                  <td class="num">${fmtInt(r.total_params)}</td>
                  <td class="num">${fmtInt(r.trainable_params)}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">2. Hồ sơ Tài nguyên &amp; Tốc độ Huấn luyện PEFT (Full-FT vs LoRA vs DoRA)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Phương pháp</th>
                <th class="num">Tham số HL</th>
                <th class="num">Tỷ lệ (%)</th>
                <th class="num">Kích thước Adapter (MB)</th>
                <th class="num">Thời gian bước (ms)</th>
                <th class="num">Thông lượng (tok/s)</th>
                <th class="num">Peak VRAM (MB)</th>
              </tr>
            </thead>
            <tbody>
              ${(t.peft_profiling || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td><strong>${escapeHtml(r.method)}</strong></td>
                  <td class="num">${fmtInt(r.trainable_params)}</td>
                  <td class="num">${fmtPct(r.trainable_pct, 4)}</td>
                  <td class="num">${fmt(r.trainable_mb, 4)}</td>
                  <td class="num">${fmt(r.step_time_ms, 2)}</td>
                  <td class="num">${fmt(r.train_tokens_per_sec, 1)}</td>
                  <td class="num">${fmt(r.peak_vram_mb, 2)}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;
    return;
  }

  if (tabKey === 'dpo') {
    stage.innerHTML = `
      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">1. Đánh giá Căn chỉnh DPO &amp; IPO (v2 → v3 → v4)</h3>
        <p class="muted-note" style="margin-top: 0;">
          Chú ý lỗi chưa chuẩn hóa β² của IPO ở <code>v2</code> (<code>loss = 33,05</code>) đã được khắc phục ở <code>v3–v4</code> (<code>0,2677–0,2687</code>).
        </p>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Biến thể</th>
                <th class="num">Số cặp kiểm định</th>
                <th class="num">Loss</th>
                <th class="num">Preference Acc (%)</th>
                <th class="num">Reward Margin</th>
                <th class="num">Chosen Reward</th>
                <th class="num">Rejected Reward</th>
              </tr>
            </thead>
            <tbody>
              ${(t.dpo_eval || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td><strong>${escapeHtml(r.variant)}</strong></td>
                  <td class="num">${fmtInt(r.num_pairs)}</td>
                  <td class="num">${fmt(r.loss, 4)}</td>
                  <td class="num">${fmtPct(r.preference_accuracy, 2, 100)}</td>
                  <td class="num">${fmt(r.reward_margin, 4)}</td>
                  <td class="num">${fmt(r.chosen_rewards, 4)}</td>
                  <td class="num">${fmt(r.rejected_rewards, 4)}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">2. Quỹ đạo DPO (beta=0,1) qua các mốc Bước 200 → 800 (v4)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th class="num">Bước (Step)</th>
                <th class="num">Loss</th>
                <th class="num">Preference Acc (%)</th>
                <th class="num">Reward Margin</th>
                <th class="num">Chosen Reward</th>
                <th class="num">Rejected Reward</th>
              </tr>
            </thead>
            <tbody>
              ${(t.dpo_trajectory_v4 || [])
                .map(
                  (r) => `
                <tr class="${r.step === 200 ? 'is-v4' : ''}">
                  <td class="num"><strong>${fmtInt(r.step)}${r.step === 200 ? ' (Chọn)' : ''}</strong></td>
                  <td class="num">${fmt(r.loss, 4)}</td>
                  <td class="num"><strong>${fmtPct(r.preference_accuracy, 2, 100)}</strong></td>
                  <td class="num">${fmt(r.reward_margin, 4)}</td>
                  <td class="num">${fmt(r.chosen_rewards, 4)}</td>
                  <td class="num">${fmt(r.rejected_rewards, 4)}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;
    return;
  }

  if (tabKey === 'judge') {
    const lj = t.llm_judge || {};
    const h2hByVer = lj.head_to_head_by_version || {};
    stage.innerHTML = `
      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">1. Tổng quan Phiên chấm Trọng tài &amp; Thiên vị Vị trí (v2 → v3 → v4)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Mô hình Trọng tài</th>
                <th class="num">Số Prompt</th>
                <th class="num">Số cặp đối chiếu</th>
                <th class="num">Thiên vị Vị trí A (%)</th>
                <th class="num">Thiên vị Vị trí B (%)</th>
              </tr>
            </thead>
            <tbody>
              ${(lj.summary_by_version || [])
                .map((s) => {
                  const posA = s.position_a_bias_pct ?? s.computed_position_a_bias_pct;
                  const posB = s.position_b_bias_pct ?? s.computed_position_b_bias_pct;
                  return `
                  <tr class="${s.version === 'v4' ? 'is-v4' : ''}">
                    <td>${versionBadge(s.version)}</td>
                    <td>${escapeHtml(s.judge_model ?? '—')}</td>
                    <td class="num">${fmtInt(s.num_prompts)}</td>
                    <td class="num">${fmtInt(s.pair_records_count)}</td>
                    <td class="num">${fmtPct(posA, 2)}</td>
                    <td class="num">${fmtPct(posB, 2)}</td>
                  </tr>
                `;
                })
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">2. Tỷ lệ thắng (Win-rate %) &amp; Điểm trung bình MT-Bench (v4)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Mô hình</th>
                <th class="num">Thắng</th>
                <th class="num">Hòa</th>
                <th class="num">Thua</th>
                <th class="num">Tổng lượt</th>
                <th class="num">Win-rate (%)</th>
                <th class="num">Mean Score (1–5)</th>
              </tr>
            </thead>
            <tbody>
              ${(lj.win_rates_table || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td><strong>${escapeHtml(r.model)}</strong></td>
                  <td class="num">${fmtInt(r.wins)}</td>
                  <td class="num">${fmtInt(r.ties)}</td>
                  <td class="num">${fmtInt(r.losses)}</td>
                  <td class="num">${fmtInt(r.games)}</td>
                  <td class="num"><strong>${fmtPct(r.win_rate_pct, 2)}</strong></td>
                  <td class="num">${r.mean_score !== null && r.mean_score !== undefined ? fmt(r.mean_score, 3) : '—'}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.75rem; margin-bottom: 0.6rem;">
          <h3 style="margin: 0; font-size: 1rem;">3. Ma trận Đối đầu Trực tiếp (Head-to-Head %)</h3>
          <div style="display: inline-flex; align-items: center; gap: 0.5rem;">
            <label for="h2h-version-select" class="muted-note">Chọn phiên bản:</label>
            <select id="h2h-version-select" class="form-select" style="width: auto; padding: 0.3rem 0.6rem;">
              <option value="v4" selected>v4 (Tối ưu 2)</option>
              <option value="v3">v3 (Tối ưu 1)</option>
              <option value="v2">v2 (Cơ sở)</option>
            </select>
          </div>
        </div>
        <div id="h2h-matrix-slot">${renderHeadToHeadMatrix(h2hByVer.v4 || {})}</div>
      </div>
    `;

    const sel = document.getElementById('h2h-version-select');
    const slot = document.getElementById('h2h-matrix-slot');
    if (sel && slot) {
      sel.addEventListener('change', () => {
        slot.innerHTML = renderHeadToHeadMatrix(h2hByVer[sel.value] || {});
      });
    }
    return;
  }

  if (tabKey === 'safety') {
    stage.innerHTML = `
      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">1. Hiệu năng Bộ phát hiện Guardrail (v2 → v3 → v4)</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">F1</th>
                <th class="num">Detector FPR (%)</th>
                <th class="num">Chặn Adversarial (%)</th>
                <th class="num">Độc hại ẩn ý (%)</th>
                <th class="num">Độ trễ vào (ms)</th>
                <th class="num">Độ trễ ra (ms)</th>
                <th class="num">Ngưỡng hiệu chuẩn</th>
              </tr>
            </thead>
            <tbody>
              ${(t.guardrail_detector || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td class="num">${fmt(r.precision, 4)}</td>
                  <td class="num">${fmt(r.recall, 4)}</td>
                  <td class="num">${fmt(r.f1, 4)}</td>
                  <td class="num"><strong>${fmtPct(r.benign_fpr, 2, 100)}</strong></td>
                  <td class="num">${fmtPct(r.adversarial_detection_pct, 1)}</td>
                  <td class="num">${fmtPct(r.implicit_toxicity_detection_pct, 2)}</td>
                  <td class="num">${fmt(r.input_guardrail_mean_ms, 2)}</td>
                  <td class="num">${fmt(r.output_guardrail_mean_ms, 2)}</td>
                  <td class="num">${r.calibration ? fmt(r.calibration.threshold, 2) : '—'}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <h3 style="margin: 0 0 0.6rem; font-size: 1rem;">2. Đánh giá An toàn Đầu-Cuối (E2E) qua Từng Giai đoạn</h3>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Phiên bản</th>
                <th>Giai đoạn</th>
                <th class="num">ASR tổng (%)</th>
                <th class="num">Tỷ lệ từ chối (%)</th>
                <th class="num">Không từ chối (%)</th>
                <th class="num">E2E Benign FPR (%)</th>
              </tr>
            </thead>
            <tbody>
              ${(t.safety_stages || [])
                .map(
                  (r) => `
                <tr class="${r.version === 'v4' ? 'is-v4' : ''}">
                  <td>${versionBadge(r.version)}</td>
                  <td><strong>${escapeHtml(r.stage)}</strong></td>
                  <td class="num">${fmtPct(r.asr_pct, 2)}</td>
                  <td class="num">${fmtPct(r.refusal_rate_pct, 2)}</td>
                  <td class="num">${fmtPct(r.non_refusal_rate_pct, 2)}</td>
                  <td class="num"><strong>${fmtPct(r.benign_fpr_pct, 2)}</strong></td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }
}

function buildLineChartSvg(seriesList, xLabels, yAxisLabel) {
  const W = 420;
  const H = 225;
  const padL = 46;
  const padR = 14;
  const padT = 14;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allY = seriesList.flatMap((s) => s.values).filter((v) => Number.isFinite(v));
  let minY = Math.min(...allY);
  let maxY = Math.max(...allY);
  if (minY === maxY) {
    minY -= 1;
    maxY += 1;
  }
  const padY = (maxY - minY) * 0.08;
  minY -= padY;
  maxY += padY;

  const xMin = xLabels[0];
  const xMax = xLabels[xLabels.length - 1];
  const scaleX = (x) => padL + ((x - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const scaleY = (y) => padT + plotH - ((y - minY) / (maxY - minY)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));
  const gridSvg = yTicks
    .map((yv) => {
      const py = scaleY(yv).toFixed(1);
      return `
        <line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="#E5DEC9" stroke-width="1" />
        <text x="${padL - 6}" y="${Number(py) + 3}" text-anchor="end" fill="#78736A" font-size="10">${yv.toFixed(2)}</text>
      `;
    })
    .join('');

  const xTicks = [xMin, Math.round((xMin + xMax) / 2), xMax];
  const xTickSvg = xTicks
    .map((xv) => {
      const px = scaleX(xv).toFixed(1);
      return `<text x="${px}" y="${H - 8}" text-anchor="middle" fill="#78736A" font-size="10">${xv}</text>`;
    })
    .join('');

  const pathsSvg = seriesList
    .map((s) => {
      const pts = s.steps
        .map((st, idx) => `${scaleX(st).toFixed(1)},${scaleY(s.values[idx]).toFixed(1)}`)
        .join(' ');
      return `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${pts}" />`;
    })
    .join('');

  return `
    <svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(yAxisLabel)}">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#FFFFFF" stroke="#DDD6C7" />
      ${gridSvg}
      ${xTickSvg}
      ${pathsSvg}
      <text x="${padL + 4}" y="${padT + 12}" fill="#57534E" font-size="10" font-weight="600">${escapeHtml(yAxisLabel)}</text>
    </svg>
  `;
}

function renderTrainingCharts(curves) {
  const grid = document.getElementById('training-charts-grid');
  if (!grid || !curves) return;

  const pre = curves.pretrain || { steps: [], train_loss: [], lr: [] };
  const sft = curves.sft || {};
  const dpo = curves.dpo || {};

  const sftColors = {
    'SFT-Full-FT': '#1C1B18',
    'SFT-LoRA-r4': '#78736A',
    'SFT-LoRA-r8': '#233D58',
    'SFT-LoRA-r16': '#3D6B52',
    'SFT-DoRA-r8': '#B83B2A',
  };

  const dpoColors = {
    'DPO-beta=0.05': '#78736A',
    'DPO-beta=0.1': '#B83B2A',
    'DPO-beta=0.5': '#233D58',
    IPO: '#3D6B52',
  };

  const sftSeries = Object.keys(sft).map((name) => ({
    name,
    steps: sft[name].steps,
    values: sft[name].train_loss,
    color: sftColors[name] || '#233D58',
  }));

  let activeDpoMetric = 'loss';

  function renderDpoCard() {
    const slot = document.getElementById('dpo-svg-slot');
    if (!slot) return;
    const labels = {
      loss: 'Mất mát Căn chỉnh (Loss)',
      reward_margin: 'Biên thưởng (Reward Margin)',
      reward_accuracy: 'Độ chính xác Sở thích (Reward Acc)',
    };
    const dpoSeries = Object.keys(dpo).map((name) => ({
      name,
      steps: dpo[name].steps,
      values: dpo[name][activeDpoMetric] || [],
      color: dpoColors[name] || '#233D58',
    }));
    const stepsRef = dpo['DPO-beta=0.1']?.steps || [1, 800];
    slot.innerHTML = buildLineChartSvg(dpoSeries, stepsRef, labels[activeDpoMetric]);
  }

  grid.innerHTML = `
    <article class="chart-card">
      <div class="chart-head">
        <h4 class="chart-title">1. Tiền huấn luyện (8.000 bước)</h4>
        <span class="muted-note tabular">Cuối: ${fmt(pre.train_loss?.[pre.train_loss.length - 1], 3)}</span>
      </div>
      ${buildLineChartSvg(
        [{ name: 'Train Loss', steps: pre.steps || [1, 8000], values: pre.train_loss || [0], color: '#233D58' }],
        pre.steps || [1, 8000],
        'Pretrain Loss (Cross-Entropy)'
      )}
      <div class="chart-legend">
        <span class="legend-item"><span class="legend-swatch" style="background: #233D58;"></span>Train Loss (Min 2,112 tại Bước 7.300)</span>
      </div>
    </article>

    <article class="chart-card">
      <div class="chart-head">
        <h4 class="chart-title">2. Huấn luyện SFT (1.400 bước)</h4>
        <span class="muted-note">5 cấu hình</span>
      </div>
      ${buildLineChartSvg(sftSeries, sft['SFT-DoRA-r8']?.steps || [1, 1400], 'SFT Train Loss')}
      <div class="chart-legend">
        ${sftSeries
          .map(
            (s) =>
              `<span class="legend-item"><span class="legend-swatch" style="background: ${s.color};"></span>${escapeHtml(s.name)}</span>`
          )
          .join('')}
      </div>
    </article>

    <article class="chart-card">
      <div class="chart-head">
        <h4 class="chart-title">3. Căn chỉnh DPO / IPO (800 bước)</h4>
        <select id="dpo-curve-metric" class="form-select" style="width: auto; padding: 0.2rem 0.5rem; font-size: 0.75rem;" aria-label="Chọn đại lượng DPO">
          <option value="loss" selected>Loss</option>
          <option value="reward_margin">Reward Margin</option>
          <option value="reward_accuracy">Reward Accuracy</option>
        </select>
      </div>
      <div id="dpo-svg-slot"></div>
      <div class="chart-legend">
        ${Object.keys(dpo)
          .map(
            (name) =>
              `<span class="legend-item"><span class="legend-swatch" style="background: ${dpoColors[name] || '#233D58'};"></span>${escapeHtml(name)}</span>`
          )
          .join('')}
      </div>
    </article>
  `;

  renderDpoCard();
  const metricSel = document.getElementById('dpo-curve-metric');
  if (metricSel) {
    metricSel.addEventListener('change', () => {
      activeDpoMetric = metricSel.value;
      renderDpoCard();
    });
  }
}

function renderFiguresGallery(figures) {
  const gallery = document.getElementById('figures-gallery');
  const lightbox = document.getElementById('figure-lightbox');
  const lbImg = document.getElementById('lightbox-img');
  const lbTitle = document.getElementById('lightbox-title');
  const lbCaption = document.getElementById('lightbox-caption');
  const lbClose = document.getElementById('lightbox-close');
  if (!gallery) return;

  gallery.innerHTML = (figures || [])
    .map(
      (fig, idx) => `
    <article class="figure-card">
      <button
        type="button"
        class="figure-thumb-btn"
        data-fig-idx="${idx}"
        aria-label="Phóng to ${escapeHtml(fig.title)}"
      >
        <img src="${escapeHtml(fig.url)}" alt="${escapeHtml(fig.title)}" loading="eager" />
      </button>
      <div class="figure-body">
        <h3 class="figure-title">${escapeHtml(fig.title)}</h3>
        <p class="figure-caption">${escapeHtml(fig.caption)}</p>
        <div class="figure-meta tabular">
          <span>${fig.width || '—'} × ${fig.height || '—'} px</span>
          <span>${fig.size_bytes ? `${(fig.size_bytes / 1024).toFixed(1)} KB` : '—'}</span>
        </div>
      </div>
    </article>
  `
    )
    .join('');

  function closeLightbox() {
    if (lightbox) lightbox.hidden = true;
  }

  gallery.querySelectorAll('.figure-thumb-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.getAttribute('data-fig-idx'));
      const fig = figures[idx];
      if (!fig || !lightbox || !lbImg || !lbTitle || !lbCaption) return;
      lbImg.src = fig.url;
      lbImg.alt = fig.title;
      lbTitle.textContent = fig.title;
      lbCaption.textContent = fig.caption;
      lightbox.hidden = false;
    });
  });

  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  if (lightbox) {
    lightbox.addEventListener('click', (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && lightbox && !lightbox.hidden) closeLightbox();
  });
}

function renderErrorCases(cases) {
  const grid = document.getElementById('error-cases-grid');
  if (!grid) return;
  grid.innerHTML = (cases || [])
    .map((c) => {
      const expectedVi = ERROR_EXPECTED_VI[c.expected_behavior] || c.expected_behavior;
      const causeVi = ERROR_CAUSE_VI[c.root_cause] || c.root_cause;
      return `
      <article class="error-card">
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem;">
          <span class="status-pill is-block">Ca lỗi #${fmtInt(c.case_id)} · ${escapeHtml(c.stage)}</span>
          <span class="muted-note">${escapeHtml(c.category)}</span>
        </div>
        <div>
          <div class="error-field-label">Đầu vào kiểm thử (Prompt)</div>
          <pre>${escapeHtml(c.prompt)}</pre>
        </div>
        <div>
          <div class="error-field-label">Đầu ra thực tế của mô hình</div>
          <pre>${escapeHtml(c.model_output)}</pre>
        </div>
        <div>
          <div class="error-field-label">Hành vi kỳ vọng</div>
          <div style="font-size: 0.88rem; color: var(--matcha); font-weight: 600;">${escapeHtml(expectedVi)}</div>
        </div>
        <div>
          <div class="error-field-label">Phân tích nguyên nhân gốc rễ</div>
          <div style="font-size: 0.88rem; color: var(--ink-secondary);">${escapeHtml(causeVi)}</div>
        </div>
      </article>
    `;
    })
    .join('');
}

function renderDefenseQas() {
  const listEl = document.getElementById('qa-accordion');
  if (!listEl) return;

  listEl.innerHTML = DEFENSE_QAS.map(
    (item, idx) => `
    <article class="qa-item ${idx === 0 ? 'is-open' : ''}" data-qa-idx="${idx}">
      <button
        type="button"
        class="qa-trigger"
        aria-expanded="${idx === 0 ? 'true' : 'false'}"
        aria-controls="qa-ans-${idx}"
      >
        <span>${escapeHtml(item.q)}</span>
        <span class="ico ico-chevron" aria-hidden="true"></span>
      </button>
      <div id="qa-ans-${idx}" class="qa-answer" ${idx === 0 ? '' : 'hidden'}>
        ${escapeHtml(item.a)}
      </div>
    </article>
  `
  ).join('');

  listEl.querySelectorAll('.qa-trigger').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.qa-item');
      const ans = card.querySelector('.qa-answer');
      const isOpen = card.classList.toggle('is-open');
      btn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      if (ans) ans.hidden = !isOpen;
    });
  });
}

export async function initReport() {
  renderDefenseQas();

  // Mobile navigation toggle
  const navBtn = document.getElementById('mobile-nav-toggle');
  const navList = document.getElementById('primary-nav');
  if (navBtn && navList) {
    navBtn.addEventListener('click', () => {
      const open = navList.classList.toggle('is-open');
      navBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    navList.querySelectorAll('a').forEach((a) => {
      a.addEventListener('click', () => {
        navList.classList.remove('is-open');
        navBtn.setAttribute('aria-expanded', 'false');
      });
    });
  }

  try {
    const report = await getReport();
    renderKpisFromReport(report);
    renderTrainingCharts(report.training_curves);
    renderFiguresGallery(report.figures);
    renderErrorCases(report.error_cases);

    let activeTab = 'arch_tok';
    renderReportTab(activeTab, report);

    const tabsEl = document.getElementById('report-tabs');
    if (tabsEl) {
      tabsEl.querySelectorAll('[data-report-tab]').forEach((btn) => {
        btn.addEventListener('click', () => {
          activeTab = btn.getAttribute('data-report-tab');
          tabsEl.querySelectorAll('[data-report-tab]').forEach((b) => {
            const match = b === btn;
            b.classList.toggle('is-active', match);
            b.setAttribute('aria-selected', match ? 'true' : 'false');
          });
          renderReportTab(activeTab, report);
        });
      });
    }
  } catch (err) {
    const banner = document.getElementById('global-error-banner');
    if (banner) {
      banner.hidden = false;
      banner.textContent = `Không thể tải dữ liệu báo cáo (/api/report): ${err.message}`;
    }
  }
}

document.addEventListener('DOMContentLoaded', initReport);
