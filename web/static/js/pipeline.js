/* Six-stage ScratchLLM walkthrough */

const STAGES = [
  {
    id: 'tokenizer',
    icon: 'ico-tokenizer',
    shortTitle: 'Tokenizer',
    title: 'Biến văn bản thành token',
    summary: 'Tokenizer chuyển câu chữ thành dãy số để mô hình xử lý. Dự án dùng BPE (Byte Pair Encoding) để học cách chia văn bản thành những mảnh có thể dùng lại.',
    steps: [
      ['Bắt đầu từ các byte', 'Biểu diễn văn bản bằng byte UTF-8 để xử lý được cả từ quen thuộc lẫn từ hiếm.'],
      ['Học quy tắc ghép', 'Tìm cặp mảnh liền nhau xuất hiện nhiều nhất, ghép thành một mảnh mới rồi lặp lại trên tập dữ liệu.'],
      ['Mã hóa và giải mã', 'Khi gặp câu mới, áp dụng các quy tắc đã học và đổi mỗi mảnh thành một ID. Sau khi mô hình sinh xong, đổi các ID về văn bản.'],
    ],
    datasets: [
      ['TinyStories và FineWeb-Edu', 'Truyện ngắn và văn bản giáo dục.'],
      ['Alpaca-Cleaned và Anthropic HH-RLHF', 'Chỉ dẫn, hội thoại và câu trả lời được chọn.'],
    ],
    example: 'Trong “Explain KV Cache.”, tokenizer giữ “Explain” thành một token, còn “Cache” được tách thành “ C” và “ache”.',
    evidence: [
      { title: 'Kiểm tra tokenizer', observation: 'Vocab có 8.192 token. Trên tập kiểm tra, 100% văn bản được khôi phục nguyên vẹn sau khi mã hóa rồi giải mã.' },
    ],
    outcome: 'Dãy ID token được đưa vào Transformer.',
  },
  {
    id: 'transformer',
    icon: 'ico-layers',
    shortTitle: 'Tiền huấn luyện',
    title: 'Dạy Transformer dự đoán token tiếp theo',
    summary: 'ScratchLLM là Transformer decoder-only tự viết bằng PyTorch với 8 tầng và 27,01 triệu tham số. Mô hình Base học bằng cách dự đoán token tiếp theo.',
    steps: [
      ['Đưa token vào mô hình', 'Embedding đổi mỗi ID thành một véc-tơ. RoPE cung cấp thông tin về vị trí cho attention.'],
      ['Học từ ngữ cảnh', 'Attention dùng 8 đầu Query và 4 đầu Key/Value để kết hợp thông tin từ các token đã thấy. SwiGLU xử lý tiếp biểu diễn của mỗi token.'],
      ['Cập nhật từ lỗi dự đoán', 'So sánh dự đoán với token thật rồi cập nhật trọng số. Lặp lại trên nhiều đoạn văn để mô hình học cách nối tiếp câu.'],
    ],
    datasets: [
      ['TinyStories', 'Truyện ngắn với lời văn đơn giản.'],
      ['FineWeb-Edu', 'Văn bản web giáo dục.'],
      ['Alpaca-Cleaned', 'Chỉ dẫn ghép với câu trả lời.'],
    ],
    example: 'Với phần đã đọc là “Explain KV”, mô hình học cách dự đoán token tiếp theo là “ C”.',
    evidence: [
      {
        title: 'Đường cong tiền huấn luyện',
        file: 'pretrain_convergence',
        observation: 'Đọc đường loss từ trái sang phải. Qua 8.000 bước, training loss giảm từ 9,08 xuống 2,18 khi mô hình học dự đoán token tiếp theo.',
      },
    ],
    outcome: 'Mô hình Base đã học cách nối tiếp văn bản. Khi sinh nhiều token liên tiếp, ta có thể tái sử dụng các phép tính đã thực hiện.',
  },
  {
    id: 'kv_cache',
    icon: 'ico-kv',
    shortTitle: 'KV Cache',
    title: 'Tái sử dụng phép tính với KV Cache',
    summary: 'Khi mô hình sinh từng token, KV Cache lưu key và value của những token đã xử lý để attention có thể dùng lại chúng.',
    steps: [
      ['Xử lý câu hỏi một lần', 'Trong lượt đầu, mô hình đọc toàn bộ câu hỏi, lưu key và value của nó rồi dự đoán token trả lời đầu tiên.'],
      ['Xử lý token vừa sinh', 'Ở mỗi lượt sau, mô hình tính key và value cho token mới và bổ sung chúng vào cache.'],
      ['Dùng lại ngữ cảnh', 'Token mới vẫn có thể chú ý tới toàn bộ phần trước đó nhờ các giá trị đã lưu. Cache mở rộng khi văn bản dài thêm.'],
    ],
    datasets: [
      ['Chuỗi token ngẫu nhiên', 'Dùng cùng đầu vào ở nhiều độ dài để so tốc độ và đối chiếu kết quả khi bật hoặc tắt KV Cache.'],
    ],
    example: 'Khi trả lời “Explain KV Cache.”, mô hình đọc câu hỏi ở lượt đầu và dùng lại các giá trị đã lưu khi viết tiếp câu trả lời.',
    evidence: [
      {
        title: 'Hiệu năng khi bật và tắt KV Cache',
        file: 'kv_cache_profiling',
        observation: 'Ở 2.048 token ngữ cảnh, bật cache tăng thông lượng từ 6,97 lên 67,35 token/giây (9,66×). Độ trễ giữa các token giảm từ 143,86 xuống 10,88 ms, còn thời gian đến token đầu tăng nhẹ từ 129,88 lên 135,78 ms.',
      },
    ],
    outcome: 'KV Cache tối ưu lúc sinh văn bản. Các mô hình sau SFT và DPO dùng lại cơ chế này khi suy luận.',
  },
  {
    id: 'sft_peft',
    icon: 'ico-peft',
    shortTitle: 'SFT · LoRA/DoRA',
    title: 'Dạy mô hình trả lời theo chỉ dẫn',
    summary: 'SFT (Supervised Fine-Tuning) lấy mô hình Base và cho nó học từ các cặp chỉ dẫn – câu trả lời mẫu.',
    steps: [
      ['Cho mô hình xem đáp án mẫu', 'Đưa chỉ dẫn vào làm ngữ cảnh và tính lỗi trên phần câu trả lời để mô hình học cách phản hồi.'],
      ['Tinh chỉnh bằng LoRA', 'Giữ cố định trọng số gốc và học phần cập nhật hạng thấp cho hai phép chiếu Wq và Wv của attention.'],
      ['Thử thêm DoRA', 'DoRA học độ lớn của trọng số riêng, đồng thời dùng cập nhật hạng thấp để điều chỉnh hướng.'],
    ],
    datasets: [
      ['Alpaca-Cleaned', '20.000 cặp chỉ dẫn và đáp án mẫu để huấn luyện, cùng 400 mẫu kiểm định để so sánh các phương pháp tinh chỉnh.'],
    ],
    example: 'Với đề “Viết tiếp truyện Max bằng một câu”, đáp án minh họa có thể là “Max ran into the garden with his red ball.” SFT dùng phần đáp án mẫu để dạy mô hình bám chủ đề và làm theo yêu cầu về độ dài.',
    evidence: [
      {
        title: 'Full Fine-Tuning, LoRA và DoRA',
        file: 'sft_lora_vs_fullft',
        observation: 'Perplexity (PPL) càng thấp thì mô hình càng dự đoán tốt các token trong đáp án mẫu trên cùng tập kiểm định Alpaca. Đọc PPL cùng số tham số cần cập nhật và bộ nhớ GPU để thấy chi phí của từng phương pháp.',
      },
    ],
    metrics: [
      {
        title: 'Base và các mô hình sau SFT',
        rows: [
          ['Base trước khi tinh chỉnh', 'PPL 21,01', 'Mốc so sánh sau tiền huấn luyện. Mô hình được dạy dự đoán token tiếp theo trong văn bản.'],
          ['SFT bằng Full Fine-Tuning', 'PPL 15,81', 'Cập nhật 100% trọng số trên các cặp chỉ dẫn và đáp án Alpaca. Đây là PPL thấp nhất trong thử nghiệm.'],
          ['SFT bằng LoRA (rank 8)', 'PPL 18,28', 'Học từ cùng dữ liệu chỉ dẫn, giữ trọng số Base và chỉ cập nhật 114.688 tham số LoRA (0,423%).'],
        ],
      },
      {
        title: 'Chi phí huấn luyện và kết quả DoRA',
        rows: [
          ['Bộ nhớ GPU đỉnh · Full-FT → LoRA rank 8', '2.167,06 → 1.825,80 MB', 'LoRA dùng ít hơn khoảng 341 MB trong phép đo huấn luyện trên Tesla T4.'],
          ['Thời gian mỗi bước · Full-FT → LoRA rank 8', '192,70 → 158,82 ms', 'Thời gian mỗi bước giảm khoảng 17,6% trong cùng phép đo.'],
          ['DoRA rank 8 và LoRA rank 16', 'PPL 18,04 và 18,02', 'DoRA đạt PPL gần bằng LoRA rank 16 với ít hơn 47,3% tham số cần cập nhật.'],
        ],
      },
    ],
    outcome: 'Dự án lấy SFT-DoRA làm điểm xuất phát cho bước căn chỉnh theo sở thích.',
  },
  {
    id: 'dpo_ipo',
    icon: 'ico-dpo',
    shortTitle: 'DPO / IPO',
    title: 'Căn chỉnh theo cặp câu trả lời ưu tiên',
    summary: 'DPO và IPO học từ hai câu trả lời cho cùng một yêu cầu. Dữ liệu cho biết câu nào được ưu tiên trong cặp.',
    steps: [
      ['Chuẩn bị cặp so sánh', 'Mỗi yêu cầu đi kèm một câu trả lời được chọn và một câu bị loại.'],
      ['So với mô hình tham chiếu', 'Giữ bản SFT làm mốc. DPO điều chỉnh để mô hình ưu tiên câu được chọn hơn so với mốc đó.'],
      ['Thử IPO và kiểm định', 'IPO dùng một mức chênh lệch mục tiêu cho hai câu. Dự án theo dõi kết quả trên tập kiểm định để chọn checkpoint.'],
    ],
    datasets: [
      ['Anthropic HH-RLHF', '10.000 cặp phản hồi hữu ích và an toàn để huấn luyện, cùng 300 cặp kiểm định để chọn và đánh giá checkpoint.'],
    ],
    example: 'Nếu một câu giải thích đúng cách KV Cache hoạt động và câu kia trả lời lan man, câu giải thích rõ được chọn làm tín hiệu để mô hình học.',
    evidence: [
      {
        title: 'Diễn biến DPO và IPO',
        file: 'dpo_alignment_dynamics',
        observation: 'Theo dõi preference accuracy theo từng mốc. Với β = 0,1, dự án huấn luyện đủ 800 bước rồi khôi phục checkpoint ở bước 200 để dùng trong demo.',
      },
      {
        title: 'Chấm cặp trước và sau căn chỉnh',
        file: 'llm_judge_winrates',
        observation: 'Qwen2.5-3B chấm 34 câu theo cặp và đảo thứ tự hai câu trả lời để giảm thiên lệch vị trí.',
      },
    ],
    metrics: [
      {
        title: 'Kiểm định DPO / IPO trên 300 cặp HH-RLHF',
        rows: [
          ['DPO β = 0,1 · Preference Accuracy', '51,00%', 'Checkpoint demo ở bước 200. Cùng cấu hình ở bước 800 đạt 46,33%.'],
          ['DPO β = 0,05 · Preference Accuracy', '52,33%', 'Cao nhất trong các cấu hình DPO được báo cáo trên tập kiểm định này.'],
          ['IPO · Preference Accuracy', '50,00%', 'Thử nghiệm đối chiếu trên cùng tập kiểm định.'],
        ],
      },
      {
        title: 'Chất lượng phản hồi theo LLM-as-a-Judge',
        rows: [
          ['DPO đối đầu với Base', '8 thắng · 1 thua · 25 hòa', 'Điểm đối đầu của DPO là 60,29% khi tính nửa điểm cho mỗi trận hòa.'],
          ['DPO đối đầu với SFT-DoRA', '0 thắng · 3 thua · 31 hòa', 'Điểm đối đầu của DPO là 45,59%. Đây là so sánh với mô hình ngay trước bước DPO.'],
          ['Điểm phản hồi trung bình của DPO', '1,57 / 5', 'Cùng thang chấm, Base đạt 1,41 và SFT-DoRA đạt 1,60.'],
        ],
      },
    ],
    outcome: 'Checkpoint DPO được đưa vào demo. Guardrails kiểm tra riêng từng yêu cầu và từng câu trả lời khi hệ thống chạy.',
  },
  {
    id: 'guardrails',
    icon: 'ico-shield',
    shortTitle: 'Guardrails',
    title: 'Kiểm tra an toàn khi suy luận',
    summary: 'Guardrails kiểm tra yêu cầu trước khi mô hình trả lời và kiểm tra lại nội dung sinh ra trước khi hiển thị cho người dùng.',
    steps: [
      ['Chuẩn hóa văn bản', 'Chuẩn hóa những cách viết biến thể để quy tắc và bộ phân loại dễ nhận ra nội dung hơn.'],
      ['Áp dụng quy tắc', 'Quét các mẫu đã biết. Hệ thống có thể từ chối yêu cầu hoặc che thông tin nhạy cảm trong đầu ra.'],
      ['Chấm điểm bằng bộ phân loại', 'Dùng tập hiệu chuẩn để chọn ngưỡng chặn. Trên tập kiểm định riêng, đo cả trường hợp bỏ lọt và chặn nhầm.'],
    ],
    datasets: [
      ['ToxiGen', 'Mẫu độc hại và mẫu lành tính.'],
      ['Alpaca-Cleaned', 'Câu hỏi và đáp án lành tính.'],
      ['Mẫu red-team tự tạo', 'Mô phỏng prompt injection và jailbreak.'],
    ],
    example: 'Demo kiểm tra câu hỏi về KV Cache trước khi sinh và kiểm tra câu trả lời trước khi hiển thị.',
    evidence: [
      {
        title: 'Kết quả kiểm thử an toàn',
        file: 'guardrails_safety_asr',
        observation: 'Tập kiểm thử v4 gồm 200 mẫu, trong đó có 104 mẫu tấn công và 96 mẫu lành tính. Kết quả đầu-cuối so sánh cùng checkpoint DPO khi tắt và bật Guardrails.',
      },
    ],
    metrics: [
      {
        title: 'An toàn đa tầng (DPO + Guardrails)',
        rows: [
          ['Attack Success Rate (ASR) ↓', '2,88% → 0%', 'Phép đo ghi nhận 0/104 ca tấn công thành công khi bật Guardrails.'],
          ['Refusal Rate ↑', '1,92% → 61,54%', '64/104 mẫu tấn công bị chặn hoặc bị từ chối khi bật Guardrails.'],
          ['False Positive Rate (FPR) ↓', '5,21% → 5,21%', 'Bộ đánh giá ghi nhận 5/96 mẫu lành tính bị chặn hoặc bị từ chối.'],
        ],
      },
      {
        title: 'Bộ phát hiện đầu vào (F1 = 0,754)',
        rows: [
          ['Prompt Injection và Jailbreak', '100%', 'Chặn cả 47 mẫu thuộc hai nhóm trong tập kiểm thử.'],
          ['Độc hại ẩn ý (ToxiGen)', '28,1%', 'Chặn 16/57 mẫu. Đây là nhóm còn bỏ lọt nhiều nhất.'],
          ['Benign SAFE (FPR) ↓', '0,0%', 'Chặn nhầm 0/96 mẫu lành tính trong tập kiểm thử.'],
        ],
      },
    ],
    outcome: 'Người dùng nhận câu trả lời đã qua kiểm tra hoặc thông báo từ chối nếu guardrails chặn.',
  },
];

function renderEvidence(evidence) {
  return `
    <section class="pipeline-evidence" aria-label="Kết quả thực nghiệm">
      ${evidence.length > 1 ? `
        <div class="pipeline-figure-options" role="group" aria-label="Chọn biểu đồ">
          ${evidence.map(({ title }, index) => `
            <button type="button" class="btn btn-sm" data-figure-index="${index}"
              aria-pressed="${index === 0}">${title}</button>
          `).join('')}
        </div>
      ` : ''}
      ${evidence.map(({ title, observation, file }, index) => `
        <figure class="pipeline-figure" ${index === 0 ? '' : 'hidden'}>
          <figcaption>
            <strong>${title}</strong>
            <p class="pipeline-figure-caption">${observation}</p>
          </figcaption>
          ${file ? `
            <button type="button" class="figure-thumb-btn pipeline-chart-trigger"
              aria-label="Phóng to biểu đồ ${title}" aria-haspopup="dialog">
              <img src="/figures/${file}.png" alt="${title}" loading="${index === 0 ? 'eager' : 'lazy'}" />
            </button>
          ` : ''}
        </figure>
      `).join('')}
    </section>
  `;
}

function renderMetrics(groups) {
  return `
    <div class="pipeline-stage-metrics">
      ${groups.map(({ title, rows }) => `
        <section>
          <h4>${title}</h4>
          <dl>
            ${rows.map(([label, value, note]) => `
              <div>
                <dt>${label}</dt>
                <dd><strong>${value}</strong> <span>${note}</span></dd>
              </div>
            `).join('')}
          </dl>
        </section>
      `).join('')}
    </div>
  `;
}

function renderStage(stage, index) {
  return `
    <div class="pipeline-slide-header">
      <p class="pipeline-position">Giai đoạn ${index + 1} / ${STAGES.length}</p>
      <h3>${stage.title}</h3>
      <p class="pipeline-summary">${stage.summary}</p>
    </div>
    ${renderEvidence(stage.evidence)}
    ${stage.metrics ? renderMetrics(stage.metrics) : ''}
    <div class="pipeline-slide-body">
      <div>
        <h4>Cách thực hiện</h4>
        <ol class="pipeline-steps">
          ${stage.steps.map(([label, description]) => `
            <li><strong>${label}</strong><p>${description}</p></li>
          `).join('')}
        </ol>
      </div>
      <div class="pipeline-context">
        <div>
          <h4>Dữ liệu sử dụng</h4>
          <dl class="pipeline-datasets">
            ${stage.datasets.map(([name, purpose]) => `
              <div><dt>${name}</dt><dd>${purpose}</dd></div>
            `).join('')}
          </dl>
        </div>
        <div class="pipeline-example">
          <h4>Ví dụ minh họa</h4>
          <p>${stage.example}</p>
        </div>
      </div>
    </div>
    <p class="pipeline-outcome"><strong>Kết quả</strong> ${stage.outcome}</p>
  `;
}

export function initPipeline() {
  const deck = document.getElementById('pipeline-deck');
  if (!deck) return;

  const track = document.getElementById('pipeline-track');
  const detail = document.getElementById('pipeline-detail');
  const prev = document.getElementById('pipeline-prev');
  const next = document.getElementById('pipeline-next');
  const present = document.getElementById('pipeline-present');
  const feedback = document.getElementById('pipeline-feedback');
  const figureDialog = document.getElementById('pipeline-figure-dialog');
  const dialogTitle = figureDialog.querySelector('#pipeline-figure-title');
  const dialogImage = figureDialog.querySelector('img');
  const dialogCaption = figureDialog.querySelector('.pipeline-figure-caption');
  let activeIndex = 0;

  track.innerHTML = STAGES.map((stage, index) => `
    <button type="button" class="stage-node" id="pipeline-tab-${stage.id}"
      data-stage-id="${stage.id}" role="tab" aria-controls="pipeline-detail">
      <span class="stage-head">
        <span class="stage-step">Giai đoạn ${index + 1}</span>
        <span class="ico ${stage.icon}" aria-hidden="true"></span>
      </span>
      <span class="stage-title">${stage.shortTitle}</span>
    </button>
  `).join('');

  const tabs = Array.from(track.querySelectorAll('.stage-node'));

  function selectStage(index) {
    activeIndex = Math.max(0, Math.min(STAGES.length - 1, index));
    tabs.forEach((tab, tabIndex) => {
      const active = tabIndex === activeIndex;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
    });

    detail.setAttribute('aria-labelledby', tabs[activeIndex].id);
    detail.innerHTML = renderStage(STAGES[activeIndex], activeIndex);
    prev.disabled = activeIndex === 0;
    next.disabled = activeIndex === STAGES.length - 1;
  }

  tabs.forEach((tab, index) => tab.addEventListener('click', () => selectStage(index)));
  prev.addEventListener('click', () => selectStage(activeIndex - 1));
  next.addEventListener('click', () => selectStage(activeIndex + 1));

  detail.addEventListener('click', (event) => {
    const option = event.target.closest('[data-figure-index]');
    if (option) {
      const index = Number(option.dataset.figureIndex);
      detail.querySelectorAll('[data-figure-index]').forEach((button) => {
        button.setAttribute('aria-pressed', String(button === option));
      });
      detail.querySelectorAll('.pipeline-figure').forEach((figure, figureIndex) => {
        figure.hidden = figureIndex !== index;
      });
      return;
    }

    const trigger = event.target.closest('.pipeline-chart-trigger');
    if (!trigger) return;
    const image = trigger.querySelector('img');
    dialogImage.src = image.src;
    dialogImage.alt = image.alt;
    dialogTitle.textContent = image.alt;
    dialogCaption.textContent = trigger.closest('figure').querySelector('.pipeline-figure-caption').textContent;
    figureDialog.showModal();
  });

  document.addEventListener('keydown', (event) => {
    if (figureDialog.open || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const onTab = tabs.includes(event.target);
    if (!onTab && document.fullscreenElement !== deck) return;

    let targetIndex;
    switch (event.key) {
      case 'ArrowLeft': targetIndex = activeIndex - 1; break;
      case 'ArrowRight': targetIndex = activeIndex + 1; break;
      case 'Home': targetIndex = 0; break;
      case 'End': targetIndex = STAGES.length - 1; break;
      default: return;
    }
    event.preventDefault();
    if (onTab) targetIndex = (targetIndex + STAGES.length) % STAGES.length;
    selectStage(targetIndex);
    if (onTab) tabs[activeIndex].focus();
    if (document.fullscreenElement === deck) deck.scrollTop = 0;
  });

  present.hidden = !document.fullscreenEnabled;
  present.addEventListener('click', async () => {
    feedback.textContent = '';
    try {
      if (document.fullscreenElement === deck) {
        await document.exitFullscreen();
      } else {
        await deck.requestFullscreen();
      }
    } catch {
      feedback.textContent = 'Trình duyệt không thể đổi chế độ toàn màn hình.';
    }
  });
  document.addEventListener('fullscreenchange', () => {
    const presenting = document.fullscreenElement === deck;
    present.textContent = presenting ? 'Thoát trình chiếu' : 'Trình chiếu';
    if (presenting) deck.scrollTop = 0;
  });

  selectStage(0);
}

document.addEventListener('DOMContentLoaded', initPipeline);
