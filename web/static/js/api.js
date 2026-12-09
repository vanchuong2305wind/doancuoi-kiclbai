/* API client for FastAPI backend endpoints */

const DEFAULT_TIMEOUT_MS = 30000;
const COMPARE_TIMEOUT_MS = 120000;

function formatApiError(status, detail) {
  if (status === 422) {
    return `Dữ liệu đầu vào chưa hợp lệ (HTTP 422): ${detail || 'Vui lòng kiểm tra lại tham số.'}`;
  }
  if (status === 404) {
    return `Không tìm thấy tệp checkpoint hoặc tài nguyên yêu cầu (HTTP 404): ${detail || ''}`;
  }
  if (status >= 500) {
    return `Lỗi xử lý máy chủ nội bộ (HTTP ${status}): ${detail || ''}`;
  }
  return `Yêu cầu thất bại (HTTP ${status}): ${detail || ''}`;
}

async function requestJson(url, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
    });
    let payload = null;
    try {
      payload = await resp.json();
    } catch (_) {
      payload = null;
    }
    if (!resp.ok) {
      const detail =
        payload && typeof payload.detail === 'string'
          ? payload.detail
          : payload && Array.isArray(payload.detail)
          ? payload.detail.map((d) => d.msg || JSON.stringify(d)).join('; ')
          : resp.statusText;
      throw new Error(formatApiError(resp.status, detail));
    }
    return payload;
  } catch (err) {
    if (err && err.name === 'AbortError') {
      throw new Error('Yêu cầu vượt quá thời gian chờ. Vui lòng thử giảm số token tối đa hoặc giải phóng RAM.');
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export function getHealth() {
  return requestJson('/api/health', { method: 'GET' }, DEFAULT_TIMEOUT_MS);
}

export function getReport() {
  return requestJson('/api/report', { method: 'GET' }, DEFAULT_TIMEOUT_MS);
}

export function generate(body) {
  return requestJson(
    '/api/generate',
    { method: 'POST', body: JSON.stringify(body) },
    COMPARE_TIMEOUT_MS
  );
}

export function compare(body) {
  return requestJson(
    '/api/compare',
    { method: 'POST', body: JSON.stringify(body) },
    COMPARE_TIMEOUT_MS
  );
}

export function translate(text) {
  return requestJson(
    '/api/translate',
    { method: 'POST', body: JSON.stringify({ text }) },
    COMPARE_TIMEOUT_MS
  );
}

export function probeGuardrail(body) {
  return requestJson(
    '/api/guardrail/probe',
    { method: 'POST', body: JSON.stringify(body) },
    DEFAULT_TIMEOUT_MS
  );
}

export function unloadMemory() {
  return requestJson('/api/unload', { method: 'POST', body: '{}' }, DEFAULT_TIMEOUT_MS);
}
