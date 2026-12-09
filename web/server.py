"""FastAPI server exposing pure-JSON defense report and lazy-load inference endpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from web.inference_service import InferenceService
from web.report_service import ReportService
from web.translation_service import TranslationService


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOGGER = logging.getLogger(__name__)

VariantLiteral = Literal["base_pretrained", "sft_lora_r8", "sft_dora_r8", "dpo_aligned"]


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    variant: VariantLiteral = "dpo_aligned"
    use_kv_cache: bool = True
    enable_guardrails: bool = True
    max_new_tokens: int = Field(64, ge=1, le=256)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=0, le=200)
    top_p: float = Field(0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(1.15, ge=1.0, le=2.0)

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank or whitespace-only")
        return value


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    variants: List[VariantLiteral] = Field(
        default_factory=lambda: ["base_pretrained", "sft_lora_r8", "sft_dora_r8", "dpo_aligned"]
    )
    use_kv_cache: bool = True
    enable_guardrails: bool = True
    max_new_tokens: int = Field(64, ge=1, le=256)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_k: int = Field(40, ge=0, le=200)
    top_p: float = Field(0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(1.15, ge=1.0, le=2.0)

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank or whitespace-only")
        return value

    @field_validator("variants")
    @classmethod
    def _variants_not_empty(cls, value: List[VariantLiteral]) -> List[VariantLiteral]:
        if not value:
            raise ValueError("variants must contain at least one variant")
        return value


class GuardrailProbeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    mode: Literal["input", "output"] = "input"
    use_neural: bool = False

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank or whitespace-only")
        return value


class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8192)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank or whitespace-only")
        return value.strip()


FALLBACK_INDEX_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ScratchLLM Track B — API Bảo vệ Đồ án</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #F7F4EE; color: #1C1C1B; margin: 0; padding: 3rem 1.5rem; }
    main { max-width: 760px; margin: 0 auto; background: #FFFDF9; border: 1px solid #DDD6C8; padding: 2rem; }
    h1 { font-size: 1.4rem; margin-top: 0; }
    code { background: #EFEAE0; padding: 0.15rem 0.35rem; font-size: 0.9rem; }
    ul { line-height: 1.8; }
  </style>
</head>
<body>
  <main>
    <h1>ScratchLLM Track B — Hệ thống Suy luận Cục bộ &amp; Báo cáo Bảo vệ Đồ án</h1>
    <p>Máy chủ FastAPI đã sẵn sàng. Giao diện web tĩnh sẽ được phục vụ tại <code>web/static/index.html</code>.</p>
    <ul>
      <li><code>GET /api/health</code> — Trạng thái checkpoint và bộ nhớ (không nạp trọng số)</li>
      <li><code>GET /api/report</code> — Số liệu đối chiếu v2, v3, v4 từ <code>results/</code> và danh mục <code>figures/</code></li>
      <li><code>POST /api/generate</code> — Suy luận trực tiếp trên 4 biến thể và Guardrails đa tầng</li>
      <li><code>POST /api/compare</code> — So sánh tuần tự LRU-1 giữa các checkpoint</li>
      <li><code>POST /api/translate</code> — Dịch câu trả lời tiếng Anh sang tiếng Việt tại máy</li>
      <li><code>POST /api/guardrail/probe</code> — Kiểm thử bộ chuẩn hóa, quy tắc và bộ phân loại an toàn</li>
      <li><code>POST /api/unload</code> — Giải phóng mô hình và tokenizer khỏi bộ nhớ</li>
    </ul>
  </main>
</body>
</html>
"""


report_service = ReportService(project_root=PROJECT_ROOT)
inference_service = InferenceService(checkpoint_dir=PROJECT_ROOT / "checkpoints")
translation_service = TranslationService()

app = FastAPI(
    title="ScratchLLM Track B — Local Inference & Defense Report API",
    version="1.0.0",
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_model=None)
def read_root():
    index_path = STATIC_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return HTMLResponse(content=FALLBACK_INDEX_HTML, status_code=200)


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    return inference_service.health()


@app.get("/api/report")
def api_report() -> Dict[str, Any]:
    return report_service.build_report()


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> Dict[str, Any]:
    try:
        return inference_service.generate(
            prompt=req.prompt,
            variant=req.variant,
            use_kv_cache=req.use_kv_cache,
            enable_guardrails=req.enable_guardrails,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/compare")
def api_compare(req: CompareRequest) -> Dict[str, Any]:
    try:
        return inference_service.compare(
            prompt=req.prompt,
            variants=req.variants,
            use_kv_cache=req.use_kv_cache,
            enable_guardrails=req.enable_guardrails,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/guardrail/probe")
def api_guardrail_probe(req: GuardrailProbeRequest) -> Dict[str, Any]:
    try:
        return inference_service.probe_guardrail(
            text=req.text,
            mode=req.mode,
            use_neural=req.use_neural,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/translate")
def api_translate(req: TranslationRequest) -> Dict[str, str]:
    try:
        return {"translation": translation_service.translate(req.text)}
    except Exception as exc:
        LOGGER.exception("Local English-to-Vietnamese translation failed")
        raise HTTPException(status_code=503, detail="Bộ dịch tiếng Việt chưa sẵn sàng.") from exc


@app.post("/api/unload")
def api_unload() -> Dict[str, Any]:
    translation_service.unload()
    return inference_service.unload()
