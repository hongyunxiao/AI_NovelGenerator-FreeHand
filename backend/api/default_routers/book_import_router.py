"""TXT 一键拆书导入预览与落库 HTTP 路由。"""

from __future__ import annotations

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from backend.api.error_protocol import (
    DomainApiError,
    api_http_exception,
    exception_to_error,
)
from backend.db.errors import (
    DuplicateKeyError,
    IdempotencyConflictError,
    InvalidIdError,
    NotFoundError,
    TransactionNotSupportedError,
    VersionConflictError,
)
from backend.services.novel.book_import_contract import (
    BookImportAnalysisMode,
    BookImportApplyRequestV1,
    BookImportApplyResponseV1,
    BookImportPreviewResponseV1,
    BookImportPreviewTextRequestV1,
)
from backend.services.novel.book_import_service import book_import_service
from backend.services.novel.txt_parser_service import ExtractMode

router = APIRouter(prefix="/api/book-import", tags=["book-import"])

_EXPECTED_ERRORS = (
    DomainApiError,
    DuplicateKeyError,
    IdempotencyConflictError,
    InvalidIdError,
    NotFoundError,
    TransactionNotSupportedError,
    VersionConflictError,
    TypeError,
    ValueError,
)


def _to_http_exception(exc: Exception) -> HTTPException:
    if isinstance(exc, TransactionNotSupportedError):
        return api_http_exception(
            status_code=503,
            code="BOOK_IMPORT_TRANSACTION_REQUIRED",
            message="TXT 拆书落库需要启用 MongoDB 副本集事务支持",
        )
    status, code, message, field_errors, details = exception_to_error(exc)
    return api_http_exception(
        status_code=status,
        code=code,
        message=message,
        field_errors=field_errors,
        details=details,
    )


@router.post("/preview", response_model=BookImportPreviewResponseV1)
async def preview_txt_upload(
    file: UploadFile = File(...),
    extract_mode: ExtractMode = Form(default="full"),
    tail_chapter_count: int = Form(default=20, ge=1, le=500),
    range_start: int | None = Form(default=None, ge=1),
    range_end: int | None = Form(default=None, ge=1),
    chapters_per_arc: int = Form(default=10, ge=1, le=200),
    chapters_per_scene: int = Form(default=5, ge=1, le=100),
    enable_weak_headings: bool = Form(default=False),
    analysis_mode: BookImportAnalysisMode = Form(default="ai_freehand"),
    provider_name: str | None = Form(default=None),
    max_ai_chars: int = Form(default=36_000, ge=4_000, le=120_000),
) -> BookImportPreviewResponseV1:
    """上传 .txt 文件并生成可编辑的拆书预览（支持 FreeHand 单次 AI 提取或免 AI 极速规则解析）。"""
    try:
        filename = (file.filename or "imported.txt").strip() or "imported.txt"
        raw_bytes = await file.read()
        return await book_import_service.preview_bytes(
            raw_bytes,
            filename=filename,
            extract_mode=extract_mode,
            tail_chapter_count=tail_chapter_count,
            range_start=range_start,
            range_end=range_end,
            chapters_per_arc=chapters_per_arc,
            chapters_per_scene=chapters_per_scene,
            enable_weak_headings=enable_weak_headings,
            analysis_mode=analysis_mode,
            provider_name=(provider_name or "").strip() or None,
            max_ai_chars=max_ai_chars,
        )
    except _EXPECTED_ERRORS as exc:
        raise _to_http_exception(exc) from exc


@router.post("/preview-text", response_model=BookImportPreviewResponseV1)
async def preview_txt_raw(req: BookImportPreviewTextRequestV1) -> BookImportPreviewResponseV1:
    """通过 JSON 提交纯文本并生成拆书预览（适合直接粘贴片段或自动化调用）。"""
    try:
        return await book_import_service.preview_text(
            req.content,
            filename=req.filename,
            extract_mode=req.extract_mode,
            tail_chapter_count=req.tail_chapter_count,
            range_start=req.range_start,
            range_end=req.range_end,
            chapters_per_arc=req.chapters_per_arc,
            chapters_per_scene=req.chapters_per_scene,
            enable_weak_headings=req.enable_weak_headings,
            analysis_mode=req.analysis_mode,
            provider_name=(req.provider_name or "").strip() or None,
            max_ai_chars=req.max_ai_chars,
        )
    except _EXPECTED_ERRORS as exc:
        raise _to_http_exception(exc) from exc


@router.get("/preview/{preview_id}", response_model=BookImportPreviewResponseV1)
async def get_txt_preview(preview_id: str) -> BookImportPreviewResponseV1:
    """读取已缓存的拆书预览结果。"""
    try:
        return await book_import_service.get_preview(preview_id)
    except _EXPECTED_ERRORS as exc:
        raise _to_http_exception(exc) from exc


@router.delete("/preview/{preview_id}")
async def cancel_txt_preview(preview_id: str) -> dict[str, bool]:
    """放弃并释放缓存中的拆书预览。"""
    deleted = await book_import_service.delete_preview(preview_id)
    return {"deleted": deleted}


@router.post("/apply", response_model=BookImportApplyResponseV1)
async def apply_txt_import(
    req: BookImportApplyRequestV1,
    idempotency_key: str = Header(..., alias="Idempotency-Key"),
) -> BookImportApplyResponseV1:
    """确认预览结果并按官方事务/事实契约一键创建完整小说、实体与章节目录。"""
    try:
        return await book_import_service.apply_import(
            req,
            idempotency_key=idempotency_key,
        )
    except _EXPECTED_ERRORS as exc:
        raise _to_http_exception(exc) from exc
