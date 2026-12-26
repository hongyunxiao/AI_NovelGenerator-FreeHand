"""TXT 拆书导入预览缓存与基于官方领域服务的事务落库编排器。"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any

from backend.api.error_protocol import DomainApiError
from backend.db.transaction import run_mongo_write_unit
from backend.llm.schemas.location_pydantic import LocationCreateV1
from backend.services.llm.novel_generation_contract import NovelCreateFieldsV1
from backend.services.novel.arc_contract import ArcCreateV1, ArcPlanningV1
from backend.services.novel.arc_service import ArcService
from backend.services.novel.book_import_contract import (
    BookImportAIExtractionV1,
    BookImportAnalysisMode,
    BookImportApplyRequestV1,
    BookImportApplyResponseV1,
    BookImportChapterPreviewV1,
    BookImportPreviewResponseV1,
    BookImportVolumePreviewV1,
    BookImportWarningV1,
)
from backend.services.novel.book_import_extractor import (
    extract_book_metadata,
    normalize_extraction_for_readiness,
)
from backend.services.novel.chapter_contract import ChapterCreateV2, ChapterPlanV2
from backend.services.novel.chapter_service import ChapterService
from backend.services.novel.character_fact_service import (
    confirm_character_facts,
    preview_character_facts,
)
from backend.services.novel.faction_fact_service import (
    confirm_faction_facts,
    preview_faction_facts,
)
from backend.services.novel.foreshadowing_contract import (
    ForeshadowingCreateV1,
    ForeshadowingPositionV1,
)
from backend.services.novel.foreshadowing_service import ForeshadowingService
from backend.services.novel.initialization_readiness_service import (
    InitializationReadinessService,
)
from backend.services.novel.item_fact_service import (
    confirm_item_facts,
    preview_item_facts,
)
from backend.services.novel.location_service import LocationService
from backend.services.novel.novel_service import NovelService
from backend.services.novel.scene_contract import SceneCreateV1, ScenePlanningV1
from backend.services.novel.scene_service import SceneService
from backend.services.novel.txt_parser_service import (
    ExtractMode,
    ParsedChapter,
    ParsedTxtBook,
    ParsedVolumeGroup,
    txt_parser_service,
)
from backend.services.novel.volume_service import VolumeService
from backend.services.novel.world_rule_service import WorldRuleService

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB
PREVIEW_TTL_SECONDS = 3600  # 1 小时自动过期
MAX_CACHED_PREVIEWS = 24
CHAPTER_BATCH_SIZE = 50


def _derive_key(base_key: str, step: str) -> str:
    """从调用方 Idempotency-Key 确定性派生每步子幂等键，保证安全重试。"""
    digest = hashlib.sha256(f"txt-import:{base_key}:{step}".encode("utf-8")).hexdigest()[:40]
    return f"imp-{digest}"


def _clean_unique_list(values: list[str], *, max_items: int, max_len: int = 80) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = str(raw).strip()[:max_len]
        if item and item not in seen:
            seen.add(item)
            result.append(item)
            if len(result) >= max_items:
                break
    return result


def _nfkc_strip(value: str, *, max_len: int = 80) -> str:
    return unicodedata.normalize("NFKC", value or "").strip()[:max_len]


@dataclass
class _CachedImportPreview:
    preview_id: str
    created_at: float
    parsed: ParsedTxtBook
    extract_mode: ExtractMode
    analysis_mode: BookImportAnalysisMode
    chapters_per_arc: int
    chapters_per_scene: int
    response: BookImportPreviewResponseV1
    apply_results_by_key: dict[str, BookImportApplyResponseV1] = field(default_factory=dict)


class BookImportService:
    """协调 TXT 解析预览缓存与基于官方严格领域服务的一键落库。"""

    def __init__(self) -> None:
        self._cache: dict[str, _CachedImportPreview] = {}
        self._lock = asyncio.Lock()

    def _evict_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [
            pid for pid, entry in self._cache.items()
            if now - entry.created_at > PREVIEW_TTL_SECONDS
        ]
        for pid in expired:
            self._cache.pop(pid, None)
        while len(self._cache) >= MAX_CACHED_PREVIEWS:
            oldest = min(self._cache.values(), key=lambda e: e.created_at)
            self._cache.pop(oldest.preview_id, None)

    async def preview_bytes(
        self,
        content: bytes,
        *,
        filename: str,
        extract_mode: ExtractMode = "full",
        tail_chapter_count: int = 20,
        range_start: int | None = None,
        range_end: int | None = None,
        chapters_per_arc: int = 10,
        chapters_per_scene: int = 5,
        enable_weak_headings: bool = False,
        analysis_mode: BookImportAnalysisMode = "ai_freehand",
        provider_name: str | None = None,
        max_ai_chars: int = 36_000,
        llm_service: Any | None = None,
    ) -> BookImportPreviewResponseV1:
        """解析上传的 TXT 字节流，运行可选 FreeHand AI 提取，并缓存预览供确认导入。"""
        if len(content) > MAX_UPLOAD_BYTES:
            raise DomainApiError(
                "BOOK_IMPORT_FILE_TOO_LARGE",
                f"TXT 文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 限制",
                status_code=422,
            )
        parsed = txt_parser_service.parse_bytes(
            content,
            filename=filename,
            extract_mode=extract_mode,
            tail_chapter_count=tail_chapter_count,
            range_start=range_start,
            range_end=range_end,
            chapters_per_arc=chapters_per_arc,
            chapters_per_scene=chapters_per_scene,
            enable_weak_headings=enable_weak_headings,
        )
        return await self._build_and_cache_preview(
            parsed,
            extract_mode=extract_mode,
            analysis_mode=analysis_mode,
            chapters_per_arc=chapters_per_arc,
            chapters_per_scene=chapters_per_scene,
            provider_name=provider_name,
            max_ai_chars=max_ai_chars,
            llm_service=llm_service,
        )

    async def preview_text(
        self,
        raw_text: str,
        *,
        filename: str = "pasted_novel.txt",
        extract_mode: ExtractMode = "full",
        tail_chapter_count: int = 20,
        range_start: int | None = None,
        range_end: int | None = None,
        chapters_per_arc: int = 10,
        chapters_per_scene: int = 5,
        enable_weak_headings: bool = False,
        analysis_mode: BookImportAnalysisMode = "ai_freehand",
        provider_name: str | None = None,
        max_ai_chars: int = 36_000,
        llm_service: Any | None = None,
    ) -> BookImportPreviewResponseV1:
        """解析直接提交的纯文本并缓存拆书预览。"""
        parsed = txt_parser_service.parse_text(
            raw_text,
            filename=filename,
            encoding="utf-8",
            extract_mode=extract_mode,
            tail_chapter_count=tail_chapter_count,
            range_start=range_start,
            range_end=range_end,
            chapters_per_arc=chapters_per_arc,
            chapters_per_scene=chapters_per_scene,
            enable_weak_headings=enable_weak_headings,
        )
        return await self._build_and_cache_preview(
            parsed,
            extract_mode=extract_mode,
            analysis_mode=analysis_mode,
            chapters_per_arc=chapters_per_arc,
            chapters_per_scene=chapters_per_scene,
            provider_name=provider_name,
            max_ai_chars=max_ai_chars,
            llm_service=llm_service,
        )

    async def _build_and_cache_preview(
        self,
        parsed: ParsedTxtBook,
        *,
        extract_mode: ExtractMode,
        analysis_mode: BookImportAnalysisMode,
        chapters_per_arc: int,
        chapters_per_scene: int,
        provider_name: str | None,
        max_ai_chars: int,
        llm_service: Any | None,
    ) -> BookImportPreviewResponseV1:
        if not parsed.selected_chapters:
            raise DomainApiError(
                "BOOK_IMPORT_EMPTY_CONTENT",
                "未能从 TXT 中解析出任何有效章节正文，请检查文件内容或截取范围。",
                status_code=422,
            )

        extraction, used_ai, ai_warnings = await extract_book_metadata(
            parsed,
            analysis_mode=analysis_mode,
            provider_name=provider_name,
            max_ai_chars=max_ai_chars,
            llm_service=llm_service,
        )
        all_warnings = [
            BookImportWarningV1(code=w.code, message=w.message, level=w.level)
            for w in parsed.warnings
        ] + ai_warnings

        preview_id = uuid.uuid4().hex
        vol_previews = [
            BookImportVolumePreviewV1(
                order_index=vol.order_index,
                title=vol.title,
                arc_count=len(vol.arcs),
                scene_count=sum(len(a.scenes) for a in vol.arcs),
                chapter_count=vol.chapter_count,
                word_count=vol.word_count,
            )
            for vol in parsed.volumes
        ]
        ch_previews = [
            BookImportChapterPreviewV1(
                source_index=ch.source_index,
                volume_index=ch.volume_index,
                volume_title=ch.volume_title,
                title=ch.title,
                word_count=ch.word_count,
                head_excerpt=ch.content[:180],
                tail_excerpt=ch.content[-180:] if len(ch.content) > 180 else ch.content,
            )
            for ch in parsed.selected_chapters
        ]

        response = BookImportPreviewResponseV1(
            preview_id=preview_id,
            filename=parsed.filename,
            encoding=parsed.encoding,
            extract_mode=extract_mode,
            analysis_mode=analysis_mode,
            used_ai_extraction=used_ai,
            used_fallback_split=parsed.used_fallback_split,
            total_detected_chapters=parsed.total_detected_chapters,
            selected_chapter_count=len(parsed.selected_chapters),
            total_selected_words=parsed.total_selected_words,
            volumes=vol_previews,
            chapters=ch_previews,
            extraction=extraction,
            warnings=all_warnings,
        )
        async with self._lock:
            self._evict_expired_locked()
            self._cache[preview_id] = _CachedImportPreview(
                preview_id=preview_id,
                created_at=time.monotonic(),
                parsed=parsed,
                extract_mode=extract_mode,
                analysis_mode=analysis_mode,
                chapters_per_arc=chapters_per_arc,
                chapters_per_scene=chapters_per_scene,
                response=response,
            )
        return response

    async def get_preview(self, preview_id: str) -> BookImportPreviewResponseV1:
        async with self._lock:
            self._evict_expired_locked()
            entry = self._cache.get(preview_id)
            if entry is None:
                raise DomainApiError(
                    "BOOK_IMPORT_PREVIEW_NOT_FOUND",
                    "拆书预览已过期或不存在，请重新上传 TXT 解析。",
                    status_code=404,
                )
            return entry.response

    async def delete_preview(self, preview_id: str) -> bool:
        async with self._lock:
            return self._cache.pop(preview_id, None) is not None

    async def apply_import(
        self,
        req: BookImportApplyRequestV1,
        *,
        idempotency_key: str,
    ) -> BookImportApplyResponseV1:
        """按严格官方领域契约把预览拆书结果一次性落库并解锁续写就绪态。"""
        if not idempotency_key or not idempotency_key.strip():
            raise DomainApiError(
                "IDEMPOTENCY_KEY_REQUIRED",
                "导入落库必须携带 Idempotency-Key 请求头",
                status_code=400,
            )

        async with self._lock:
            self._evict_expired_locked()
            entry = self._cache.get(req.preview_id)
            if entry is None:
                raise DomainApiError(
                    "BOOK_IMPORT_PREVIEW_NOT_FOUND",
                    "拆书预览已过期或不存在，请重新上传 TXT 解析。",
                    status_code=404,
                )
            if idempotency_key in entry.apply_results_by_key:
                return entry.apply_results_by_key[idempotency_key]

        excluded = set(req.excluded_source_indices)
        kept_chapters: list[ParsedChapter] = [
            ch for ch in entry.parsed.selected_chapters if ch.source_index not in excluded
        ]
        if not kept_chapters:
            raise DomainApiError(
                "BOOK_IMPORT_NO_CHAPTERS_SELECTED",
                "排除指定章节后未剩余任何可导入章节，请至少保留 1 章。",
                status_code=422,
            )

        volumes: list[ParsedVolumeGroup] = txt_parser_service.group_chapters_into_hierarchy(
            kept_chapters,
            chapters_per_arc=entry.chapters_per_arc,
            chapters_per_scene=entry.chapters_per_scene,
        )
        extraction = (
            normalize_extraction_for_readiness(req.extraction, entry.parsed)
            if req.ensure_writing_ready
            else req.extraction
        )
        apply_warnings: list[BookImportWarningV1] = list(entry.response.warnings)

        # 1. 通过 NovelService 官方接口创建小说
        novel_fields = NovelCreateFieldsV1.model_validate(
            {
                "title": extraction.novel.title,
                "subtitle": extraction.novel.subtitle or None,
                "genre": extraction.novel.genre,
                "tags": _clean_unique_list(extraction.novel.tags, max_items=10, max_len=50),
                "introduction": extraction.novel.introduction or None,
                "summary": extraction.novel.summary or None,
                "core_seed": extraction.novel.core_seed or None,
                "worldview": extraction.novel.worldview or None,
                "writing_style": extraction.novel.writing_style or None,
                "narrative_pov": extraction.novel.narrative_pov or None,
                "era_background": extraction.novel.era_background or None,
                "plot": extraction.novel.plot or None,
                "tone": extraction.novel.tone or None,
                "target_audience": extraction.novel.target_audience or None,
                "core_idea": extraction.novel.core_idea or None,
                "number_of_chapters": max(extraction.novel.number_of_chapters, len(kept_chapters) + 1),
                "words_per_chapter": extraction.novel.words_per_chapter,
            }
        )
        novel_doc = await NovelService.create_manual_novel(
            {"request_type": "manual", **novel_fields.model_dump(mode="json")},
            idempotency_key=_derive_key(idempotency_key, "novel"),
        )
        novel_id = str(novel_doc["_id"])
        book_start_position = {
            "version": 1,
            "intent": "book_start",
            "target_type": "novel",
            "target_id": novel_id,
        }
        author_source = {"kind": "author", "note": f"TXT 拆书导入确认（来源：{entry.parsed.filename}）"}

        # 2. 通过势力事实契约创建核心势力（解锁 InitializationReadiness.core_factions）
        faction_name_to_id: dict[str, str] = {}
        factions_created = 0
        for idx, fac in enumerate(extraction.factions):
            clean_name = _nfkc_strip(fac.name, max_len=80)
            if not clean_name or clean_name.casefold() in faction_name_to_id:
                continue
            after_values = {
                "faction_type": fac.faction_type[:80],
                "positioning": fac.positioning[:500],
                "organization_style": fac.organization_style[:300],
                "core_values": _clean_unique_list(fac.core_values, max_items=6, max_len=80),
                "is_public": bool(fac.is_public),
                "actual_goal": fac.actual_goal[:1000],
                "public_stance": fac.public_stance[:1000],
                "power_level": int(fac.power_level),
                "resources": _clean_unique_list(fac.resources, max_items=10, max_len=80),
                "influence_scope": fac.influence_scope[:1000],
                "story_status": fac.story_status,
            }
            fields_list = list(after_values.keys())
            try:
                preview = await preview_faction_facts(
                    novel_id,
                    {
                        "operation": "create",
                        "target": {
                            "candidate": {
                                "name": clean_name,
                                "level_type": "core",
                                "conflict_with_mainline": fac.conflict_with_mainline[:600],
                            }
                        },
                        "position": book_start_position,
                        "source": author_source,
                        "fields": fields_list,
                        "references": [],
                    },
                )
                confirmed = await confirm_faction_facts(
                    novel_id,
                    {
                        "operation": "create",
                        "basis": preview["basis"],
                        "after": after_values,
                        "confirmed": True,
                    },
                    idempotency_key=_derive_key(idempotency_key, f"faction:{idx}"),
                )
                fac_id = str(confirmed.get("faction_id") or confirmed.get("record", {}).get("faction_id") or "")
                if fac_id:
                    faction_name_to_id[clean_name.casefold()] = fac_id
                factions_created += 1
            except Exception as exc:
                logger.warning("拆书导入势力《%s》跳过：%s", clean_name, exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="faction_import_skipped",
                        message=f"势力《{clean_name}》写入跳过：{exc}",
                        level="warning",
                    )
                )

        # 3. 通过人物事实契约创建主角与核心角色（解锁 InitializationReadiness.protagonist）
        char_name_to_id: dict[str, str] = {}
        protagonist_char_id: str | None = None
        characters_created = 0
        for idx, ch in enumerate(extraction.characters):
            clean_name = _nfkc_strip(ch.name, max_len=80)
            if not clean_name or clean_name.casefold() in char_name_to_id:
                continue
            after_values: dict[str, Any] = {
                "gender": (ch.gender or "未知")[:80],
                "age_group": (ch.age_group or "青年")[:80],
                "race": (ch.race or "人类")[:80],
                "identity": (ch.identity or "原著登场角色")[:500],
                "appearance": (ch.appearance or "详见原著正文描写")[:1000],
                "personality": (ch.personality or "性格鲜明")[:1000],
                "core_desire": (ch.core_desire or "推进主线目标")[:1000],
                "core_fear": (ch.core_fear or "功败垂成")[:1000],
                "strengths": _clean_unique_list(ch.strengths, max_items=8, max_len=80),
                "weaknesses": _clean_unique_list(ch.weaknesses, max_items=8, max_len=80),
                "abilities": _clean_unique_list(ch.abilities, max_items=8, max_len=80),
                "psychological_state": ch.psychological_state[:1000],
                "public_state": ch.public_state[:1000],
                "hidden_state": ch.hidden_state[:1000],
                "actual_goal": ch.actual_goal[:1000],
            }
            fields_list = list(after_values.keys())
            candidate_payload: dict[str, Any] = {
                "name": clean_name,
                "aliases": _clean_unique_list(ch.aliases, max_items=6, max_len=80),
                "role_type": ch.role_type,
                "importance_level": ch.importance_level,
                "is_core_character": bool(ch.is_core_character or ch.role_type == "protagonist"),
                "conflict_with_mainline": ch.conflict_with_mainline[:1000],
                "growth_direction": ch.growth_direction[:1000],
                "story_function": ch.story_function[:1000],
                "sort_order": (idx + 1) * 10,
            }
            try:
                preview = await preview_character_facts(
                    novel_id,
                    {
                        "operation": "create",
                        "target": {"candidate": candidate_payload},
                        "position": book_start_position,
                        "source": author_source,
                        "fields": fields_list,
                        "references": [],
                    },
                )
                confirmed = await confirm_character_facts(
                    novel_id,
                    {
                        "operation": "create",
                        "basis": preview["basis"],
                        "after": after_values,
                        "confirmed": True,
                    },
                    idempotency_key=_derive_key(idempotency_key, f"character:{idx}"),
                )
                char_id = str(confirmed.get("character_id") or confirmed.get("record", {}).get("character_id") or "")
                if char_id:
                    char_name_to_id[clean_name.casefold()] = char_id
                    if ch.role_type == "protagonist" and protagonist_char_id is None:
                        protagonist_char_id = char_id
                characters_created += 1
            except Exception as exc:
                logger.warning("拆书导入人物《%s》跳过：%s", clean_name, exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="character_import_skipped",
                        message=f"人物《{clean_name}》写入跳过：{exc}",
                        level="warning",
                    )
                )

        # 4. 创建地点（官方 LocationService）
        locations_created = 0
        seen_locations: set[str] = set()
        for idx, loc in enumerate(extraction.locations):
            clean_name = _nfkc_strip(loc.name, max_len=80)
            if not clean_name or clean_name.casefold() in seen_locations:
                continue
            seen_locations.add(clean_name.casefold())
            try:
                loc_req = LocationCreateV1(
                    name=clean_name,
                    location_type=(loc.location_type or "核心场景")[:40],
                    description=(loc.description or clean_name)[:2000],
                    environment=loc.environment[:1000],
                    atmosphere=loc.atmosphere[:1000],
                    story_function=loc.story_function[:1000],
                )
                await LocationService.create_location(
                    novel_id,
                    loc_req,
                    idempotency_key=_derive_key(idempotency_key, f"location:{idx}"),
                )
                locations_created += 1
            except Exception as exc:
                logger.warning("拆书导入地点《%s》跳过：%s", clean_name, exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="location_import_skipped",
                        message=f"地点《{clean_name}》写入跳过：{exc}",
                        level="warning",
                    )
                )

        # 5. 创建世界规则（官方 WorldRuleService）
        world_rules_created = 0
        seen_rules: set[str] = set()
        for idx, rule in enumerate(extraction.world_rules):
            clean_name = _nfkc_strip(rule.name, max_len=80)
            if not clean_name or clean_name.casefold() in seen_rules:
                continue
            seen_rules.add(clean_name.casefold())
            try:
                await WorldRuleService.create_world_rule(
                    novel_id,
                    {
                        "name": clean_name,
                        "category": (rule.category or "核心法则")[:40],
                        "statement": (rule.statement or clean_name)[:2000],
                        "scope_type": "global",
                        "scope_entity_ids": [],
                        "enforcement": rule.enforcement[:1000],
                        "exceptions": [],
                        "costs_and_consequences": _clean_unique_list(
                            rule.costs_and_consequences, max_items=6, max_len=200
                        ),
                        "priority": int(rule.priority),
                        "tags": [],
                    },
                    idempotency_key=_derive_key(idempotency_key, f"world_rule:{idx}"),
                )
                world_rules_created += 1
            except Exception as exc:
                logger.warning("拆书导入世界规则《%s》跳过：%s", clean_name, exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="world_rule_import_skipped",
                        message=f"世界规则《{clean_name}》写入跳过：{exc}",
                        level="warning",
                    )
                )

        # 6. 通过物品事实契约创建关键道具
        items_created = 0
        seen_items: set[str] = set()
        for idx, item in enumerate(extraction.items):
            clean_name = _nfkc_strip(item.name, max_len=80)
            if not clean_name or clean_name.casefold() in seen_items:
                continue
            seen_items.add(clean_name.casefold())
            owner_key = _nfkc_strip(item.owner_character_name, max_len=80).casefold()
            owner_char_id = char_name_to_id.get(owner_key) if owner_key else None
            lifecycle = item.lifecycle_status
            if lifecycle in {"destroyed", "consumed"}:
                owner_char_id = None
            elif lifecycle == "held" and owner_char_id is None:
                lifecycle = "available"
            ref_selection = {
                "owner_character_id": owner_char_id,
                "controlling_faction_id": None,
                "current_location_id": None,
            }
            try:
                preview = await preview_item_facts(
                    novel_id,
                    {
                        "operation": "create",
                        "candidate": {
                            "name": clean_name,
                            "item_type": (item.item_type or "关键物件")[:40],
                            "description": (item.description or clean_name)[:2000],
                            "story_function": item.story_function[:1000],
                        },
                        "position": book_start_position,
                        "source": author_source,
                        "reference_selection": ref_selection,
                    },
                )
                await confirm_item_facts(
                    novel_id,
                    {
                        "operation": "create",
                        "basis": preview["basis"],
                        "after": {
                            "lifecycle_status": lifecycle,
                            "owner_character_id": owner_char_id,
                            "controlling_faction_id": None,
                            "current_location_id": None,
                        },
                        "confirmed": True,
                    },
                    idempotency_key=_derive_key(idempotency_key, f"item:{idx}"),
                )
                items_created += 1
            except Exception as exc:
                logger.warning("拆书导入物品《%s》跳过：%s", clean_name, exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="item_import_skipped",
                        message=f"物品《{clean_name}》写入跳过：{exc}",
                        level="warning",
                    )
                )

        # 7. 创建 卷 -> 篇章 -> 场景 -> 章节（每卷带完整合法 VolumePlanningV1 通过 require_volume_ready）
        volumes_created = 0
        arcs_created = 0
        scenes_created = 0
        chapters_created = 0
        total_words_written = 0
        last_volume_id: str | None = None
        last_arc_id: str | None = None
        last_scene_id: str | None = None
        last_imported_chapter_id: str | None = None

        vplan = extraction.volume_plan
        avg_words = max(500, extraction.novel.words_per_chapter)

        for v_idx, vol_group in enumerate(volumes, start=1):
            is_last_vol = v_idx == len(volumes)
            target_ch_count = max(1, min(1000, vol_group.chapter_count + (20 if is_last_vol else 0)))
            target_word_count = max(1000, min(10_000_000, max(vol_group.word_count, target_ch_count * avg_words)))

            vol_doc = await VolumeService.create_volume(
                {
                    "novel_id": novel_id,
                    "title": vol_group.title[:120],
                    "subtitle": f"TXT 导入卷 {v_idx}",
                    "summary": f"共导入 {vol_group.chapter_count} 章（约 {vol_group.word_count} 字）。",
                    "goal": vplan.goal[:1000],
                    "theme": extraction.novel.tone[:500] or "原著续写",
                    "status": "active" if is_last_vol else "completed",
                    "planning": {
                        "premise": vplan.premise[:1000],
                        "major_conflict": vplan.major_conflict[:2000],
                        "key_turning_points": list(vplan.key_turning_points)[:20],
                        "start_state": vplan.start_state[:2000],
                        "end_state": vplan.end_state[:2000],
                        "target_chapter_count": target_ch_count,
                        "target_word_count": target_word_count,
                    },
                },
                idempotency_key=_derive_key(idempotency_key, f"vol:{v_idx}"),
            )
            volume_id = str(vol_doc["_id"])
            last_volume_id = volume_id
            volumes_created += 1

            for a_idx, arc_group in enumerate(vol_group.arcs, start=1):
                arc_doc = await ArcService.create_arc(
                    volume_id,
                    ArcCreateV1(
                        title=arc_group.title[:120],
                        summary=f"包含 {sum(len(s.chapters) for s in arc_group.scenes)} 章已导入正文。",
                        planning=ArcPlanningV1(
                            goal=f"承接并收录 {arc_group.title} 已导入剧情。",
                            start_state=vplan.start_state[:2000],
                            end_state=vplan.end_state[:2000],
                        ),
                    ),
                    idempotency_key=_derive_key(idempotency_key, f"vol:{v_idx}:arc:{a_idx}"),
                )
                arc_id = str(arc_doc["_id"])
                last_arc_id = arc_id
                arcs_created += 1

                for s_idx, scene_group in enumerate(arc_group.scenes, start=1):
                    scene_doc = await SceneService.create_scene(
                        arc_id,
                        SceneCreateV1(
                            title=scene_group.title[:120],
                            summary=f"包含 {len(scene_group.chapters)} 章已导入正文。",
                            planning=ScenePlanningV1(
                                goal=f"承接并收录 {scene_group.title} 已导入章节。",
                                start_state=vplan.start_state[:2000],
                                end_state=vplan.end_state[:2000],
                            ),
                        ),
                        idempotency_key=_derive_key(idempotency_key, f"vol:{v_idx}:arc:{a_idx}:scene:{s_idx}"),
                    )
                    scene_id = str(scene_doc["_id"])
                    last_scene_id = scene_id
                    scenes_created += 1

                    # 分批事务写入本章组（每批最多 50 章，兼顾原子性与 MongoDB 16MB 事务内存上限）
                    scene_chapters = scene_group.chapters
                    for batch_start in range(0, len(scene_chapters), CHAPTER_BATCH_SIZE):
                        batch_slice = scene_chapters[batch_start : batch_start + CHAPTER_BATCH_SIZE]
                        batch_payloads: list[tuple[ChapterCreateV2, str]] = []
                        for ch in batch_slice:
                            is_very_last = ch.source_index == kept_chapters[-1].source_index
                            ch_summary = (
                                extraction.last_chapter_summary[:2000]
                                if is_very_last and extraction.last_chapter_summary
                                else f"TXT 导入原文（第 {ch.source_index} 章，约 {ch.word_count} 字）。"
                            )
                            ch_dto = ChapterCreateV2(
                                title=ch.title[:120],
                                summary=ch_summary,
                                planning=ChapterPlanV2(
                                    goal=f"已导入原著第 {ch.source_index} 章正文。",
                                    target_word_count=max(200, ch.word_count or avg_words),
                                ),
                                content=ch.content,
                            )
                            ch_key = _derive_key(idempotency_key, f"ch:{ch.source_index}")
                            batch_payloads.append((ch_dto, ch_key))

                        async def _write_batch(session, _sid=scene_id, _items=batch_payloads):
                            return await ChapterService.create_chapters_in_session(
                                _sid, _items, session=session
                            )

                        created_batch = await run_mongo_write_unit(
                            _write_batch,
                            "book_import_create_chapters_batch",
                            require_transaction=True,
                        )
                        chapters_created += len(created_batch)
                        total_words_written += sum(int(doc.get("word_count") or 0) for doc in created_batch)
                        if created_batch:
                            last_imported_chapter_id = str(created_batch[-1]["_id"])

        # 8. 创建拆书提取的未解伏笔（挂载在最新卷）
        foreshadowings_created = 0
        planting_pos = (
            ForeshadowingPositionV1(kind="volume", id=last_volume_id)
            if last_volume_id
            else None
        )
        for idx, fs in enumerate(extraction.foreshadowings):
            try:
                await ForeshadowingService.create(
                    novel_id,
                    ForeshadowingCreateV1(
                        title=fs.title[:120],
                        content=fs.content[:12000],
                        target_effect=fs.target_effect[:12000],
                        planting_position=planting_pos,
                    ),
                    idempotency_key=_derive_key(idempotency_key, f"foreshadowing:{idx}"),
                )
                foreshadowings_created += 1
            except Exception as exc:
                logger.warning("拆书导入伏笔《%s》跳过：%s", fs.title, exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="foreshadowing_import_skipped",
                        message=f"伏笔《{fs.title}》写入跳过：{exc}",
                        level="warning",
                    )
                )

        # 9. 可选：紧接末章自动创建一个“待续写下一章”空正文槽位（带 AI 提取的目标/起止/节拍）
        next_chapter_id: str | None = None
        if req.create_next_chapter_placeholder and last_scene_id is not None:
            nc = extraction.next_chapter
            next_dto = ChapterCreateV2(
                title=nc.title[:120],
                summary="由 TXT 拆书导入自动生成的下一章续写草稿槽位，可直接点击 AI 写作续写。",
                planning=ChapterPlanV2(
                    goal=nc.goal[:2000],
                    start_state=nc.start_state[:2000],
                    end_state=nc.end_state[:2000],
                    beats=list(nc.beats)[:30],
                    pov_character_id=protagonist_char_id,
                    must_include=list(nc.must_include)[:30],
                    must_avoid=list(nc.must_avoid)[:30],
                    target_word_count=avg_words,
                ),
                content="",
            )
            next_doc = await ChapterService.create_chapter(
                last_scene_id,
                next_dto,
                idempotency_key=_derive_key(idempotency_key, "next_chapter_placeholder"),
            )
            next_chapter_id = str(next_doc["_id"])

        # 10. 可选：顺手激活 FreeHand 正文续写预设（适合 Gemini Neon 等旗舰模型）
        freehand_activated = False
        if req.activate_freehand_preset:
            try:
                from backend.services.task_flows import store as task_flow_store
                from backend.services.task_flows.freehand_presets import freehand_preset_flow

                task = "write_chapter_by_ai"
                preset = freehand_preset_flow(task)
                store = task_flow_store.flow_store()
                store.get_default(task)
                catalog = store.list_flows(task)
                existing = next((row for row in catalog["flows"] if row["id"] == preset.id), None)
                if existing is None:
                    saved = store.save(preset, 0)
                else:
                    current = store.get(preset.id, existing["revision"])
                    if current.model_dump(mode="json", exclude={"revision"}) == preset.model_dump(mode="json", exclude={"revision"}):
                        saved = current
                    else:
                        saved = store.save(preset, existing["revision"])
                store.set_default(task, saved.id, saved.revision)
                freehand_activated = True
            except Exception as exc:
                logger.warning("激活 FreeHand 预设失败（不影响导入成功）：%s", exc)
                apply_warnings.append(
                    BookImportWarningV1(
                        code="freehand_preset_activation_skipped",
                        message=f"FreeHand 正文预设激活跳过（可稍后在流程编辑器手动切换）：{exc}",
                        level="info",
                    )
                )

        # 11. 复核全书初始化就绪态
        ready_flag = False
        try:
            readiness = await InitializationReadinessService.get_readiness(novel_id)
            ready_flag = bool(readiness.ready_for_world_and_volume)
        except Exception as exc:
            logger.warning("读取初始化就绪态失败：%s", exc)

        result = BookImportApplyResponseV1(
            novel_id=novel_id,
            novel_title=extraction.novel.title,
            ready_for_world_and_volume=ready_flag,
            volumes_created=volumes_created,
            arcs_created=arcs_created,
            scenes_created=scenes_created,
            chapters_created=chapters_created,
            total_words=total_words_written,
            factions_created=factions_created,
            characters_created=characters_created,
            locations_created=locations_created,
            items_created=items_created,
            world_rules_created=world_rules_created,
            foreshadowings_created=foreshadowings_created,
            next_chapter_id=next_chapter_id,
            last_imported_chapter_id=last_imported_chapter_id,
            freehand_preset_activated=freehand_activated,
            warnings=apply_warnings,
        )

        async with self._lock:
            cached = self._cache.get(req.preview_id)
            if cached is not None:
                cached.apply_results_by_key[idempotency_key] = result

        return result


book_import_service = BookImportService()
