"""TXT 拆书导入预览、AI 单次提取与确认落库的严格契约模型。"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.api.contracts import ObjectIdString, StrictRequestModel, StrictResponseModel
from backend.llm.schemas.character_pydantic import CharacterImportanceLevel, CharacterRoleType
from backend.llm.schemas.item_pydantic import ItemLifecycleStatus
from backend.services.novel.txt_parser_service import ExtractMode


BookImportAnalysisMode = Literal["ai_freehand", "fast_rule"]


class BookImportWarningV1(StrictResponseModel):
    """解析、提取或落库阶段的结构化提醒。"""

    code: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=1000)
    level: Literal["info", "warning"] = "warning"


class BookImportFactionDraftV1(BaseModel):
    """拆书提取的核心势力草稿（将按 book_start 正式落库）。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    faction_type: str = Field(default="组织", max_length=80)
    positioning: str = Field(default="原著核心阵营", max_length=500)
    organization_style: str = Field(default="", max_length=300)
    core_values: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=6)
    is_public: bool = True
    actual_goal: str = Field(default="", max_length=1000)
    public_stance: str = Field(default="", max_length=1000)
    power_level: int = Field(default=3, ge=1, le=5)
    resources: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=10)
    influence_scope: str = Field(default="", max_length=1000)
    story_status: Literal["active", "dormant", "dissolved"] = "active"
    conflict_with_mainline: str = Field(default="", max_length=600)


class BookImportCharacterDraftV1(BaseModel):
    """拆书提取的人物档案与起点事实草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    aliases: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=6)
    role_type: CharacterRoleType = "supporting"
    importance_level: CharacterImportanceLevel = "major"
    is_core_character: bool = True
    gender: str = Field(default="未知", min_length=1, max_length=80)
    age_group: str = Field(default="青年", min_length=1, max_length=80)
    race: str = Field(default="人类", min_length=1, max_length=80)
    identity: str = Field(default="原著登场角色", min_length=1, max_length=500)
    appearance: str = Field(default="详见原著正文描写", min_length=1, max_length=1000)
    personality: str = Field(default="性格鲜明", min_length=1, max_length=1000)
    core_desire: str = Field(default="推进主线目标", min_length=1, max_length=1000)
    core_fear: str = Field(default="功败垂成", min_length=1, max_length=1000)
    strengths: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=8)
    weaknesses: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=8)
    abilities: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=8)
    psychological_state: str = Field(default="", max_length=1000)
    public_state: str = Field(default="", max_length=1000)
    hidden_state: str = Field(default="", max_length=1000)
    actual_goal: str = Field(default="", max_length=1000)
    story_function: str = Field(default="", max_length=1000)
    growth_direction: str = Field(default="", max_length=1000)
    conflict_with_mainline: str = Field(default="", max_length=1000)


class BookImportLocationDraftV1(BaseModel):
    """拆书提取的关键地点草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    location_type: str = Field(default="核心场景", min_length=1, max_length=40)
    description: str = Field(min_length=1, max_length=2000)
    environment: str = Field(default="", max_length=1000)
    atmosphere: str = Field(default="", max_length=1000)
    story_function: str = Field(default="", max_length=1000)


class BookImportItemDraftV1(BaseModel):
    """拆书提取的关键道具/线索物品草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    item_type: str = Field(default="关键物件", min_length=1, max_length=40)
    description: str = Field(min_length=1, max_length=2000)
    owner_character_name: str = Field(default="", max_length=80)
    lifecycle_status: ItemLifecycleStatus = "available"
    story_function: str = Field(default="", max_length=1000)


class BookImportWorldRuleDraftV1(BaseModel):
    """拆书提取的核心世界规则草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=80)
    category: str = Field(default="核心法则", min_length=1, max_length=40)
    statement: str = Field(min_length=1, max_length=2000)
    enforcement: str = Field(default="自然规律或势力秩序约束", max_length=1000)
    costs_and_consequences: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=6
    )
    priority: int = Field(default=60, ge=0, le=100)


class BookImportForeshadowingDraftV1(BaseModel):
    """拆书提取的未解伏笔或续写钩子草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)
    target_effect: str = Field(default="", max_length=2000)


class BookImportVolumePlanDraftV1(BaseModel):
    """用于满足 require_volume_ready 的卷级规划草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    goal: str = Field(min_length=1, max_length=1000)
    premise: str = Field(min_length=1, max_length=1000)
    major_conflict: str = Field(min_length=1, max_length=2000)
    key_turning_points: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field(
        min_length=1, max_length=10
    )
    start_state: str = Field(min_length=1, max_length=2000)
    end_state: str = Field(min_length=1, max_length=2000)


class BookImportNextChapterDraftV1(BaseModel):
    """紧接导入末章之后的“下一章续写计划”草稿。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=120)
    goal: str = Field(min_length=1, max_length=2000)
    start_state: str = Field(min_length=1, max_length=2000)
    end_state: str = Field(min_length=1, max_length=2000)
    beats: list[Annotated[str, Field(min_length=1, max_length=400)]] = Field(default_factory=list, max_length=8)
    must_include: list[Annotated[str, Field(min_length=1, max_length=400)]] = Field(default_factory=list, max_length=8)
    must_avoid: list[Annotated[str, Field(min_length=1, max_length=400)]] = Field(default_factory=list, max_length=8)


class BookImportNovelDraftV1(BaseModel):
    """拆书提取的小说基础设定字段（可直接映射到 NovelManualCreateRequestV1）。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=200)
    subtitle: str = Field(default="", max_length=500)
    genre: str = Field(default="综合小说", min_length=1, max_length=100)
    tags: list[Annotated[str, Field(min_length=1, max_length=50)]] = Field(default_factory=list, max_length=10)
    introduction: str = Field(default="", max_length=10000)
    summary: str = Field(default="", max_length=10000)
    core_seed: str = Field(default="", max_length=10000)
    worldview: str = Field(default="", max_length=15000)
    writing_style: str = Field(default="", max_length=6000)
    narrative_pov: str = Field(default="第三人称限制视角", max_length=200)
    era_background: str = Field(default="", max_length=6000)
    plot: str = Field(default="", max_length=20000)
    tone: str = Field(default="", max_length=500)
    target_audience: str = Field(default="", max_length=1000)
    core_idea: str = Field(default="", max_length=10000)
    number_of_chapters: int = Field(default=100, ge=1, le=10000)
    words_per_chapter: int = Field(default=3000, ge=200, le=100000)


class BookImportAIExtractionV1(BaseModel):
    """FreeHand 单次智能拆书的结构化输出 Schema（严禁使用任意 dict 以兼容所有模型 JSON Schema）。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    novel: BookImportNovelDraftV1
    volume_plan: BookImportVolumePlanDraftV1
    factions: list[BookImportFactionDraftV1] = Field(min_length=1, max_length=6)
    characters: list[BookImportCharacterDraftV1] = Field(min_length=1, max_length=10)
    locations: list[BookImportLocationDraftV1] = Field(default_factory=list, max_length=8)
    items: list[BookImportItemDraftV1] = Field(default_factory=list, max_length=8)
    world_rules: list[BookImportWorldRuleDraftV1] = Field(default_factory=list, max_length=6)
    foreshadowings: list[BookImportForeshadowingDraftV1] = Field(default_factory=list, max_length=8)
    last_chapter_summary: str = Field(default="", max_length=2000)
    next_chapter: BookImportNextChapterDraftV1


class BookImportChapterPreviewV1(StrictResponseModel):
    """返回给前端预览的单章摘要，不一次性下发百万字全量正文。"""

    source_index: int = Field(ge=1)
    volume_index: int = Field(ge=1)
    volume_title: str
    title: str
    word_count: int = Field(ge=0)
    head_excerpt: str
    tail_excerpt: str


class BookImportVolumePreviewV1(StrictResponseModel):
    """返回给前端预览的卷结构统计。"""

    order_index: int = Field(ge=1)
    title: str
    arc_count: int = Field(ge=1)
    scene_count: int = Field(ge=1)
    chapter_count: int = Field(ge=1)
    word_count: int = Field(ge=0)


class BookImportPreviewTextRequestV1(StrictRequestModel):
    """直接粘贴或通过 API 提交纯文本的拆书预览请求。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=False)

    filename: str = Field(default="pasted_novel.txt", min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20_000_000)
    extract_mode: ExtractMode = "full"
    tail_chapter_count: int = Field(default=20, ge=1, le=500)
    range_start: int | None = Field(default=None, ge=1)
    range_end: int | None = Field(default=None, ge=1)
    chapters_per_arc: int = Field(default=10, ge=1, le=200)
    chapters_per_scene: int = Field(default=5, ge=1, le=100)
    enable_weak_headings: bool = False
    analysis_mode: BookImportAnalysisMode = "ai_freehand"
    provider_name: str | None = Field(default=None, max_length=100)
    max_ai_chars: int = Field(default=36_000, ge=4_000, le=120_000)


class BookImportPreviewResponseV1(BaseModel):
    """拆书预览结果：包含解析树统计、章节抽查片段与可编辑拆书档案。"""

    model_config = ConfigDict(extra="forbid")

    preview_id: str
    filename: str
    encoding: str
    extract_mode: ExtractMode
    analysis_mode: BookImportAnalysisMode
    used_ai_extraction: bool
    used_fallback_split: bool
    total_detected_chapters: int = Field(ge=0)
    selected_chapter_count: int = Field(ge=0)
    total_selected_words: int = Field(ge=0)
    volumes: list[BookImportVolumePreviewV1]
    chapters: list[BookImportChapterPreviewV1]
    extraction: BookImportAIExtractionV1
    warnings: list[BookImportWarningV1] = Field(default_factory=list)


class BookImportApplyRequestV1(BaseModel):
    """用户审核/微调预览结果后，一键正式导入落库的请求契约。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    preview_id: str = Field(min_length=8, max_length=100)
    extraction: BookImportAIExtractionV1
    excluded_source_indices: list[int] = Field(default_factory=list, max_length=5000)
    create_next_chapter_placeholder: bool = True
    ensure_writing_ready: bool = True
    activate_freehand_preset: bool = False

    @field_validator("excluded_source_indices")
    @classmethod
    def unique_positive_indices(cls, values: list[int]) -> list[int]:
        if any(v < 1 for v in values):
            raise ValueError("excluded_source_indices 必须为正整数")
        return sorted(set(values))


class BookImportApplyResponseV1(StrictResponseModel):
    """拆书一键落库成功后的完整汇总，前端可直接据此跳转续写工作台。"""

    novel_id: ObjectIdString
    novel_title: str
    ready_for_world_and_volume: bool
    volumes_created: int = Field(ge=0)
    arcs_created: int = Field(ge=0)
    scenes_created: int = Field(ge=0)
    chapters_created: int = Field(ge=0)
    total_words: int = Field(ge=0)
    factions_created: int = Field(ge=0)
    characters_created: int = Field(ge=0)
    locations_created: int = Field(ge=0)
    items_created: int = Field(ge=0)
    world_rules_created: int = Field(ge=0)
    foreshadowings_created: int = Field(ge=0)
    next_chapter_id: ObjectIdString | None = None
    last_imported_chapter_id: ObjectIdString | None = None
    freehand_preset_activated: bool = False
    warnings: list[BookImportWarningV1] = Field(default_factory=list)
