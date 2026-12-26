"""FreeHand 风格的 TXT 单次智能拆书提取引擎与无 AI 规则兜底构建器。"""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.services.llm.llm_service import LLMService
from backend.services.novel.book_import_contract import (
    BookImportAIExtractionV1,
    BookImportAnalysisMode,
    BookImportCharacterDraftV1,
    BookImportFactionDraftV1,
    BookImportNextChapterDraftV1,
    BookImportNovelDraftV1,
    BookImportVolumePlanDraftV1,
    BookImportWarningV1,
)
from backend.services.novel.txt_parser_service import ParsedTxtBook

logger = logging.getLogger(__name__)


FREEHAND_BOOK_IMPORT_SYSTEM_PROMPT = """你是一位资深的中文长篇小说主编与拆书架构师。
请通读提供的原著目录、前段开篇与末尾近期章节正文，一次性精准反推出可直接用于“原汁原味续写下一章”的结构化立项与设定档案。

只需守住四条硬原则，其余提炼精度由你自主判断：
1. 严格忠实原著正文：只提取文本中真实出现的世界观、人物、势力、地点、道具、规则与未解伏笔，绝不凭空编造未出场的角色或强行篡改原著文风。
2. 明确区分“已发生事实”与“续写规划”：novel.plot 与 volume_plan.start_state/premise 概括截至目前已经发生的剧情；next_chapter 则紧接最后一章结尾自然衔接，给出可立刻下笔的下一章标题、目标与起止状态。
3. 保证续写就绪闭环：factions 至少包含 1 个核心势力；characters 至少包含 1 位 role_type="protagonist" 的主角，且心理状态/公开状态/当前目标应准确反映截至导入末章前的真实处境。
4. 文风保真：writing_style 与 tone 必须精准提炼原著的句式节奏、叙事视角与氛围特征，确保后续 AI 续写能无缝贴合原著手感。"""


def build_book_import_sample_prompt(
    parsed: ParsedTxtBook,
    *,
    max_chars: int = 36_000,
) -> str:
    """将整本或截取后的 TXT 按「目录 + 开篇 + 末尾最新正文」智能采样为单次 FreeHand 输入。"""
    chapters = parsed.selected_chapters
    if not chapters:
        return f"书名候选：{parsed.inferred_title}\n（正文为空）"

    # 1. 目录摘要（超长书目采用首尾抽样，控制目录体积 <= 15% 预算）
    toc_budget = min(4_500, max(1_200, max_chars // 8))
    all_titles = parsed.all_chapter_titles
    if len(all_titles) <= 120:
        toc_lines = [f"{i}. {title}" for i, title in enumerate(all_titles, start=1)]
    else:
        head_n = 40
        tail_n = 60
        toc_lines = [f"{i}. {all_titles[i - 1]}" for i in range(1, head_n + 1)]
        toc_lines.append(f"...（中间略去 {len(all_titles) - head_n - tail_n} 章目录）...")
        start_tail = len(all_titles) - tail_n + 1
        toc_lines.extend(f"{i}. {all_titles[i - 1]}" for i in range(start_tail, len(all_titles) + 1))
    toc_block = "\n".join(toc_lines)[:toc_budget]

    header_lines = [
        f"文件名：{parsed.filename}",
        f"推断书名：{parsed.inferred_title}",
        f"原文总章数：{parsed.total_detected_chapters} 章；本次拟导入：{len(chapters)} 章（共 {parsed.total_selected_words} 字）",
        f"本次导入章节区间：第 {chapters[0].source_index} 章《{chapters[0].title}》 → 第 {chapters[-1].source_index} 章《{chapters[-1].title}》",
    ]
    if parsed.preface:
        header_lines.append(f"原著引子/简介片段：\n{parsed.preface[:1500]}")
    header_block = "\n".join(header_lines)

    # 2. 正文采样预算分配：若全量选定章节可完整塞入，直接全量喂给模型！
    remaining_budget = max(3_000, max_chars - len(header_block) - len(toc_block) - 600)
    full_selected_chars = sum(len(ch.title) + len(ch.content) + 32 for ch in chapters)

    excerpts: list[str] = []
    if full_selected_chars <= remaining_budget:
        for ch in chapters:
            excerpts.append(f"### 第{ch.source_index}章 {ch.title}\n{ch.content}")
    else:
        # 优先给末尾续写窗口 65% 预算，开篇世界观/主角建立 35% 预算
        head_budget = int(remaining_budget * 0.35)
        tail_budget = remaining_budget - head_budget

        head_parts: list[str] = []
        used_head = 0
        head_indices: set[int] = set()
        for ch in chapters[: min(4, len(chapters))]:
            piece = f"### [开篇] 第{ch.source_index}章 {ch.title}\n{ch.content}"
            if used_head + len(piece) <= head_budget:
                head_parts.append(piece)
                used_head += len(piece)
                head_indices.add(ch.source_index)
            else:
                avail = head_budget - used_head
                if avail > 600:
                    head_parts.append(piece[:avail] + "\n...[本段截断]")
                    head_indices.add(ch.source_index)
                break

        tail_parts: list[str] = []
        used_tail = 0
        for ch in reversed(chapters):
            if ch.source_index in head_indices:
                continue
            piece = f"### [近期续写衔接] 第{ch.source_index}章 {ch.title}\n{ch.content}"
            if used_tail + len(piece) <= tail_budget:
                tail_parts.append(piece)
                used_tail += len(piece)
            else:
                avail = tail_budget - used_tail
                if avail > 800:
                    # 对紧挨末尾的章节优先保留尾部，防止截掉悬念结尾
                    trimmed_body = ch.content[-(avail - len(ch.title) - 60):]
                    tail_parts.append(f"### [近期续写衔接·尾段] 第{ch.source_index}章 {ch.title}\n...{trimmed_body}")
                break
        tail_parts.reverse()
        excerpts.extend(head_parts)
        if head_parts and tail_parts:
            excerpts.append("---（中段章节已按目录概括，下方为紧接续写点的最新正文）---")
        excerpts.extend(tail_parts)

    body_block = "\n\n".join(excerpts)
    next_chapter_no = chapters[-1].source_index + 1
    return (
        f"{header_block}\n\n"
        f"【全书目录参考】\n{toc_block}\n\n"
        f"【原著正文采样】\n{body_block}\n\n"
        f"请输出严格符合 JSON Schema 的完整拆书档案。"
        f"其中 next_chapter 应直接承接最后一章《{chapters[-1].title}》的结尾，规划第 {next_chapter_no} 章的续写方案。"
    )


def build_rule_based_extraction(parsed: ParsedTxtBook) -> BookImportAIExtractionV1:
    """极速免 AI 规则拆书兜底：0 Token 生成合法、可立即解锁续写工作台的完整档案。"""
    chapters = parsed.selected_chapters
    avg_words = (
        max(500, min(20_000, round(parsed.total_selected_words / len(chapters))))
        if chapters
        else 3_000
    )
    total_target_chapters = max(len(chapters) + 20, parsed.total_detected_chapters + 20, 30)

    first_ch = chapters[0] if chapters else None
    last_ch = chapters[-1] if chapters else None
    next_no = (last_ch.source_index + 1) if last_ch else 1

    intro_source = parsed.preface.strip() if parsed.preface.strip() else (
        first_ch.content[:500].strip() if first_ch else f"由 TXT 文件《{parsed.inferred_title}》导入的续写作品。"
    )
    last_excerpt = last_ch.content[-400:].strip() if last_ch else ""
    last_summary = (
        f"已导入至第 {last_ch.source_index} 章《{last_ch.title}》（本章约 {last_ch.word_count} 字）。"
        if last_ch
        else "尚未包含已写正文。"
    )

    # 简单启发式从前两章抓一个高频人名作默认主角占位（避免纯规则模式毫无信息）
    protagonist_name = _guess_protagonist_name(parsed)

    return BookImportAIExtractionV1(
        novel=BookImportNovelDraftV1(
            title=parsed.inferred_title,
            subtitle="",
            genre="综合小说",
            tags=["TXT拆书导入", "续写"],
            introduction=intro_source[:2000],
            summary=f"由 TXT 拆书导入（共识别 {parsed.total_detected_chapters} 章，导入 {len(chapters)} 章，约 {parsed.total_selected_words} 字），可直接续写第 {next_no} 章。",
            core_seed=f"围绕《{parsed.inferred_title}》已导入前文主线继续展开后续剧情。",
            worldview="以已导入原著正文中的时代背景与环境设定为准（可在续写前于世界观面板进一步补充）。",
            writing_style="贴合已导入原著正文的叙事节奏、语言密度与人物口吻。",
            narrative_pov="第三人称限制视角",
            era_background="延续原著既有时代与社会设定。",
            plot=f"前文已推进至第 {last_ch.source_index} 章《{last_ch.title}》，后续将承接末章悬念继续推进主线冲突。" if last_ch else "待续写展开。",
            tone="延续原著基调",
            target_audience="原著读者与同题材长篇读者",
            core_idea=f"承接《{parsed.inferred_title}》已有设定与人物弧光进行连贯续写。",
            number_of_chapters=total_target_chapters,
            words_per_chapter=avg_words,
        ),
        volume_plan=BookImportVolumePlanDraftV1(
            goal=f"承接《{parsed.inferred_title}》已导入章节并推进当前卷核心主线",
            premise=f"已导入第 {first_ch.source_index} 章至第 {last_ch.source_index} 章原著正文作为既成前文。" if first_ch and last_ch else "导入新卷起点。",
            major_conflict="延续原著截至最新章节所积累的主要矛盾与悬念。",
            key_turning_points=[
                f"承接第 {last_ch.source_index} 章《{last_ch.title}》结尾状态" if last_ch else "导入初始节点",
                f"开启第 {next_no} 章后续剧情推进",
            ],
            start_state=f"起始于第 {first_ch.source_index} 章《{first_ch.title}》的开篇局势。" if first_ch else "故事初始状态。",
            end_state="阶段性收束当前导入卷核心矛盾并过渡至下一卷。",
        ),
        factions=[
            BookImportFactionDraftV1(
                name="原著核心阵营（待补充）",
                faction_type="核心势力",
                positioning="TXT 极速导入自动创建的基础核心势力，可在势力卡片中修改或扩展。",
                public_stance="维持既有局势",
                actual_goal="推进当前主线格局演变",
                power_level=3,
                story_status="active",
            )
        ],
        characters=[
            BookImportCharacterDraftV1(
                name=protagonist_name,
                role_type="protagonist",
                importance_level="core",
                is_core_character=True,
                gender="待补充",
                age_group="待补充",
                race="人类",
                identity="原著主角（由 TXT 规则导入自动识别占位，可在人物卡片中完善）",
                appearance="以已导入原著正文描写为准",
                personality="延续原著主角既有性格特征",
                core_desire="破解当前困境并推进主线目标",
                core_fear="关键线索中断或重要之人受损",
                psychological_state="承接导入末章结尾时的心理处境",
                public_state="处于导入末章结束后的当前场景中",
                actual_goal="推进第下一章紧迫行动",
                story_function="全书主视角与核心行动者",
            )
        ],
        locations=[],
        items=[],
        world_rules=[],
        foreshadowings=[],
        last_chapter_summary=last_summary,
        next_chapter=BookImportNextChapterDraftV1(
            title=f"第{next_no}章 续写草稿",
            goal=f"紧接第 {last_ch.source_index} 章《{last_ch.title}》结尾自然推进剧情，保持原著人物口吻与节奏。" if last_ch else "开启第一章剧情。",
            start_state=(
                f"紧承上章结尾：{last_excerpt[:180]}"
                if last_excerpt
                else "承接前文当前场景。"
            ),
            end_state="完成本章核心动作并留下自然过渡钩子。",
            beats=["承接上章末尾局势与情绪", "推进本章主要矛盾或信息披露", "自然收束并衔接下一章"],
        ),
    )


def _guess_protagonist_name(parsed: ParsedTxtBook) -> str:
    """极速纯规则模式下的轻量主角名兜底（避免编造生僻名）。"""
    sample = "\n".join(ch.content[:1500] for ch in parsed.selected_chapters[:3])
    # 匹配常见“XX道/说/看/问/冷笑/叹了口气”前的2-3字中文姓名候选
    candidates = re.findall(r"(?:^|[，。！？\n\s])([\u4e00-\u9fa5]{2,3})(?:说道|问道|笑道|低声|皱眉|沉默|抬眼|点了点头|摇了摇头|心中)", sample)
    stopwords = {
        "这时候", "一时间", "此时此刻", "不过", "然而", "但是", "忽然", "突然",
        "众人", "大家", "他们", "我们", "你们", "自己", "什么", "怎么", "这个",
        "那个", "随后", "接着", "说完", "闻言", "见状", "不由", "心中", "脸上",
        "片刻", "下一秒", "半晌", "于是", "顿时", "连忙", "忍不住",
    }
    counts: dict[str, int] = {}
    surnames = (
        "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉龚程嵇邢裴陆荣翁荀羊惠甄曲家封芮储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴郁胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逯盖益桓公"
    )
    for cand in candidates:
        if cand in stopwords:
            continue
        if len(cand) in (2, 3) and cand[0] in surnames:
            counts[cand] = counts.get(cand, 0) + 1
    if counts:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    return "主角（待补充）"


def normalize_extraction_for_readiness(
    extraction: BookImportAIExtractionV1,
    parsed: ParsedTxtBook,
) -> BookImportAIExtractionV1:
    """确保提取结果始终满足 AI_NovelGenerator 的主角 + 核心势力 + 卷规划硬不变量。"""
    data = extraction.model_copy(deep=True)
    # 1. 确保至少有 1 位 protagonist
    if not any(ch.role_type == "protagonist" for ch in data.characters):
        if data.characters:
            data.characters[0].role_type = "protagonist"
            data.characters[0].importance_level = "core"
            data.characters[0].is_core_character = True
        else:
            fallback = build_rule_based_extraction(parsed)
            data.characters = fallback.characters
    # 2. 名称去重，避免写入唯一索引冲突
    seen_char_names: set[str] = set()
    unique_chars: list[BookImportCharacterDraftV1] = []
    for ch in data.characters:
        key = ch.name.strip().lower()
        if key and key not in seen_char_names:
            seen_char_names.add(key)
            unique_chars.append(ch)
    data.characters = unique_chars

    seen_fac_names: set[str] = set()
    unique_facs: list[BookImportFactionDraftV1] = []
    for fac in data.factions:
        key = fac.name.strip().lower()
        if key and key not in seen_fac_names:
            seen_fac_names.add(key)
            unique_facs.append(fac)
    if not unique_facs:
        unique_facs = build_rule_based_extraction(parsed).factions
    data.factions = unique_facs

    # 3. 关键转折去重（VolumePlanningV1 要求 key_turning_points 非空且不重复）
    dedup_turns: list[str] = []
    seen_turns: set[str] = set()
    for pt in data.volume_plan.key_turning_points:
        clean = re.sub(r"\s+", " ", pt).strip()
        if clean and clean.lower() not in seen_turns:
            seen_turns.add(clean.lower())
            dedup_turns.append(clean)
    data.volume_plan.key_turning_points = dedup_turns or ["承接原著既有主线继续推进"]

    # 4. 标签去重
    dedup_tags: list[str] = []
    for tag in data.novel.tags:
        t = tag.strip()
        if t and t not in dedup_tags:
            dedup_tags.append(t)
    data.novel.tags = dedup_tags[:10]

    return data


async def extract_book_metadata(
    parsed: ParsedTxtBook,
    *,
    analysis_mode: BookImportAnalysisMode = "ai_freehand",
    provider_name: str | None = None,
    max_ai_chars: int = 36_000,
    llm_service: Any | None = None,
) -> tuple[BookImportAIExtractionV1, bool, list[BookImportWarningV1]]:
    """执行拆书档案提取：优先 FreeHand 单次结构化提取，失败优雅降级到规则提取。"""
    warnings: list[BookImportWarningV1] = []
    if analysis_mode == "fast_rule" or not parsed.selected_chapters:
        return build_rule_based_extraction(parsed), False, warnings

    prompt = build_book_import_sample_prompt(parsed, max_chars=max_ai_chars)
    try:
        service = llm_service if llm_service is not None else LLMService(provider_name=provider_name)
        extracted = await service.generate_structured(
            prompt=prompt,
            schema=BookImportAIExtractionV1,
            system_prompt=FREEHAND_BOOK_IMPORT_SYSTEM_PROMPT,
        )
        normalized = normalize_extraction_for_readiness(extracted, parsed)
        return normalized, True, warnings
    except Exception as exc:
        logger.warning("TXT FreeHand AI 拆书提取失败，自动降级为极速规则拆书：%s", exc)
        warnings.append(
            BookImportWarningV1(
                code="ai_extraction_fallback",
                message=f"AI 智能拆书调用未成功（{exc}），已自动回退为极速规则拆书结果；你可以在预览页直接编辑设定后照常导入全部章节。",
                level="warning",
            )
        )
        return build_rule_based_extraction(parsed), False, warnings
