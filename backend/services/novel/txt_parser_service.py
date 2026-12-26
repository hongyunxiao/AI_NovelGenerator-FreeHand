"""TXT 拆书解析引擎：多编码识别、清洗、卷章切分、范围截取与层级分组。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


ExtractMode = Literal["full", "tail", "range"]

MAX_CHAPTER_CONTENT_CHARS = 95_000
DEFAULT_FALLBACK_MIN_WINDOW = 3_000
DEFAULT_FALLBACK_MAX_WINDOW = 5_000

_CN_NUM = r"[一二三四五六七八九十百千万零〇两\d]"

_VOLUME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"^(?:【|\[)?第{_CN_NUM}+[卷部季集](?:】|\])?(?:[\s:：\-—·\.、]+.*)?$"),
    re.compile(rf"^卷{_CN_NUM}+(?:[\s:：\-—·\.、]+.*)?$"),
    re.compile(r"^(?:volume|vol\.?|book)\s*\d+(?:[\s:：\-—·\.]+.*)?$", re.IGNORECASE),
    re.compile(r"^(?:序卷|终卷|番外卷|外传卷)(?:[\s:：\-—·\.]+.*)?$"),
)

_STRONG_CHAPTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"^(?:【|\[)?第{_CN_NUM}+[章节回话折篇](?:】|\])?(?:[\s:：\-—·\.、]+.*)?$"),
    re.compile(r"^(?:chapter|chap\.?)\s*\d+(?:[\s:：\-—·\.]+.*)?$", re.IGNORECASE),
    re.compile(rf"^(?:序章|楔子|引子|序幕|终章|尾声|后记|番外{_CN_NUM}*)(?:[\s:：\-—·\.、]+.*)?$"),
)

_NUMERIC_CHAPTER_PATTERN = re.compile(r"^(\d{1,4})[\.、:\s]\s*(\S.{0,38})$")
_YEAR_OR_DATE_PATTERN = re.compile(r"^(?:19|20)\d{2}\s*年")
_DIALOGUE_START_CHARS = frozenset("“\"'「『《（(")
_SENTENCE_END_PUNCT = frozenset("。！？!?;；，,")


@dataclass(frozen=True)
class ParseWarning:
    """解析阶段产生的结构化提醒，不阻断导入但透明展示给用户。"""

    code: str
    message: str
    level: Literal["info", "warning"] = "warning"


@dataclass
class ParsedChapter:
    """从 TXT 切分出的单章正文与原始归属信息。"""

    source_index: int
    title: str
    content: str
    word_count: int
    volume_index: int = 1
    volume_title: str = "第一卷 正文"


@dataclass
class ParsedSceneGroup:
    """映射到 AI_NovelGenerator 场景层的章节分组。"""

    order_index: int
    title: str
    chapters: list[ParsedChapter] = field(default_factory=list)


@dataclass
class ParsedArcGroup:
    """映射到 AI_NovelGenerator 篇章层的场景分组。"""

    order_index: int
    title: str
    scenes: list[ParsedSceneGroup] = field(default_factory=list)


@dataclass
class ParsedVolumeGroup:
    """映射到 AI_NovelGenerator 卷层的篇章分组。"""

    order_index: int
    title: str
    arcs: list[ParsedArcGroup] = field(default_factory=list)

    @property
    def chapter_count(self) -> int:
        return sum(len(scene.chapters) for arc in self.arcs for scene in arc.scenes)

    @property
    def word_count(self) -> int:
        return sum(ch.word_count for arc in self.arcs for scene in arc.scenes for ch in scene.chapters)


@dataclass
class ParsedTxtBook:
    """单份 TXT 的完整解析结果。"""

    filename: str
    inferred_title: str
    encoding: str
    preface: str
    total_detected_chapters: int
    selected_chapters: list[ParsedChapter]
    all_chapter_titles: list[str]
    volumes: list[ParsedVolumeGroup]
    warnings: list[ParseWarning]
    total_selected_words: int
    used_fallback_split: bool = False


def count_non_ws_chars(text: str) -> int:
    """与 ChapterService 完全一致的非空白字数统计。"""
    return sum(not ch.isspace() for ch in text)


def infer_title_from_filename(filename: str) -> str:
    """从文件名清洗出适合作为默认书名的标题。"""
    stem = Path(filename or "未命名导入小说.txt").stem.strip()
    if not stem:
        return "未命名导入小说"
    # 提取《书名》优先
    book_match = re.search(r"《([^》]{1,80})》", stem)
    if book_match:
        return book_match.group(1).strip()
    # 清理常见下载站前后缀
    cleaned = re.sub(r"[\(（\[【][^\)）\]】]*(?:精校|校对|全本|完结|未删减|TXT|txt|作者|整理|合集)[^\)）\]】]*[\)）\]】]", "", stem)
    cleaned = re.split(r"\s*(?:作者[:：]|by\s+)", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    cleaned = re.sub(r"^[\s\-_·]+|[\s\-_·]+$", "", cleaned)
    return cleaned[:120] or "未命名导入小说"


class TxtParserService:
    """规则优先的中文/英文长篇 TXT 拆书解析服务。"""

    ENCODINGS: tuple[str, ...] = (
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "gbk",
        "big5",
        "utf-16",
    )

    def decode_bytes(self, content: bytes) -> tuple[str, str, ParseWarning | None]:
        """按常见中文网文编码顺序自动解码字节流，永不因编码异常崩溃。"""
        if not content:
            return "", "utf-8", ParseWarning(code="empty_file", message="上传的 TXT 文件内容为空")
        for enc in self.ENCODINGS:
            try:
                text = content.decode(enc)
                # 排除无 BOM UTF-16 误判导致大量 NUL 字符
                if "\x00" in text:
                    continue
                return text, enc, None
            except UnicodeDecodeError:
                continue
        text = content.decode("utf-8", errors="replace")
        warning = ParseWarning(
            code="encoding_fallback",
            message="未能精确匹配常见编码，已使用 utf-8(replace) 兜底解码，请抽查正文是否存在少量乱码。",
            level="warning",
        )
        return text, "utf-8(replace)", warning

    def clean_text(self, text: str) -> str:
        """统一换行与控制字符，保留段落缩进，压缩过多空行。"""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
        normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", normalized)
        normalized = re.sub(r"[ \t]+\n", "\n", normalized)
        normalized = re.sub(r"\n{4,}", "\n\n\n", normalized)
        return normalized.strip()

    def _is_volume_heading(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped or len(stripped) > 45:
            return False
        if stripped[0] in _DIALOGUE_START_CHARS:
            return False
        if any(stripped.endswith(p) for p in ("。", "！", "？", "”", "」")):
            return False
        return any(pattern.match(stripped) for pattern in _VOLUME_PATTERNS)

    def _is_strong_chapter_heading(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped or len(stripped) > 60:
            return False
        if stripped[0] in _DIALOGUE_START_CHARS:
            return False
        if any(pattern.match(stripped) for pattern in _STRONG_CHAPTER_PATTERNS):
            # 防止正文里“第一章的时候我们就出发了。”这类长叙事句误判为标题
            if len(stripped) > 30 and any(p in stripped for p in ("，", "。", "？", "！")):
                return False
            return True
        return False

    def _is_numeric_chapter_heading(self, lines: list[str], idx: int) -> bool:
        stripped = lines[idx].strip()
        if not stripped or len(stripped) > 40 or stripped[0] in _DIALOGUE_START_CHARS:
            return False
        if _YEAR_OR_DATE_PATTERN.match(stripped):
            return False
        match = _NUMERIC_CHAPTER_PATTERN.match(stripped)
        if not match:
            return False
        rest = match.group(2).strip()
        if not rest or rest[-1] in _SENTENCE_END_PUNCT:
            return False
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
        return prev_blank or next_blank

    def _is_weak_heading(self, lines: list[str], idx: int) -> bool:
        stripped = lines[idx].strip()
        if not stripped or len(stripped) > 25 or stripped[0] in _DIALOGUE_START_CHARS:
            return False
        if re.search(r"[，。！？；：,.!?;:（）()【】\[\]]", stripped):
            return False
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
        return prev_blank and next_blank

    def _split_oversized_chapter(
        self,
        title: str,
        content: str,
        *,
        volume_index: int,
        volume_title: str,
        warnings: list[ParseWarning],
    ) -> list[tuple[str, str, int, str]]:
        """确保每章正文不超过 ChapterCreateV2 的 100,000 字符硬上限。"""
        if len(content) <= MAX_CHAPTER_CONTENT_CHARS:
            return [(title, content, volume_index, volume_title)]
        parts: list[str] = []
        cursor = 0
        total_len = len(content)
        while cursor < total_len:
            end = min(cursor + MAX_CHAPTER_CONTENT_CHARS, total_len)
            if end < total_len:
                window = content[max(cursor, end - 5000):end]
                cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind("。"))
                if cut > 0:
                    end = max(cursor, end - 5000) + cut + 1
            chunk = content[cursor:end].strip()
            if chunk:
                parts.append(chunk)
            cursor = end
        warnings.append(
            ParseWarning(
                code="oversized_chapter_split",
                message=f"章节《{title[:30]}》超过单章 {MAX_CHAPTER_CONTENT_CHARS} 字符上限，已自动按段落拆分为 {len(parts)} 节。",
                level="warning",
            )
        )
        return [
            (f"{title[:105]}（{idx}/{len(parts)}）", part, volume_index, volume_title)
            for idx, part in enumerate(parts, start=1)
        ]

    def _fallback_split(
        self,
        text: str,
        *,
        min_window: int = DEFAULT_FALLBACK_MIN_WINDOW,
        max_window: int = DEFAULT_FALLBACK_MAX_WINDOW,
    ) -> list[tuple[str, str, int, str]]:
        """当 TXT 完全无章节标题时，按句末标点与固定字数窗口稳健切分。"""
        raw_chapters: list[tuple[str, str, int, str]] = []
        n = len(text)
        start = 0
        chapter_no = 1
        boundary_punctuations = ("。", "！", "？", "!", "?", "\n")

        while start < n:
            ideal_end = min(start + max_window, n)
            if ideal_end >= n:
                end = n
            else:
                search_from = min(start + min_window, n)
                segment = text[search_from:ideal_end]
                offset = max(segment.rfind(p) for p in boundary_punctuations)
                end = search_from + offset + 1 if offset >= 0 else ideal_end
            chunk = text[start:end].strip()
            if chunk:
                raw_chapters.append((f"第{chapter_no}章", chunk, 1, "第一卷 正文"))
                chapter_no += 1
            start = end
        return raw_chapters

    def parse_text(
        self,
        raw_text: str,
        *,
        filename: str = "imported.txt",
        encoding: str = "utf-8",
        extract_mode: ExtractMode = "full",
        tail_chapter_count: int = 20,
        range_start: int | None = None,
        range_end: int | None = None,
        chapters_per_arc: int = 10,
        chapters_per_scene: int = 5,
        enable_weak_headings: bool = False,
        initial_warnings: list[ParseWarning] | None = None,
    ) -> ParsedTxtBook:
        """执行完整解析、卷章识别、范围截取与层级分组。"""
        warnings: list[ParseWarning] = list(initial_warnings or [])
        cleaned = self.clean_text(raw_text)
        inferred_title = infer_title_from_filename(filename)

        if not cleaned:
            return ParsedTxtBook(
                filename=filename,
                inferred_title=inferred_title,
                encoding=encoding,
                preface="",
                total_detected_chapters=0,
                selected_chapters=[],
                all_chapter_titles=[],
                volumes=[],
                warnings=warnings or [ParseWarning(code="empty_text", message="清洗后正文为空")],
                total_selected_words=0,
                used_fallback_split=False,
            )

        lines = cleaned.split("\n")

        # 第一遍：识别卷标题与强章节标题
        events: list[tuple[int, Literal["volume", "chapter"], str]] = []
        chapter_count = 0
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if self._is_volume_heading(stripped):
                events.append((idx, "volume", stripped[:120]))
            elif self._is_strong_chapter_heading(stripped):
                events.append((idx, "chapter", stripped[:120]))
                chapter_count += 1

        # 如果强标题极少（<2），尝试数字前缀标题
        if chapter_count < 2:
            numeric_events: list[tuple[int, Literal["volume", "chapter"], str]] = []
            for idx, line in enumerate(lines):
                if self._is_numeric_chapter_heading(lines, idx):
                    numeric_events.append((idx, "chapter", line.strip()[:120]))
            if len(numeric_events) >= 2:
                seen_idx = {e[0] for e in events}
                for ev in numeric_events:
                    if ev[0] not in seen_idx:
                        events.append(ev)
                        chapter_count += 1
                events.sort(key=lambda item: item[0])

        # 若仍无章节标题且启用弱标题（或无任何章节但存在明显短行标题）
        if chapter_count == 0 and enable_weak_headings:
            for idx, line in enumerate(lines):
                if self._is_weak_heading(lines, idx):
                    events.append((idx, "chapter", line.strip()[:120]))
                    chapter_count += 1
            events.sort(key=lambda item: item[0])

        # 特殊情况：只识别到了“第X卷”却没识别到“第X章”，把卷当作章节兜底处理
        if chapter_count == 0 and any(kind == "volume" for _, kind, _ in events):
            events = [(idx, "chapter", title) for idx, _, title in events]
            chapter_count = len(events)

        preface = ""
        raw_tuples: list[tuple[str, str, int, str]] = []
        used_fallback = False

        if chapter_count == 0:
            used_fallback = True
            raw_tuples = self._fallback_split(cleaned)
            warnings.append(
                ParseWarning(
                    code="fallback_window_split",
                    message=f"未识别到明确章节标题，已按句末标点自动切分为 {len(raw_tuples)} 章（每章约 3000-5000 字）。",
                    level="info",
                )
            )
        else:
            first_event_line = events[0][0]
            if first_event_line > 0:
                lead_text = "\n".join(lines[:first_event_line]).strip()
                if count_non_ws_chars(lead_text) >= 120:
                    preface = lead_text
                    warnings.append(
                        ParseWarning(
                            code="preface_detected",
                            message=f"正文前检测到 {count_non_ws_chars(lead_text)} 字引子/简介内容，已提取为简介候选（未丢弃）。",
                            level="info",
                        )
                    )

            current_vol_idx = 0
            current_vol_title = "第一卷 正文"
            seen_volume_titles: list[str] = []

            for i, (line_idx, kind, heading_text) in enumerate(events):
                next_line_idx = events[i + 1][0] if i + 1 < len(events) else len(lines)
                body = "\n".join(lines[line_idx + 1 : next_line_idx]).strip()

                if kind == "volume":
                    current_vol_idx += 1
                    current_vol_title = heading_text
                    seen_volume_titles.append(heading_text)
                    # 若卷标题后紧跟较长卷首引言，附为卷首序章避免内容丢失
                    if count_non_ws_chars(body) >= 120:
                        raw_tuples.extend(
                            self._split_oversized_chapter(
                                f"{heading_text[:80]}·卷序",
                                body,
                                volume_index=current_vol_idx,
                                volume_title=current_vol_title,
                                warnings=warnings,
                            )
                        )
                    continue

                if current_vol_idx == 0:
                    current_vol_idx = 1
                if not body:
                    # 跳过纯目录页或空章噪音
                    warnings.append(
                        ParseWarning(
                            code="empty_chapter_skipped",
                            message=f"跳过无正文的标题行：《{heading_text[:40]}》",
                            level="info",
                        )
                    )
                    continue
                raw_tuples.extend(
                    self._split_oversized_chapter(
                        heading_text,
                        body,
                        volume_index=current_vol_idx,
                        volume_title=current_vol_title,
                        warnings=warnings,
                    )
                )

            if not raw_tuples:
                used_fallback = True
                raw_tuples = self._fallback_split(cleaned)
                warnings.append(
                    ParseWarning(
                        code="fallback_after_empty_filter",
                        message=f"识别到的标题均为无正文目录项，已回退为按标点自动切分（共 {len(raw_tuples)} 章）。",
                        level="warning",
                    )
                )

        all_chapters = [
            ParsedChapter(
                source_index=idx,
                title=title[:120] or f"第{idx}章",
                content=body,
                word_count=count_non_ws_chars(body),
                volume_index=vol_idx,
                volume_title=vol_title[:120] or f"第{vol_idx}卷",
            )
            for idx, (title, body, vol_idx, vol_title) in enumerate(raw_tuples, start=1)
        ]

        all_titles = [ch.title for ch in all_chapters]
        total_detected = len(all_chapters)

        # 按续写截取策略筛选导入范围
        selected = list(all_chapters)
        if extract_mode == "tail":
            keep = max(1, int(tail_chapter_count))
            if total_detected > keep:
                selected = all_chapters[-keep:]
                warnings.append(
                    ParseWarning(
                        code="tail_trimmed",
                        message=f"按「末尾续写」模式已截取最后 {len(selected)} 章（第 {selected[0].source_index} 至 {selected[-1].source_index} 章，原文共 {total_detected} 章）。",
                        level="info",
                    )
                )
        elif extract_mode == "range":
            start_no = max(1, int(range_start or 1))
            end_no = min(total_detected, int(range_end or total_detected))
            if start_no > end_no:
                start_no, end_no = end_no, start_no
            selected = all_chapters[start_no - 1 : end_no]
            if len(selected) < total_detected:
                warnings.append(
                    ParseWarning(
                        code="range_trimmed",
                        message=f"按「指定范围」模式已截取第 {start_no} 至 {end_no} 章（共 {len(selected)} 章，原文共 {total_detected} 章）。",
                        level="info",
                    )
                )

        volumes = self.group_chapters_into_hierarchy(
            selected,
            chapters_per_arc=max(1, int(chapters_per_arc)),
            chapters_per_scene=max(1, int(chapters_per_scene)),
        )
        total_words = sum(ch.word_count for ch in selected)

        return ParsedTxtBook(
            filename=filename,
            inferred_title=inferred_title,
            encoding=encoding,
            preface=preface,
            total_detected_chapters=total_detected,
            selected_chapters=selected,
            all_chapter_titles=all_titles,
            volumes=volumes,
            warnings=warnings,
            total_selected_words=total_words,
            used_fallback_split=used_fallback,
        )

    def parse_bytes(
        self,
        content: bytes,
        *,
        filename: str = "imported.txt",
        extract_mode: ExtractMode = "full",
        tail_chapter_count: int = 20,
        range_start: int | None = None,
        range_end: int | None = None,
        chapters_per_arc: int = 10,
        chapters_per_scene: int = 5,
        enable_weak_headings: bool = False,
    ) -> ParsedTxtBook:
        """从原始字节流解码并解析整本 TXT。"""
        text, encoding, decode_warning = self.decode_bytes(content)
        initial_warnings = [decode_warning] if decode_warning else []
        return self.parse_text(
            text,
            filename=filename,
            encoding=encoding,
            extract_mode=extract_mode,
            tail_chapter_count=tail_chapter_count,
            range_start=range_start,
            range_end=range_end,
            chapters_per_arc=chapters_per_arc,
            chapters_per_scene=chapters_per_scene,
            enable_weak_headings=enable_weak_headings,
            initial_warnings=initial_warnings,
        )

    def group_chapters_into_hierarchy(
        self,
        chapters: list[ParsedChapter],
        *,
        chapters_per_arc: int = 10,
        chapters_per_scene: int = 5,
    ) -> list[ParsedVolumeGroup]:
        """把平铺章节按原卷归属自动编排为 卷 -> 篇章 -> 场景 -> 章节 树结构。"""
        if not chapters:
            return []

        # 按出现顺序聚合卷，保证同一卷内连续章节合并
        vol_buckets: list[tuple[str, list[ParsedChapter]]] = []
        for ch in chapters:
            if not vol_buckets or vol_buckets[-1][0] != ch.volume_title:
                vol_buckets.append((ch.volume_title, [ch]))
            else:
                vol_buckets[-1][1].append(ch)

        volumes: list[ParsedVolumeGroup] = []
        for vol_order, (vol_title, vol_chapters) in enumerate(vol_buckets, start=1):
            arcs: list[ParsedArcGroup] = []
            eff_arc_size = max(1, chapters_per_arc)
            eff_scene_size = max(1, min(chapters_per_scene, eff_arc_size))

            for arc_idx in range(0, len(vol_chapters), eff_arc_size):
                arc_slice = vol_chapters[arc_idx : arc_idx + eff_arc_size]
                arc_order = len(arcs) + 1
                first_src = arc_slice[0].source_index
                last_src = arc_slice[-1].source_index
                arc_title = (
                    f"第{arc_order}篇（第{first_src}-{last_src}章）"
                    if first_src != last_src
                    else f"第{arc_order}篇（第{first_src}章）"
                )
                scenes: list[ParsedSceneGroup] = []
                for sc_idx in range(0, len(arc_slice), eff_scene_size):
                    sc_slice = arc_slice[sc_idx : sc_idx + eff_scene_size]
                    sc_order = len(scenes) + 1
                    sc_first = sc_slice[0].source_index
                    sc_last = sc_slice[-1].source_index
                    sc_title = (
                        f"场景{sc_order}（第{sc_first}-{sc_last}章）"
                        if sc_first != sc_last
                        else f"场景{sc_order}（第{sc_first}章）"
                    )
                    scenes.append(
                        ParsedSceneGroup(
                            order_index=sc_order,
                            title=sc_title[:120],
                            chapters=sc_slice,
                        )
                    )
                arcs.append(
                    ParsedArcGroup(
                        order_index=arc_order,
                        title=arc_title[:120],
                        scenes=scenes,
                    )
                )

            volumes.append(
                ParsedVolumeGroup(
                    order_index=vol_order,
                    title=vol_title[:120] or f"第{vol_order}卷",
                    arcs=arcs,
                )
            )
        return volumes


txt_parser_service = TxtParserService()
