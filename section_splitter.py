"""学术论文专用分块器。

解析 Markdown 标题构建章节树，先在章节边界处切分，
再在章节内部递归字符切分。公式、表格、伪代码等受保护区域保持完整。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── 正则模式 ───────────────────────────────────────────────────
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
# 独立成行的粗体文本 — 一些 OCR 引擎的隐式标题
_BOLD_HEADING_RE = re.compile(
    r"^\*\*([A-Z0-9][^\n]{1,100}?)\*\*$", re.MULTILINE
)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_DISPLAY_MATH_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_HTML_TABLE_RE = re.compile(r"<table[\s\S]*?</table>", re.IGNORECASE)
_LATEX_ALGORITHM_RE = re.compile(
    r"\\begin\{(?:algorithm|algorithmic)\}[\s\S]*?\\end\{(?:algorithm|algorithmic)\}"
)
_TABLE_RE = re.compile(
    r"\|[^\n]+\|\s*\n\|[\s:\-|]+\|\s*\n(?:\|[^\n]*\|\s*\n)*",
    re.MULTILINE,
)
# 含 sup 标签的作者行 — 非真正章节标题
_METADATA_HEADING_RE = re.compile(r"<sup>")
# 章节级保护：算法伪代码和证明
_ALGORITHM_HEADING_RE = re.compile(r"^Algorithm\b", re.IGNORECASE)
_PROOF_HEADING_RE = re.compile(r"^Proof\b", re.IGNORECASE)


@dataclass
class Chunk:
    """分块器产出的单个文本片段"""

    text: str
    section_title: str = ""
    oversized: bool = False


class SectionAwareSplitter:
    """按章节边界和保护区切分 Markdown 文本。

    算法流程：
    1. 解析 Markdown 标题 + 粗体隐式标题
    2. 过滤作者行等元数据标题
    3. 在标题之间提取章节内容
    4. 对大章节子切分，保护公式/表格/伪代码不被截断
    5. 可选地给每个 chunk 追加章节上下文前缀
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
        include_section_context: bool = True,
        length_function=None,  # str → int，默认 len() 按字符
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", " "]
        self.include_section_context = include_section_context
        self._len = length_function or len

    @staticmethod
    def tiktoken_length_fn(model: str = "cl100k_base"):
        """返回基于 tiktoken 的 token 计数函数。"""
        import tiktoken
        enc = tiktoken.get_encoding(model)
        return lambda text: len(enc.encode(text))

    # ── 公开 API ──────────────────────────────────────────────

    def split_text(self, markdown_text: str) -> list[Chunk]:
        """将 Markdown 文本切分为 section-aware chunks。"""
        fences = self._find_code_fences(markdown_text)
        headings = self._parse_headings(markdown_text, fences)

        if not headings:
            return self._fallback_split(markdown_text)

        sections = self._extract_sections(markdown_text, headings)
        chunks: list[Chunk] = []
        for sec in sections:
            chunks.extend(self._subsplit_section(sec))
        return chunks

    # ── 代码围栏检测 ──────────────────────────────────────────

    @staticmethod
    def _find_code_fences(text: str) -> list[tuple[int, int]]:
        """返回围栏代码块的 (起始位置, 结束位置)。"""
        return [(m.start(), m.end()) for m in _CODE_FENCE_RE.finditer(text)]

    # ── 标题解析 ─────────────────────────────────────────────

    @staticmethod
    def _parse_headings(
        text: str, fences: list[tuple[int, int]]
    ) -> list[tuple[int, str]]:
        """解析 Markdown 标题 + 粗体隐式标题。

        跳过围栏代码块内的标题。粗体标题来自 OCR 引擎输出。

        返回 (字符位置, 标题文本) 的列表。
        """
        headings: list[tuple[int, str]] = []

        # 标准 Markdown 标题：### Title
        for m in _HEADING_RE.finditer(text):
            pos = m.start()
            inside_fence = any(s <= pos < e for s, e in fences)
            if not inside_fence:
                title = m.group(2).strip().strip("*").strip()
                if title:
                    headings.append((pos, title))

        # 隐式标题：独立成行的 **bold text**（OCR 回退方案）
        for m in _BOLD_HEADING_RE.finditer(text):
            pos = m.start()
            inside_fence = any(s <= pos < e for s, e in fences)
            if not inside_fence:
                title = m.group(1).strip()
                dup = any(abs(pos - h[0]) <= 5 for h in headings)
                if not dup:
                    headings.append((pos, title))

        headings.sort(key=lambda x: x[0])
        return headings

    # ── 章节提取 ─────────────────────────────────────────────

    @staticmethod
    def _extract_sections(
        text: str, headings: list[tuple[int, str]]
    ) -> list[_Section]:
        """在标题边界之间提取内容，过滤元数据标题。"""
        sections: list[_Section] = []

        for i, (pos, title) in enumerate(headings):
            line_end = text.index("\n", pos) + 1 if "\n" in text[pos:] else len(text)
            content_end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
            content = text[line_end:content_end].strip()

            # 跳过带 sup 标签的作者行
            if _METADATA_HEADING_RE.search(title):
                continue

            is_protected = bool(
                _ALGORITHM_HEADING_RE.match(title)
                or _PROOF_HEADING_RE.match(title)
            )

            sections.append(_Section(
                title=title, content=content, is_protected=is_protected,
            ))

        # 前言：第一个标题之前的内容
        if headings:
            preamble_end = headings[0][0]
            preamble = text[:preamble_end].strip()
            if preamble:
                sections.insert(0, _Section(title="", content=preamble))

        return sections

    # ── 保护区检测 ───────────────────────────────────────────

    def _find_protected_regions(self, text: str) -> list[tuple[int, int]]:
        """查找受保护区域：围栏代码、表格、显示公式、算法环境。

        先匹配外层容器，再匹配内层元素，内层重叠会自动过滤。
        返回排好序、无重叠的 (起始位置, 结束位置) 列表。
        """
        spans: list[tuple[int, int]] = []

        # 外层容器优先
        for m in _CODE_FENCE_RE.finditer(text):
            spans.append((m.start(), m.end()))

        for m in _HTML_TABLE_RE.finditer(text):
            spans.append((m.start(), m.end()))

        for m in _LATEX_ALGORITHM_RE.finditer(text):
            spans.append((m.start(), m.end()))

        for m in _TABLE_RE.finditer(text):
            spans.append((m.start(), m.end()))

        # 内层元素次之
        for m in _DISPLAY_MATH_RE.finditer(text):
            spans.append((m.start(), m.end()))

        # 去掉被包含在其他 span 中的 span
        filtered: list[tuple[int, int]] = []
        for s in spans:
            if any(f[0] <= s[0] and s[1] <= f[1] for f in filtered):
                continue
            filtered.append(s)

        return sorted(filtered, key=lambda x: x[0])

    # ── 内容分段 ─────────────────────────────────────────────

    @staticmethod
    def _segment_content(
        text: str, protected_spans: list[tuple[int, int]]
    ) -> list[tuple[str, bool]]:
        """将文本按保护区边界切分为 (文本, 是否受保护) 的片段列表。"""
        segments: list[tuple[str, bool]] = []
        pos = 0
        for start, end in protected_spans:
            if pos < start:
                segments.append((text[pos:start], False))
            segments.append((text[start:end], True))
            pos = end
        if pos < len(text):
            segments.append((text[pos:], False))
        return segments

    # ── 引语提取 ─────────────────────────────────────────────

    _SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

    @staticmethod
    def _leading_context(text: str, max_sentences: int = 2) -> str:
        """从文本中提取最后几句作为引语上下文。"""
        sentences = SectionAwareSplitter._SENTENCE_BOUNDARY_RE.split(text.strip())
        n = min(max_sentences, len(sentences))
        if n == 0:
            return ""
        return " ".join(sentences[-n:])

    # ── 公式片段合并 ─────────────────────────────────────────

    @staticmethod
    def _merge_math_segments(
        segments: list[tuple[str, bool]],
    ) -> list[tuple[str, bool]]:
        """将显示公式段合并到相邻文本段中。

        $$...$$ 公式与周围文本紧密耦合，独立成 chunk 会破坏上下文。
        表格、代码等结构块仍保持独立。
        """
        if not segments:
            return segments

        merged: list[tuple[str, bool]] = []
        buffer = ""
        for text, is_protected in segments:
            if is_protected and text.startswith("$$"):
                buffer += text
            elif not is_protected:
                buffer += text
            else:
                if buffer:
                    merged.append((buffer, False))
                    buffer = ""
                merged.append((text, True))
        if buffer:
            merged.append((buffer, False))
        return merged

    # ── 子切分 ───────────────────────────────────────────────

    def _subsplit_section(self, section: _Section) -> list[Chunk]:
        """将单个章节子切分，保持保护区完整。"""
        if not section.content:
            return []

        # 章节级保护（Algorithm / Proof）
        if section.is_protected:
            text = self._enrich(section.content, section.title)
            return [
                Chunk(
                    text=text,
                    section_title=section.title,
                    oversized=self._len(section.content) > self.chunk_size,
                )
            ]

        protected_spans = self._find_protected_regions(section.content)

        # 短内容且无保护区 → 单 chunk
        if not protected_spans and self._len(section.content) <= self.chunk_size:
            text = self._enrich(section.content, section.title)
            return [Chunk(text=text, section_title=section.title)]

        segments = self._segment_content(section.content, protected_spans)
        segments = self._merge_math_segments(segments)
        chunks: list[Chunk] = []
        preceding_text = ""  # 用于结构化保护区的前文引语
        for seg_text, is_protected in segments:
            if not seg_text:
                continue
            if is_protected:
                context = self._leading_context(preceding_text)
                if context:
                    seg_text = context + "\n\n" + seg_text
                text = self._enrich(seg_text, section.title)
                chunks.append(
                    Chunk(
                        text=text,
                        section_title=section.title,
                        oversized=self._len(seg_text) > self.chunk_size,
                    )
                )
            else:
                preceding_text = seg_text
                chunks.extend(self._split_text_segment(seg_text, section))

        return chunks

    def _split_text_segment(self, text: str, section: _Section) -> list[Chunk]:
        """对非保护区文本段执行递归字符切分。"""
        if self._len(text) <= self.chunk_size:
            return [
                Chunk(
                    text=self._enrich(text, section.title),
                    section_title=section.title,
                )
            ]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=self._len,
        )
        parts = splitter.split_text(text)
        return [
            Chunk(text=self._enrich(p, section.title), section_title=section.title)
            for p in parts
        ]

    # ── 辅助函数 ─────────────────────────────────────────────

    def _enrich(self, text: str, section_title: str) -> str:
        """给 chunk 文本追加章节上下文前缀。"""
        if self.include_section_context and section_title:
            return f"[Section: {section_title}]\n\n{text}"
        return text

    def _fallback_split(self, text: str) -> list[Chunk]:
        """无标题时回退到纯递归字符切分。"""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=self._len,
        )
        parts = splitter.split_text(text)
        return [Chunk(text=p) for p in parts]


@dataclass
class _Section:
    """内部数据结构：从 Markdown 中提取的单个章节"""

    title: str
    content: str
    is_protected: bool = False
