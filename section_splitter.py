"""Section-aware text splitter for academic papers.

Parses markdown headings to split text at section boundaries, then
sub-splits large sections using recursive character splitting.
Protected regions (math, tables, pseudocode, code fences) are kept
intact during splitting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── Regex patterns ───────────────────────────────────────────────────
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
# Bold text on its own line — implicit heading from some OCR engines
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
# Author lines with affiliation superscripts — not real sections
_METADATA_HEADING_RE = re.compile(r"<sup>")
# Section-level protection: algorithm pseudocode and proofs
_ALGORITHM_HEADING_RE = re.compile(r"^Algorithm\b", re.IGNORECASE)
_PROOF_HEADING_RE = re.compile(r"^Proof\b", re.IGNORECASE)


@dataclass
class Chunk:
    """A single chunk produced by section-aware splitting."""

    text: str
    section_title: str = ""
    oversized: bool = False


class SectionAwareSplitter:
    """Split markdown text into chunks respecting section boundaries.

    Algorithm:
    1. Parse markdown headings + bold-text implicit headings
    2. Filter metadata headings (author lines)
    3. Extract content between heading boundaries
    4. Sub-split large sections, keeping math/tables/pseudocode intact
    5. Optionally prepend section context to each chunk
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
        include_section_context: bool = True,
        length_function=None,  # str -> int, default len() for chars
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", " "]
        self.include_section_context = include_section_context
        self._len = length_function or len

    @staticmethod
    def tiktoken_length_fn(model: str = "cl100k_base"):
        """Return a token-counting length function using tiktoken."""
        import tiktoken
        enc = tiktoken.get_encoding(model)
        return lambda text: len(enc.encode(text))

    # ── Public API ──────────────────────────────────────────────────

    def split_text(self, markdown_text: str) -> list[Chunk]:
        """Split markdown text into section-aware chunks."""
        fences = self._find_code_fences(markdown_text)
        headings = self._parse_headings(markdown_text, fences)

        if not headings:
            return self._fallback_split(markdown_text)

        sections = self._extract_sections(markdown_text, headings)
        chunks: list[Chunk] = []
        for sec in sections:
            chunks.extend(self._subsplit_section(sec))
        return chunks

    # ── Code fence detection ────────────────────────────────────────

    @staticmethod
    def _find_code_fences(text: str) -> list[tuple[int, int]]:
        """Return (start, end) positions of fenced code blocks."""
        return [(m.start(), m.end()) for m in _CODE_FENCE_RE.finditer(text)]

    # ── Heading parsing ─────────────────────────────────────────────

    @staticmethod
    def _parse_headings(
        text: str, fences: list[tuple[int, int]]
    ) -> list[tuple[int, str]]:
        """Parse markdown headings + bold-text implicit headings.

        Skips headings inside code fences. Bold-text headings from
        OCR engines are treated as section boundaries.

        Returns list of (character_position, heading_title).
        """
        headings: list[tuple[int, str]] = []

        # Regular markdown headings: ### Title
        for m in _HEADING_RE.finditer(text):
            pos = m.start()
            inside_fence = any(s <= pos < e for s, e in fences)
            if not inside_fence:
                title = m.group(2).strip().strip("*").strip()
                if title:
                    headings.append((pos, title))

        # Implicit headings: standalone **bold text** line (OCR fallback)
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

    # ── Section extraction ──────────────────────────────────────────

    @staticmethod
    def _extract_sections(
        text: str, headings: list[tuple[int, str]]
    ) -> list[_Section]:
        """Extract content between heading boundaries.

        Filters out metadata headings (author lines with superscripts).
        """
        sections: list[_Section] = []

        for i, (pos, title) in enumerate(headings):
            line_end = text.index("\n", pos) + 1 if "\n" in text[pos:] else len(text)
            content_end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
            content = text[line_end:content_end].strip()

            # Skip author lines with affiliation superscripts
            if _METADATA_HEADING_RE.search(title):
                continue

            is_protected = bool(
                _ALGORITHM_HEADING_RE.match(title)
                or _PROOF_HEADING_RE.match(title)
            )

            sections.append(_Section(title=title, content=content, is_protected=is_protected))

        # Preamble: content before first heading
        if headings:
            preamble_end = headings[0][0]
            preamble = text[:preamble_end].strip()
            if preamble:
                sections.insert(0, _Section(title="", content=preamble))

        return sections

    # ── Protected region detection ──────────────────────────────────

    def _find_protected_regions(self, text: str) -> list[tuple[int, int]]:
        """Find protected regions: code fences, tables, display math, algorithms.

        Outer regions are matched first so inner overlaps are filtered out.
        Returns sorted, non-overlapping (start, end) spans.
        """
        spans: list[tuple[int, int]] = []

        # Outer containers first
        for m in _CODE_FENCE_RE.finditer(text):
            spans.append((m.start(), m.end()))

        for m in _HTML_TABLE_RE.finditer(text):
            spans.append((m.start(), m.end()))

        for m in _LATEX_ALGORITHM_RE.finditer(text):
            spans.append((m.start(), m.end()))

        for m in _TABLE_RE.finditer(text):
            spans.append((m.start(), m.end()))

        # Inner elements last
        for m in _DISPLAY_MATH_RE.finditer(text):
            spans.append((m.start(), m.end()))

        # Remove spans that are contained within other spans
        filtered: list[tuple[int, int]] = []
        for s in spans:
            if any(f[0] <= s[0] and s[1] <= f[1] for f in filtered):
                continue
            filtered.append(s)

        return sorted(filtered, key=lambda x: x[0])

    # ── Content segmentation ────────────────────────────────────────

    @staticmethod
    def _segment_content(
        text: str, protected_spans: list[tuple[int, int]]
    ) -> list[tuple[str, bool]]:
        """Split text into (text, is_protected) segments alternating at span boundaries."""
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

    # ── Leading context extraction ────────────────────────────────────

    _SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

    @staticmethod
    def _leading_context(text: str, max_sentences: int = 2) -> str:
        """Extract the last few sentences from text as lead-in context."""
        sentences = SectionAwareSplitter._SENTENCE_BOUNDARY_RE.split(text.strip())
        n = min(max_sentences, len(sentences))
        if n == 0:
            return ""
        return " ".join(sentences[-n:])

    # ── Math segment merging ─────────────────────────────────────────

    @staticmethod
    def _merge_math_segments(
        segments: list[tuple[str, bool]],
    ) -> list[tuple[str, bool]]:
        """Merge display-math segments into adjacent text segments.

        $$...$$ formulas are tightly coupled with surrounding text, so
        splitting them into standalone chunks destroys context.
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

    # ── Sub-splitting ───────────────────────────────────────────────

    def _subsplit_section(self, section: _Section) -> list[Chunk]:
        """Sub-split a single section into chunks, keeping protected regions intact."""
        if not section.content:
            return []

        # Section-level protection (Algorithm / Proof)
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

        # Short content without protected regions — single chunk
        if not protected_spans and self._len(section.content) <= self.chunk_size:
            text = self._enrich(section.content, section.title)
            return [Chunk(text=text, section_title=section.title)]

        segments = self._segment_content(section.content, protected_spans)
        segments = self._merge_math_segments(segments)
        chunks: list[Chunk] = []
        preceding_text = ""  # track text before structural blocks for context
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
        """Split a non-protected text segment with recursive splitting."""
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

    # ── Helpers ─────────────────────────────────────────────────────

    def _enrich(self, text: str, section_title: str) -> str:
        """Prepend section context to chunk text."""
        if self.include_section_context and section_title:
            return f"[Section: {section_title}]\n\n{text}"
        return text

    def _fallback_split(self, text: str) -> list[Chunk]:
        """Fallback: split text without heading guidance."""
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
    """Internal: a single section extracted from markdown."""

    title: str
    content: str
    is_protected: bool = False
