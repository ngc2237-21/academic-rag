"""文本分块模块：封装 SectionAwareSplitter，提供 token 级分块。

将 PDF 转换后的 Markdown 切分为带章节元数据的语义完整片段。
"""

from __future__ import annotations

import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from section_splitter import SectionAwareSplitter, Chunk


def chunk_markdown(
    markdown_text: str,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    use_tokens: bool = True,
) -> list[Chunk]:
    """将 Markdown 文本切分为 section-aware chunks。

    Args:
        markdown_text: 完整文档 Markdown 字符串
        chunk_size: 每个 chunk 的最大 token 数（use_tokens=False 时指字符数）
        chunk_overlap: 相邻 chunk 之间的重叠量
        use_tokens: 是否使用 tiktoken cl100k_base 做 token 级切分

    Returns:
        携带 section_title 元数据的 Chunk 对象列表
    """
    length_fn = SectionAwareSplitter.tiktoken_length_fn() if use_tokens else None
    splitter = SectionAwareSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=length_fn,
    )
    return splitter.split_text(markdown_text)
