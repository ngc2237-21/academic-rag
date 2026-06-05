"""查询工具模块：查询变体生成、论文路由、动态 top-k。

依赖：embedder（向量化）、ChromaDB（chunk 集合）。
"""

from __future__ import annotations

import math
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from graphrag.embedder import embed

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = _client.get_or_create_collection("academic_papers")


# ── 查询变体生成 ──────────────────────────────────────────────────

def generate_query_variants(
    query: str,
    llm_client,
    model: str,
    history: list | None = None,
    summary: str = "",
) -> list[str]:
    """利用 LLM 根据对话上下文生成 3 个检索变体，提高召回覆盖。"""
    context_parts = []
    if summary:
        context_parts.append(f"对话摘要：{summary}")
    if history and len(history) >= 2:
        recent_text = "\n".join(
            f"{'用户' if m['role'] == 'user' else '助手'}: {m['content'][:300]}"
            for m in history[-4:]
        )
        context_parts.append(f"最近对话：\n{recent_text}")

    if context_parts:
        prompt = (
            f"{chr(10).join(context_parts)}\n\n"
            f"当前查询：{query}\n\n"
            f"为上述查询生成 3 个不同的检索变体，每行一个，不要编号："
        )
    else:
        prompt = (
            f"为以下查询生成 3 个不同的检索变体，每行一个，不要编号：\n{query}"
        )

    try:
        resp = llm_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
        )
        lines = [
            l.strip()
            for l in resp.choices[0].message.content.strip().splitlines()
            if l.strip()
        ]
        return list(dict.fromkeys([query] + lines[:3]))
    except Exception:
        return [query]


# ── 论文路由 ───────────────────────────────────────────────────

def route_papers(query: str, top_k: int = 3) -> list[str]:
    """通过 chunk 级向量检索将查询路由到相关论文。"""
    if collection.count() == 0:
        return []
    q_embed = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_embed],
        n_results=min(top_k * 10, collection.count()),
    )
    if not results["metadatas"] or not results["metadatas"][0]:
        return []
    sources = list(dict.fromkeys(m["source"] for m in results["metadatas"][0]))
    return sources[:top_k]


def dynamic_topk() -> int:
    """根据知识库规模动态计算最佳 top-k 值。"""
    n = collection.count()
    if n == 0:
        return 0
    return max(3, min(math.ceil(n * 0.4), 12))
