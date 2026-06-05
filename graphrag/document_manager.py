"""文档管理模块：论文的列表、重命名、删除、切片查看。

直接操作 ChromaDB 集合和图数据文件。
"""

from __future__ import annotations

import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS_PATH = os.path.join(BASE_DIR, "papers")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

from graphrag.graph_store import delete_graph

import chromadb
_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = _client.get_or_create_collection("academic_papers")


def list_documents() -> list[dict]:
    """列出所有已入库的文档及其 chunk 数量。"""
    results = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for m in results["metadatas"] or []:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return [{"文件名": k, "段落数": v} for k, v in sorted(counts.items())]


def get_document_chunks(filename: str) -> dict:
    """获取指定文档的所有切片。"""
    chunks_result = collection.get(
        where={"source": filename},
        include=["documents", "metadatas"],
    )
    docs = chunks_result["documents"] or []
    metas = chunks_result["metadatas"] or []

    chunks = []
    for doc, meta in zip(docs, metas):
        if meta:
            chunks.append({
                "text": doc,
                "section": meta.get("section_title", ""),
            })
        else:
            chunks.append(doc)

    return {"chunks": chunks}


def rename_document(old_name: str, new_name: str) -> bool:
    """重命名文档：更新 PDF 文件名和 ChromaDB 中所有相关元数据。"""
    if not new_name.endswith(".pdf"):
        new_name += ".pdf"
    if old_name == new_name:
        return False

    old_path = os.path.join(PAPERS_PATH, old_name)
    new_path = os.path.join(PAPERS_PATH, new_name)
    if not os.path.exists(old_path) or os.path.exists(new_path):
        return False

    os.rename(old_path, new_path)

    # 更新 chunks 元数据中的 source 字段
    existing = collection.get(where={"source": old_name})
    if existing["ids"]:
        collection.update(
            ids=existing["ids"],
            metadatas=[{"source": new_name}] * len(existing["ids"]),
        )

    return True


def delete_document(filename: str) -> int:
    """删除文档：移除 ChromaDB 条目、图文件、PDF 文件。"""
    existing = collection.get(where={"source": filename})
    count = 0
    if existing["ids"]:
        count = len(existing["ids"])
        collection.delete(ids=existing["ids"])

    # 删除图谱数据
    delete_graph(filename.replace(".pdf", ""))

    # 删除 PDF 文件
    pdf_path = os.path.join(PAPERS_PATH, filename)
    if os.path.exists(pdf_path):
        os.remove(pdf_path)

    return count
