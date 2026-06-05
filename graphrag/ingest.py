"""GraphRAG 入库流水线。

编排：PDF → Marker OCR → 分块 → 实体提取 → 知识图谱 → 存储。
"""

from __future__ import annotations

import gc
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

from graphrag.chunker import chunk_markdown
from graphrag.entity_extractor import extract_entities
from graphrag.graph_builder import build_graph
from graphrag.graph_store import save_graph, load_graph
from graphrag.embedder import embed
from graphrag.retriever import index_entities

import chromadb
_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = _client.get_or_create_collection("academic_papers")

PAPERS_PATH = os.path.join(BASE_DIR, "papers")


def _marker_pdf_to_markdown(pdf_path: str, device: str = "cuda") -> str:
    """使用 Marker 将 PDF 转换为 Markdown（同进程调用）。"""
    import torch
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered

    dtype = torch.float16 if (device == "cuda" and torch.cuda.is_available()) else torch.float32
    model_dict = create_model_dict(device=device, dtype=dtype)
    converter = PdfConverter(artifact_dict=model_dict)
    rendered = converter(pdf_path)
    text, _, _ = text_from_rendered(rendered)

    # 释放 marker 模型的 GPU 显存
    del converter, model_dict, rendered
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return text


def ingest_pdf(
    pdf_path: str,
    llm_client=None,
    model: str = "",
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    batch_size: int = 6,
    ocr_device: str = "cuda",
) -> int:
    """入库单篇 PDF。

    流水线：PDF → Marker → chunks → [实体 → 图谱] → 存储。

    如果未传入 llm_client，则跳过实体提取和图谱构建（纯 RAG 模式）。

    Args:
        pdf_path: PDF 文件路径
        llm_client: OpenAI 兼容的 LLM 客户端（可选）
        model: LLM 模型名称
        chunk_size: 每个 chunk 的最大 token 数
        chunk_overlap: chunk 之间的重叠量
        batch_size: 实体提取时每次 LLM 调用的 chunk 数
        ocr_device: Marker OCR 使用的设备

    Returns:
        入库的 chunk 数量（已入库则返回 0）
    """
    filename = os.path.basename(pdf_path)
    base_name = filename.replace(".pdf", "")

    # ── 检查是否已入库 ──
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        return 0

    # ── 第 1 步：PDF → Markdown ──
    print(f"  [1/3] Marker OCR ({filename})...")
    markdown = _marker_pdf_to_markdown(pdf_path, device=ocr_device)

    # ── 第 2 步：分块 + 入库 ──
    print(f"  [2/3] 分块...")
    chunks = chunk_markdown(markdown, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    paper_title = chunks[0].section_title if chunks else ""
    if not chunks:
        return 0

    # 存入 ChromaDB
    ids = [f"{filename}_{i}" for i in range(len(chunks))]
    documents = [c.text for c in chunks]
    metadatas = [
        {"source": filename, "section_title": c.section_title}
        for c in chunks
    ]
    collection.add(ids=ids, embeddings=embed(documents),
                   documents=documents, metadatas=metadatas)

    # ── 第 3 步：实体提取 + 图谱构建（可选）──
    if llm_client and model:
        print(f"  [3/3] 实体提取 ({len(chunks)} chunks, batch={batch_size})...")
        entities, relations = extract_entities(
            chunks, llm_client, model,
            batch_size=batch_size, paper_title=paper_title,
        )
        print(f"    实体: {len(entities)}, 关系: {len(relations)}")

        print(f"  [3/3] 图谱构建 + 索引...")
        kg = build_graph(entities, relations)
        print(f"    图谱: {kg.graph.number_of_nodes()} 节点, "
              f"{kg.graph.number_of_edges()} 边, "
              f"{len(kg.community_labels)} 个社区")

        save_graph(kg, base_name)
        index_entities(filename, kg)
        print(f"    已索引 {len(kg.entity_index)} 个实体")
    else:
        print(f"  跳过实体提取（未配置 LLM）")

    return len(chunks)


def ingest_all(llm_client=None, model: str = "", *, ocr_device: str = "cuda") -> dict:
    """批量入库 papers 目录下的所有 PDF。"""
    os.makedirs(PAPERS_PATH, exist_ok=True)
    results: dict[str, int] = {}
    for f in sorted(os.listdir(PAPERS_PATH)):
        if f.endswith(".pdf"):
            print(f"\n=== {f} ===")
            results[f] = ingest_pdf(
                os.path.join(PAPERS_PATH, f),
                llm_client, model,
                ocr_device=ocr_device,
            )
    return results
