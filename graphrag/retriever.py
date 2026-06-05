"""混合检索引擎：向量检索 + 图遍历 + 重排序。

四阶段流水线：
  1. LLM 查询变体生成 → 提高召回覆盖面
  2. 实体向量检索 + 1-hop 图遍历 → 从知识图谱找关联段落
  3. 多路密集块检索（并行 + 论文增强）
  4. BGE-Reranker 交叉编码器精排
"""

from __future__ import annotations

import os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "academic_papers"
ENTITY_COLLECTION_NAME = "paper_entities"

from graphrag.embedder import embed
from graphrag.query_utils import generate_query_variants, route_papers, dynamic_topk
from graphrag.reranker import rerank
from graphrag.graph_builder import KnowledgeGraph
from graphrag.graph_store import load_graph

import chromadb
_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = _client.get_or_create_collection(COLLECTION_NAME)
entity_collection = _client.get_or_create_collection(ENTITY_COLLECTION_NAME)


def index_entities(filename: str, kg: KnowledgeGraph) -> int:
    """将实体描述索引到 ChromaDB，用于向量检索。

    Args:
        filename: 来源 PDF 文件名（如 'paper.pdf'）
        kg: 包含实体的知识图谱

    Returns:
        已索引的实体数量
    """
    if not kg.entity_index:
        return 0

    # 清除该文件的旧索引
    existing = entity_collection.get(where={"source": filename})
    if existing["ids"]:
        entity_collection.delete(ids=existing["ids"])

    ids, documents, metadatas = [], [], []
    for name, e in kg.entity_index.items():
        ids.append(f"{filename}_{name}")
        documents.append(f"[{e.type}] {name}: {e.description}")
        community_id = kg.communities.get(name, -1)
        metadatas.append({
            "source": filename,
            "entity_name": name,
            "entity_type": e.type,
            "community_id": community_id,
        })

    embeddings = embed(documents)
    entity_collection.add(
        ids=ids, embeddings=embeddings,
        documents=documents, metadatas=metadatas,
    )
    return len(ids)


def _search_entities(query: str, top_k: int = 5) -> list[dict]:
    """向量检索实体描述，返回实体元数据。"""
    if entity_collection.count() == 0:
        return []
    q_embed = embed([query])[0]
    results = entity_collection.query(
        query_embeddings=[q_embed],
        n_results=min(top_k, entity_collection.count()),
    )
    if not results["metadatas"] or not results["metadatas"][0]:
        return []
    return [
        {"name": m["entity_name"], "source": m["source"], "type": m["entity_type"]}
        for m in results["metadatas"][0]
    ]


def _graph_retrieve(
    seed_entities: list[dict],
    kg_map: dict[str, KnowledgeGraph],
    hops: int = 1,
) -> list[str]:
    """从种子实体出发遍历图，收集相关 chunk 引用。

    Args:
        seed_entities: 实体检索返回的种子实体列表
        kg_map: filename → KnowledgeGraph 缓存
        hops: 图遍历深度

    Returns:
        格式为 "filename:section_title" 的 chunk 引用列表
    """
    seen_chunks: set[str] = set()
    for entity in seed_entities:
        filename = entity["source"]
        if filename not in kg_map:
            kg = load_graph(filename.replace(".pdf", ""))
            if kg is None:
                continue
            kg_map[filename] = kg
        else:
            kg = kg_map[filename]

        from graphrag.graph_builder import get_neighbor_entities
        neighbors = get_neighbor_entities(kg, entity["name"], hops=hops)
        for neighbor_ent, dist in neighbors:
            for sid in neighbor_ent.source_ids:
                seen_chunks.add(f"{filename}:{sid}")

    return list(seen_chunks)


def retrieve_and_rerank(
    query: str,
    llm_client,
    model: str,
    n_results: int = 5,
    history: list = None,
    summary: str = "",
    on_progress: callable = None,
) -> dict:
    """四阶段混合检索主函数。

    Args:
        query: 用户查询字符串
        llm_client: OpenAI 兼容的 LLM 客户端
        model: LLM 模型名称
        n_results: 最终返回的结果数量
        history: 对话历史（用于上下文感知变体生成）
        summary: 对话摘要
        on_progress: 进度回调 (stage, state, message)

    Returns:
        {"chunks": [...], "timings": {...}, "variants": [...]}
    """
    timings: dict[str, float] = {}
    kg_map: dict[str, KnowledgeGraph] = {}

    # Phase 1: LLM 查询变体生成
    t0 = time.perf_counter()
    if on_progress:
        on_progress("variants", "running", "生成查询变体...")
    variants = generate_query_variants(
        query, llm_client, model, history=history, summary=summary,
    )
    timings["variants"] = round(time.perf_counter() - t0, 2)

    # Phase 2: 实体检索 + 图遍历
    t0 = time.perf_counter()
    if on_progress:
        on_progress("graph", "running", "实体检索 + 图遍历...")

    seed_entities = _search_entities(query, top_k=5)
    graph_chunks = _graph_retrieve(seed_entities, kg_map, hops=1)
    timings["graph"] = round(time.perf_counter() - t0, 2)
    if on_progress:
        on_progress("graph", "done",
                    f"图检索: {len(seed_entities)} 个种子实体 → {len(graph_chunks)} 条关联路径")

    # Phase 3: 多路密集块检索（并行执行）
    t0 = time.perf_counter()
    if on_progress:
        on_progress("retrieval", "running",
                    f"向量检索中 ({len(variants)} 个变体)...")

    boost_papers = route_papers(query, top_k=dynamic_topk())

    def _retrieve_one(q: str):
        q_embed = embed([q])[0]
        r_all = collection.query(query_embeddings=[q_embed], n_results=5)
        docs = list(r_all["documents"][0])
        srcs = [m["source"] for m in r_all.get("metadatas", [[]])[0]]
        # 对路由到的论文额外拉取 top-3
        if boost_papers:
            r_boost = collection.query(
                query_embeddings=[q_embed], n_results=3,
                where={"source": {"$in": boost_papers}},
            )
            docs_extra = list(r_boost["documents"][0])
        else:
            docs_extra = []
        return docs, srcs, docs_extra

    with ThreadPoolExecutor(max_workers=len(variants)) as executor:
        futures = {executor.submit(_retrieve_one, q): q for q in variants}
        seen = set()
        graph_boosted, other_candidates = [], []
        for future in as_completed(futures):
            docs, srcs, docs_extra = future.result()
            # 图相关的 chunk 优先排序
            for doc, src in zip(docs, srcs):
                if doc not in seen:
                    seen.add(doc)
                    key = f"{src}:..."
                    graph_related = any(
                        key.startswith(gc.split(":")[0] + ":")
                        for gc in graph_chunks
                    )
                    if graph_related:
                        graph_boosted.append(doc)
                    elif src in boost_papers:
                        graph_boosted.append(doc)
                    else:
                        other_candidates.append(doc)
            for doc in docs_extra:
                if doc not in seen:
                    seen.add(doc)
                    graph_boosted.append(doc)

    candidates = graph_boosted + other_candidates
    timings["retrieval"] = round(time.perf_counter() - t0, 2)

    # Phase 4: 重排序
    t0 = time.perf_counter()
    if candidates:
        if on_progress:
            on_progress("rerank", "running", "重排序中...")
        final = rerank(query, candidates, top_n=n_results)
    else:
        final = []
    timings["rerank"] = round(time.perf_counter() - t0, 2)

    return {"chunks": final, "timings": timings, "variants": variants}


def retrieve(query: str, n_results: int = 5) -> list[str]:
    """简单向量检索（向后兼容）。"""
    q_embed = embed([query])[0]
    results = collection.query(query_embeddings=[q_embed], n_results=n_results)
    return results["documents"][0]
