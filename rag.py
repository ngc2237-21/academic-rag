import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import fitz  # PyMuPDF
import chromadb
import ollama
#from sentence_transformers import CrossEncoder
from FlagEmbedding import FlagReranker
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
PAPERS_PATH = os.path.join(BASE_DIR, "papers")
EMBED_MODEL = "bge-m3"
COLLECTION_NAME = "academic_papers"

_reranker = FlagReranker('C:/Users/NGC2237/.cache/modelscope/hub/models/BAAI/bge-reranker-v2-m3', use_fp16=True)
_reranker.model = _reranker.model.cuda().half()

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(COLLECTION_NAME)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", "。", ".", " "],
)


def extract_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    return "\n".join(page.get_text() for page in doc)


def embed(texts: list[str]) -> list[list[float]]:
    return [ollama.embeddings(model=EMBED_MODEL, prompt=t)["embedding"] for t in texts]


def ingest_pdf(pdf_path: str) -> int:
    filename = os.path.basename(pdf_path)
    if collection.get(where={"source": filename})["ids"]:
        return 0
    text = extract_text(pdf_path)
    chunks = splitter.split_text(text)
    ids = [f"{filename}_{i}" for i in range(len(chunks))]
    collection.add(
        ids=ids,
        embeddings=embed(chunks),
        documents=chunks,
        metadatas=[{"source": filename} for _ in chunks],
    )
    return len(chunks)


def ingest_all() -> dict:
    os.makedirs(PAPERS_PATH, exist_ok=True)
    return {f: ingest_pdf(os.path.join(PAPERS_PATH, f))
            for f in os.listdir(PAPERS_PATH) if f.endswith(".pdf")}


def retrieve(query: str, n_results: int = 5) -> list[str]:
    q_embed = embed([query])[0]
    results = collection.query(query_embeddings=[q_embed], n_results=n_results)
    return results["documents"][0]


def list_documents() -> list[dict]:
    results = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for m in (results["metadatas"] or []):
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return [{"文件名": k, "段落数": v} for k, v in sorted(counts.items())]


def delete_document(filename: str) -> int:
    existing = collection.get(where={"source": filename})
    if not existing["ids"]:
        return 0
    count = len(existing["ids"])
    collection.delete(ids=existing["ids"])
    pdf_path = os.path.join(PAPERS_PATH, filename)
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    return count


def _generate_query_variants(query: str, llm_client, model: str,
                              history: list = None, summary: str = "") -> list[str]:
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
            f"当前问题：{query}\n\n"
            f"为以上问题生成3个不同的检索查询变体"
            f"（如果是基于历史的追问，请根据对话上下文将问题改写为完整的独立查询），"
            f"每行一个，不要编号："
        )
    else:
        prompt = f"为以下问题生成3个不同的检索查询变体，每行一个，不要编号：\n{query}"

    resp = llm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    lines = [l.strip() for l in resp.choices[0].message.content.strip().splitlines() if l.strip()]
    return list(dict.fromkeys([query] + lines[:3]))


def _rerank(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    pairs = [[query, doc] for doc in documents]
    scores = _reranker.compute_score(pairs, normalize=True)
    scored = [(float(s), d) for s, d in zip(scores, documents) if float(s) >= 0.1]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:top_n]]


def retrieve_and_rerank(query: str, llm_client, model: str, n_results: int = 5,
                        history: list = None, summary: str = "",
                        on_progress: callable = None) -> dict:
    """返回 {"chunks": [...], "timings": {...}, "variants": [...]}"""
    timings = {}

    # 阶段 1: 查询变体生成
    t0 = time.perf_counter()
    if on_progress:
        on_progress("variants", "running", "正在生成查询变体...")
    variants = _generate_query_variants(query, llm_client, model,
                                         history=history, summary=summary)
    timings["variants"] = round(time.perf_counter() - t0, 2)
    if on_progress:
        on_progress("variants", "done",
                    f"查询变体生成完成 ({timings['variants']:.1f}s)",
                    timings["variants"],
                    {"variants": variants})

    # 阶段 2: 向量检索（并行）
    t0 = time.perf_counter()
    if on_progress:
        on_progress("retrieval", "running",
                    f"正在并行查询向量库 ({len(variants)} 个变体)...")

    with ThreadPoolExecutor(max_workers=len(variants)) as executor:
        futures = {executor.submit(retrieve, q, 5): q for q in variants}
        seen, candidates = set(), []
        for future in as_completed(futures):
            for doc in future.result():
                if doc not in seen:
                    seen.add(doc)
                    candidates.append(doc)

    timings["retrieval"] = round(time.perf_counter() - t0, 2)
    if on_progress:
        on_progress("retrieval", "done",
                    f"向量检索完成 — 获取 {len(candidates)} 个候选片段 ({timings['retrieval']:.1f}s)",
                    timings["retrieval"],
                    {"candidates": len(candidates)})

    # 阶段 3: 重排序
    t0 = time.perf_counter()
    if not candidates:
        final = []
    else:
        if on_progress:
            on_progress("rerank", "running", "正在重排序...")
        final = _rerank(query, candidates, top_n=n_results)
    timings["rerank"] = round(time.perf_counter() - t0, 2)
    if on_progress:
        on_progress("rerank", "done",
                    f"重排序完成 — 保留 {len(final)} 个最相关片段 ({timings['rerank']:.1f}s)",
                    timings["rerank"])

    return {"chunks": final, "timings": timings, "variants": variants}
