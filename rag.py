import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# FlagEmbedding 必须在其他可能初始化 CUDA 的库之前导入
from FlagEmbedding import FlagReranker

import fitz  # PyMuPDF
import chromadb
import ollama
#from sentence_transformers import CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
PAPERS_PATH = os.path.join(BASE_DIR, "papers")
EMBED_MODEL = "bge-m3"
COLLECTION_NAME = "academic_papers"
ABSTRACT_COLLECTION_NAME = "paper_abstracts"

# ── Section detection patterns ──────────────────────────────────────
_ABS_PATTERNS = [
    re.compile(r'^摘要\s*$'),
    re.compile(r'^Abstract\s*$'),
]
_TOC_PATTERNS = [
    re.compile(r'^目录\s*$'),
    re.compile(r'^Contents\s*$', re.IGNORECASE),
    re.compile(r'^Table\s+of\s+Contents\s*$', re.IGNORECASE),
]
_ACK_PATTERNS = [
    re.compile(r'^致谢\s*$'),
    re.compile(r'^Acknowledgments?\s*$'),
    re.compile(r'^ACKNOWLEDGMENTS?\s*$'),
    re.compile(r'^Acknowledgements?\s*$'),
]
_REF_PATTERNS = [
    re.compile(r'^参考文献\s*$'),
    re.compile(r'^References\s*$'),
    re.compile(r'^REFERENCES\s*$'),
    re.compile(r'^Bibliography\s*$', re.IGNORECASE),
]
_APP_PATTERNS = [
    re.compile(r'^附录\s*$'),
    re.compile(r'^Appendix(?:\s+[A-Z])?\s*$', re.IGNORECASE),
    re.compile(r'^APPENDIX(?:\s+[A-Z])?\s*$'),
    re.compile(r'^Appendices\s*$', re.IGNORECASE),
    re.compile(r'^Supplementary\s+Material', re.IGNORECASE),
]
# Dotted TOC leaders: "....." or "。。。。。。"
_TOC_DOTS = re.compile(r'[.。·]{3,}')
# Page number artifacts: "- I -", "- 1 -"
_PAGE_NUM = re.compile(r'^[-]+\s*(?:\d+|I{1,3}|[IVX]+|[A-Z])\s*[-]+\s*$')
# Section header-like lines for TOC end detection and abstract termination
_CONTENT_HEADER = re.compile(
    r'^(?:'
    r'第[一二三四五六七八九十百千]+章'
    r'|前言|绪论|引言'
    r'|[1-9]\d*[\.\s\)]\s*\S'
    r'|Introduction\b'
    r'|Related\s+Work\b'
    r'|Background\b'
    r'|Method\b'
    r'|Approach\b'
    r'|Algorithm\b'
    r'|Experiment\b'
    r'|Conclusion\b'
    r'|Discussion\b'
    r')',
    re.IGNORECASE,
)
_ABS_TERMINAL = re.compile(
    r'^(?:Keywords?\s*:?|关键词|CCS\s+Concepts|AMS\s+Subject|索引|ACM\s+Reference)',
    re.IGNORECASE,
)
_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        import torch
        use_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
        _reranker = FlagReranker(
            'C:/Users/NGC2237/.cache/modelscope/hub/models/BAAI/bge-reranker-v2-m3',
            use_fp16=use_cuda,
        )
        if use_cuda:
            _reranker.model = _reranker.model.cuda().half()
    return _reranker

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(COLLECTION_NAME)
abstract_collection = client.get_or_create_collection(ABSTRACT_COLLECTION_NAME)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", "。", ".", " "],
)


# ── Section extraction & cleaning ───────────────────────────────────
def _any_match(s: str, patterns: list[re.Pattern]) -> bool:
    return any(p.match(s) for p in patterns)


def extract_abstract(text: str) -> str | None:
    """Extract the abstract from paper text. Returns None if not found."""
    lines = text.split('\n')
    n = len(lines)
    search_end = max(int(n * 0.3) + 50, min(100, n))

    # Find abstract heading
    abs_start = None
    for i in range(search_end):
        if _any_match(lines[i].strip(), _ABS_PATTERNS):
            abs_start = i + 1
            break

    if abs_start is None:
        # Fallback: first ~1500 chars of meaningful text (skip title-page artifacts)
        parts = []
        chars = 0
        for line in lines:
            s = line.strip()
            if not s or len(s) < 2:
                continue
            if _PAGE_NUM.match(s):
                continue
            parts.append(s)
            chars += len(s)
            if chars >= 1500:
                break
        result = '\n'.join(parts).strip()
        return result if len(result) > 50 else None

    # Extract until terminal condition
    abstract_lines = []
    for i in range(abs_start, n):
        s = lines[i].strip()
        if not s:
            continue
        if _ABS_TERMINAL.match(s):
            break
        if _CONTENT_HEADER.match(s):
            break
        if _PAGE_NUM.match(s):
            break
        abstract_lines.append(s)

    result = '\n'.join(abstract_lines).strip()
    return result if len(result) > 50 else None


def clean_paper_text(text: str) -> str:
    """Remove TOC, acknowledgments, appendix, and references from paper text."""
    lines = text.split('\n')
    n = len(lines)

    # Phase 1: Remove TOC (near the beginning)
    toc_start = None
    for i in range(min(int(n * 0.3), 200)):
        if _any_match(lines[i].strip(), _TOC_PATTERNS):
            toc_start = i
            break

    if toc_start is not None:
        for i in range(toc_start + 1, min(toc_start + 200, n)):
            s = lines[i].strip()
            if not s:
                continue
            if _TOC_DOTS.search(s):
                continue  # TOC entry with dotted leader
            if re.match(r'^[-]?\s*\d+\s*[-]?$', s):
                continue  # Page number
            if _CONTENT_HEADER.match(s):
                lines = lines[:toc_start] + lines[i:]
                n = len(lines)
                break

    # Phase 2: Truncate at first back-matter section in latter half
    half = n // 2
    cut_at = None

    for i in range(half, n):
        s = lines[i].strip()
        if len(s) > 60:
            continue  # Length gate: section headers are short

        # Handle split "致" / "谢" across consecutive lines
        if s == '致' and i + 1 < n and lines[i + 1].strip() == '谢':
            if not _TOC_DOTS.search(lines[i + 1]):
                cut_at = i
                break

        if _any_match(s, _ACK_PATTERNS):
            cut_at = i
            break
        if _any_match(s, _APP_PATTERNS):
            cut_at = i
            break
        if _any_match(s, _REF_PATTERNS):
            cut_at = i
            break

    if cut_at is not None:
        lines = lines[:cut_at]

    return '\n'.join(lines).strip()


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

    # Extract and store abstract
    abstract = extract_abstract(text)
    if abstract:
        existing = abstract_collection.get(where={"source": filename})
        if existing["ids"]:
            abstract_collection.delete(ids=existing["ids"])
        abstract_collection.add(
            ids=[f"{filename}_abstract"],
            embeddings=embed([abstract]),
            documents=[abstract],
            metadatas=[{"source": filename}],
        )

    # Clean unwanted sections, then chunk body text
    cleaned = clean_paper_text(text)
    chunks = splitter.split_text(cleaned)
    if not chunks:
        return 0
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


def _route_by_abstracts(query: str, top_k: int = 3) -> list[str]:
    """(保留兼容) 硬过滤路由。新代码应使用 _score_by_abstracts + 软加权。"""
    if abstract_collection.count() == 0:
        return []
    q_embed = embed([query])[0]
    results = abstract_collection.query(
        query_embeddings=[q_embed],
        n_results=min(top_k, abstract_collection.count()),
    )
    if not results["metadatas"] or not results["metadatas"][0]:
        return []
    return [m["source"] for m in results["metadatas"][0]]


def _compute_dynamic_topk() -> int:
    """动态计算摘要路由的 top_k：规模越大覆盖面越广，但有上下界。

    公式: max(3, min(ceil(n * 0.4), 12))
    5 篇→3, 18 篇→7, 50 篇→12, 100+ 篇→12
    """
    n = abstract_collection.count()
    if n == 0:
        return 0
    import math
    return max(3, min(math.ceil(n * 0.4), 12))


def rename_document(old_name: str, new_name: str) -> bool:
    """Rename a document's file and update all metadata. Returns True on success."""
    if not new_name.endswith(".pdf"):
        new_name += ".pdf"
    if old_name == new_name:
        return False

    old_path = os.path.join(PAPERS_PATH, old_name)
    new_path = os.path.join(PAPERS_PATH, new_name)
    if not os.path.exists(old_path):
        return False
    if os.path.exists(new_path):
        return False

    os.rename(old_path, new_path)

    # Update chunk metadatas
    existing = collection.get(where={"source": old_name})
    if existing["ids"]:
        collection.update(
            ids=existing["ids"],
            metadatas=[{"source": new_name}] * len(existing["ids"]),
        )

    # Update abstract metadatas
    abs_existing = abstract_collection.get(where={"source": old_name})
    if abs_existing["ids"]:
        abstract_collection.update(
            ids=abs_existing["ids"],
            metadatas=[{"source": new_name}] * len(abs_existing["ids"]),
        )

    return True


def list_documents() -> list[dict]:
    results = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for m in (results["metadatas"] or []):
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return [{"文件名": k, "段落数": v} for k, v in sorted(counts.items())]


def get_document_chunks(filename: str) -> dict:
    """返回指定文档的摘要和正文切片列表。"""
    abs_result = abstract_collection.get(
        where={"source": filename},
        include=["documents"],
    )
    abstract = None
    if abs_result["documents"]:
        abstract = abs_result["documents"][0]

    chunks_result = collection.get(
        where={"source": filename},
        include=["documents"],
    )
    chunks = chunks_result["documents"] or []

    return {"abstract": abstract, "chunks": chunks}


def delete_document(filename: str) -> int:
    existing = collection.get(where={"source": filename})
    if not existing["ids"]:
        return 0
    count = len(existing["ids"])
    collection.delete(ids=existing["ids"])
    # Also delete abstract entry
    abs_existing = abstract_collection.get(where={"source": filename})
    if abs_existing["ids"]:
        abstract_collection.delete(ids=abs_existing["ids"])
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

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
            )
            lines = [l.strip() for l in resp.choices[0].message.content.strip().splitlines() if l.strip()]
            return list(dict.fromkeys([query] + lines[:3]))
        except Exception as e:
            if attempt < max_retries - 1:
                import time
                time.sleep(1.0 * (attempt + 1))
                continue
            # 最后一次失败，返回原始查询作为降级方案
            print(f"\n  [warn] 变体生成失败(已重试{max_retries}次): {e}")
            return [query]


def _rerank(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    pairs = [[query, doc] for doc in documents]
    scores = _get_reranker().compute_score(pairs, normalize=True)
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

    # 阶段 2: 摘要评分 + 动态 top_k — 软加权（不硬过滤）
    t0 = time.perf_counter()
    if on_progress:
        on_progress("abstract_routing", "running", "正在通过摘要评估论文相关性...")
    boost_papers = _route_by_abstracts(query, top_k=_compute_dynamic_topk())
    timings["abstract_routing"] = round(time.perf_counter() - t0, 2)
    if on_progress:
        on_progress("abstract_routing", "done",
                    f"摘要评分完成 — {abstract_collection.count()} 篇论文中加权 {len(boost_papers)} 篇",
                    timings["abstract_routing"])

    # 阶段 3: 向量检索 — 全库检索 + 加权论文额外检索，合并去重
    t0 = time.perf_counter()
    if on_progress:
        on_progress("retrieval", "running",
                    f"正在并行查询向量库 ({len(variants)} 个变体)...")

    def _retrieve_one(q: str):
        q_embed = embed([q])[0]
        # 全库检索（保证召回）
        r_all = collection.query(query_embeddings=[q_embed], n_results=5)
        docs = list(r_all["documents"][0])
        srcs = [m["source"] for m in r_all.get("metadatas", [[]])[0]]
        # 加权论文额外检索（保证高相关论文不被淹没）
        if boost_papers:
            r_boost = collection.query(
                query_embeddings=[q_embed], n_results=3,
                where={"source": {"$in": boost_papers}},
            )
            docs_extra = list(r_boost["documents"][0])
            srcs_extra = [m["source"] for m in r_boost.get("metadatas", [[]])[0]]
        else:
            docs_extra, srcs_extra = [], []
        return docs, srcs, docs_extra, srcs_extra

    with ThreadPoolExecutor(max_workers=len(variants)) as executor:
        futures = {executor.submit(_retrieve_one, q): q for q in variants}
        seen = set()
        boosted_candidates, other_candidates = [], []
        for future in as_completed(futures):
            docs, srcs, docs_extra, srcs_extra = future.result()
            # 加权论文的额外结果优先插入
            for doc, src in zip(docs_extra, srcs_extra):
                if doc not in seen:
                    seen.add(doc)
                    boosted_candidates.append(doc)
            for doc, src in zip(docs, srcs):
                if doc not in seen:
                    seen.add(doc)
                    if src in boost_papers:
                        boosted_candidates.append(doc)
                    else:
                        other_candidates.append(doc)
    # 加权论文候选排前，确保不被截断
    candidates = boosted_candidates + other_candidates

    timings["retrieval"] = round(time.perf_counter() - t0, 2)
    if on_progress:
        on_progress("retrieval", "done",
                    f"向量检索完成 — 获取 {len(candidates)} 个候选 (加权 {len(boosted_candidates)} 个, 其他 {len(other_candidates)} 个, {timings['retrieval']:.1f}s)",
                    timings["retrieval"],
                    {"candidates": len(candidates), "boosted": len(boosted_candidates)})

    # 阶段 4: 重排序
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
