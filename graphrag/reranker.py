"""重排序模块：FlagEmbedding 本地加载 BGE-Reranker-v2-m3。

首次调用延迟加载，避免导入时占用 GPU 显存。
"""

import os
import torch

_reranker = None

_MODEL_ID = "BAAI/bge-reranker-v2-m3"


def _get_reranker():
    """延迟加载重排序模型。优先使用 HuggingFace 缓存。"""
    global _reranker
    if _reranker is None:
        from FlagEmbedding import FlagReranker
        use_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0

        # 自动解析 HuggingFace 缓存路径
        try:
            from huggingface_hub import try_to_load_from_cache
            resolved = try_to_load_from_cache(_MODEL_ID, "config.json")
            if resolved:
                import pathlib
                model_path = str(pathlib.Path(resolved).parent)
            else:
                model_path = _MODEL_ID
        except ImportError:
            model_path = _MODEL_ID

        _reranker = FlagReranker(model_path, use_fp16=use_cuda)
        if use_cuda:
            _reranker.model = _reranker.model.cuda().half()
    return _reranker


def rerank(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """交叉编码器重排序：计算 query 与每个文档的相关性分数并降序排列。

    Args:
        query: 用户查询字符串
        documents: 候选文档文本列表
        top_n: 返回的最大结果数

    Returns:
        按相关性分数降序排列的 top-n 文档列表
    """
    if not documents:
        return []
    pairs = [[query, doc] for doc in documents]
    scores = _get_reranker().compute_score(pairs, normalize=True)
    scored = [(float(s), d) for s, d in zip(scores, documents) if float(s) >= 0.1]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:top_n]]
