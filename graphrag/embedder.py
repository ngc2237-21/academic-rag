"""Embedding 模块：FlagEmbedding 本地加载 BGE-M3，无需 ollama 服务。

首次调用延迟加载，GPU 友好，与 reranker 共用 FlagEmbedding 库。
"""

import os
import torch

_embed_model = None

_MODEL_ID = "BAAI/bge-m3"


def _get_model():
    """延迟加载 BGE-M3 模型。优先使用 HuggingFace 缓存，否则自动下载。"""
    global _embed_model
    if _embed_model is None:
        from FlagEmbedding import BGEM3FlagModel
        # 通过 huggingface_hub 自动解析缓存路径，跨平台兼容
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

        _embed_model = BGEM3FlagModel(
            model_path,
            use_fp16=torch.cuda.is_available(),
            devices="cuda" if torch.cuda.is_available() else "cpu",
        )
    return _embed_model


def embed(texts: list[str]) -> list[list[float]]:
    """对文本列表生成稠密向量。

    Args:
        texts: 待编码的文本列表

    Returns:
        向量列表，每个向量为 float 列表
    """
    if not texts:
        return []
    model = _get_model()
    output = model.encode(
        texts,
        batch_size=12,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    return output["dense_vecs"].tolist()
