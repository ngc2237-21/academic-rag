"""JSON 持久化模块：知识图谱的保存与加载。

每篇论文生成一组 JSON 文件，存放在 graph_data/ 目录下。
"""

from __future__ import annotations

import json, os

import networkx as nx

from graphrag.graph_builder import KnowledgeGraph
from graphrag.entity_extractor import Entity, Relation


def save_graph(kg: KnowledgeGraph, filename: str, store_dir: str = "graph_data") -> str:
    """将知识图谱保存为 JSON 文件。

    生成两个文件：
      {store_dir}/{filename}_graph.json     — NetworkX node-link 图数据
      {store_dir}/{filename}_entities.json  — 实体、关系、社区记录

    Args:
        kg: 已构建的知识图谱
        filename: 基础文件名（如 "ICML-2021-07-01"）
        store_dir: 图数据存储目录

    Returns:
        存储目录路径
    """
    os.makedirs(store_dir, exist_ok=True)

    # 图拓扑结构 → node-link JSON
    graph_data = nx.node_link_data(kg.graph)
    graph_path = os.path.join(store_dir, f"{filename}_graph.json")
    with open(graph_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, ensure_ascii=False, indent=2)

    # 实体 + 关系 + 社区 → 结构化 JSON
    entity_records = [
        {
            "name": e.name,
            "type": e.type,
            "description": e.description,
            "source_ids": e.source_ids,
        }
        for e in kg.entity_index.values()
    ]
    edge_records = [
        {
            "source": u,
            "target": v,
            "relation": d.get("relation", ""),
            "weight": d.get("weight", 1.0),
        }
        for u, v, d in kg.graph.edges(data=True)
    ]
    comm_records = {k: v for k, v in kg.communities.items()}
    comm_labels = {str(k): v for k, v in kg.community_labels.items()}

    records = {
        "entities": entity_records,
        "edges": edge_records,
        "communities": comm_records,
        "community_labels": comm_labels,
    }
    ents_path = os.path.join(store_dir, f"{filename}_entities.json")
    with open(ents_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return store_dir


def load_graph(filename: str, store_dir: str = "graph_data") -> KnowledgeGraph | None:
    """从 JSON 文件加载知识图谱。

    Args:
        filename: 图的基础文件名
        store_dir: 图数据存储目录

    Returns:
        KnowledgeGraph 对象，文件不存在时返回 None
    """
    graph_path = os.path.join(store_dir, f"{filename}_graph.json")
    ents_path = os.path.join(store_dir, f"{filename}_entities.json")

    if not os.path.exists(graph_path) or not os.path.exists(ents_path):
        return None

    with open(graph_path, encoding="utf-8") as f:
        graph_data = json.load(f)
    G = nx.node_link_graph(graph_data)

    with open(ents_path, encoding="utf-8") as f:
        records = json.load(f)

    entity_index: dict[str, Entity] = {}
    for rec in records["entities"]:
        e = Entity(
            name=rec["name"],
            type=rec["type"],
            description=rec["description"],
            source_ids=rec.get("source_ids", []),
        )
        entity_index[e.name] = e

    communities = records.get("communities", {})
    community_labels = {int(k): v for k, v in records.get("community_labels", {}).items()}

    return KnowledgeGraph(
        graph=G,
        entity_index=entity_index,
        communities=communities,
        community_labels=community_labels,
    )


def delete_graph(filename: str, store_dir: str = "graph_data") -> bool:
    """删除图对应的 JSON 文件。"""
    graph_path = os.path.join(store_dir, f"{filename}_graph.json")
    ents_path = os.path.join(store_dir, f"{filename}_entities.json")
    deleted = False
    for p in [graph_path, ents_path]:
        if os.path.exists(p):
            os.remove(p)
            deleted = True
    return deleted


def list_graphs(store_dir: str = "graph_data") -> list[str]:
    """列出所有已保存的图的基础文件名。"""
    if not os.path.exists(store_dir):
        return []
    seen: set[str] = set()
    for f in os.listdir(store_dir):
        if f.endswith("_graph.json"):
            seen.add(f.replace("_graph.json", ""))
    return sorted(seen)
