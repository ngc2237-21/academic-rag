"""知识图谱构建 + 社区检测。

将提取的实体和关系构建为 NetworkX 图，运行 Louvain 算法
自动发现实体之间的知识簇。
"""

from __future__ import annotations

import os, sys
from dataclasses import dataclass

import networkx as nx
from networkx.algorithms.community import louvain_communities

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphrag.entity_extractor import Entity, Relation


@dataclass
class KnowledgeGraph:
    """构建完成的知识图谱，包含社区分组信息"""

    graph: nx.Graph                          # 实体 = 节点，关系 = 加权边
    entity_index: dict[str, Entity]          # name → Entity 查找表
    communities: dict[str, int]              # entity_name → community_id
    community_labels: dict[int, str]         # community_id → 可读标签


def build_graph(
    entities: list[Entity],
    relations: list[Relation],
    *,
    community_seed: int = 42,
) -> KnowledgeGraph:
    """从提取的实体和关系构建知识图谱。

    Args:
        entities: 提取的实体列表（已去重）
        relations: 提取的关系列表
        community_seed: Louvain 算法的随机种子

    Returns:
        KnowledgeGraph，包含图结构、实体索引和社区分配
    """
    G = nx.Graph()

    # ── 添加节点 ──
    entity_index: dict[str, Entity] = {}
    for e in entities:
        if not e.name:
            continue
        entity_index[e.name] = e
        G.add_node(
            e.name,
            type=e.type,
            description=e.description,
            source_ids=e.source_ids,
        )

    # ── 添加边（重复关系累加权重）──
    edge_weights: dict[tuple[str, str], float] = {}
    edge_labels: dict[tuple[str, str], str] = {}
    for r in relations:
        if not r.source or not r.target:
            continue
        if r.source not in entity_index or r.target not in entity_index:
            continue
        key = (r.source, r.target)
        edge_weights[key] = edge_weights.get(key, 0.0) + 1.0
        edge_labels[key] = r.relation  # 最后一次出现的关系类型生效

    for (src, tgt), weight in edge_weights.items():
        G.add_edge(src, tgt, weight=weight, relation=edge_labels.get((src, tgt), ""))

    # ── Louvain 社区检测 ──
    communities: dict[str, int] = {}
    community_labels: dict[int, str] = {}

    if G.number_of_edges() > 0:
        raw_communities = louvain_communities(G, seed=community_seed)
        for comm_id, node_set in enumerate(raw_communities):
            # 用社区内度数最高的实体作为标签
            top_entity = _top_entity_in_community(G, node_set)
            community_labels[comm_id] = top_entity
            for node in node_set:
                communities[node] = comm_id
    else:
        # 无边时所有节点归入同一社区
        for node in G.nodes():
            communities[node] = 0
        community_labels[0] = "all"

    return KnowledgeGraph(
        graph=G,
        entity_index=entity_index,
        communities=communities,
        community_labels=community_labels,
    )


def _top_entity_in_community(G: nx.Graph, nodes: set[str]) -> str:
    """返回社区内度数最高的节点名称。"""
    sub = G.subgraph(nodes)
    degrees = dict(sub.degree())
    if not degrees:
        return "unknown"
    return max(degrees, key=lambda k: degrees[k])


def get_community_members(
    kg: KnowledgeGraph, community_id: int,
) -> list[Entity]:
    """获取指定社区的所有实体成员。"""
    members = [name for name, cid in kg.communities.items() if cid == community_id]
    return [kg.entity_index[name] for name in members if name in kg.entity_index]


def get_neighbor_entities(
    kg: KnowledgeGraph, entity_name: str, hops: int = 1,
) -> list[tuple[Entity, int]]:
    """获取 k 跳以内的相邻实体，按距离排序。

    Args:
        kg: 知识图谱
        entity_name: 起始实体名称
        hops: 最大跳数

    Returns:
        (Entity, 距离) 的列表，按距离升序
    """
    if entity_name not in kg.graph:
        return []
    paths = nx.single_source_shortest_path_length(
        kg.graph, entity_name, cutoff=hops,
    )
    result: list[tuple[Entity, int]] = []
    for name, dist in paths.items():
        if name == entity_name:
            continue
        if name in kg.entity_index:
            result.append((kg.entity_index[name], dist))
    result.sort(key=lambda x: x[1])
    return result
