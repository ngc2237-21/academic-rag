"""LLM 实体与关系提取模块。

将分块后的文本批量发送给 LLM，提取结构化的学术实体和关系，
输出 Entity 和 Relation 对象供知识图谱构建使用。
"""

from __future__ import annotations

import json, re, os, sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from section_splitter import Chunk


# ── 数据模型 ──────────────────────────────────────────────────────

@dataclass
class Entity:
    """学术论文中的实体"""
    name: str           # 实体名称，如 "RANDOMMULTIGREEDY"
    type: str           # 实体类型：METHOD | DATASET | METRIC | MODEL | TASK 等
    description: str    # 一句话描述
    source_ids: list[str] = field(default_factory=list)  # 实体出现所在的 chunk 章节标题


@dataclass
class Relation:
    """实体之间的关系"""
    source: str         # 源实体名称
    target: str         # 目标实体名称
    relation: str       # 关系类型：outperforms | uses | based_on | extends 等
    description: str    # 一句话解释关系原因
    source_ids: list[str] = field(default_factory=list)


# ── 学术论文实体与关系类型 ──────────────────────────────────────

ENTITY_TYPES = [
    "METHOD", "DATASET", "METRIC", "MODEL", "TASK",
    "CONSTRAINT", "THEOREM", "ALGORITHM", "FRAMEWORK",
]

RELATION_TYPES = [
    "outperforms", "uses", "based_on", "extends",
    "evaluated_on", "achieves", "constrains", "generalizes",
    "cites", "applied_to", "compared_with",
]

# ── 提取 Prompt ──────────────────────────────────────────────────

_EXTRACTION_PROMPT = (
    "从以下学术论文片段中提取实体和关系。"
    "只输出合法的 JSON 对象，包含 'entities' 和 'relations' 两个数组。\n\n"
    "实体类型：" + ", ".join(ENTITY_TYPES) + "\n"
    "关系类型：" + ", ".join(RELATION_TYPES) + "\n\n"
    "格式：\n"
    '{{"entities": [{{"name": "...", "type": "...", "description": "..."}}],\n'
    ' "relations": [{{"source": "entityA", "target": "entityB", '
    '"relation": "outperforms", "description": "..."}}]}}\n\n'
    "规则：\n"
    "- 只提取有实质意义的实体（算法、数据集、定理等），跳过'本文''该工作'等泛称\n"
    "- 实体描述必须包含论文上下文：说明该实体解决什么问题、属于哪篇论文\n"
    "- 关系描述必须解释为什么该关系成立\n"
    "- 同一算法在不同 chunk 中使用相同的名称\n"
    "{paper_context}\n"
    "片段：\n{text}"
)


def extract_entities(
    chunks: list[Chunk],
    llm_client,
    model: str,
    *,
    batch_size: int = 6,
    paper_title: str = "",
) -> tuple[list[Entity], list[Relation]]:
    """从 chunks 中批量调用 LLM 提取实体和关系。

    Args:
        chunks: 分块后的 Chunk 对象列表
        llm_client: OpenAI 兼容的客户端
        model: LLM 模型名称
        batch_size: 每次 LLM 调用发送的 chunk 数量（推荐 5-8）
        paper_title: 论文标题，用于实体描述中的上下文区分

    Returns:
        (实体列表, 关系列表)，实体已按名称去重
    """
    if not chunks:
        return [], []

    paper_context = (
        f"论文：\"{paper_title}\"。"
        "所有实体描述应包含该论文上下文，"
        "使实体能与其他论文中的同名实体区分。"
    ) if paper_title else ""

    all_entities: list[Entity] = []
    all_relations: list[Relation] = []

    # 按 batch 分批调用 LLM
    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start:batch_start + batch_size]
        batch_text = "\n\n---\n\n".join(
            f"[{c.section_title}]\n{c.text}" for c in batch
        )
        prompt = _EXTRACTION_PROMPT.format(
            paper_context=paper_context,
            text=batch_text,
        )

        try:
            resp = llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
            )
            content = resp.choices[0].message.content.strip()
            # 清洗可能包裹的 markdown 代码围栏
            content = re.sub(r"```(?:json)?\s*", "", content)
            content = re.sub(r"```\s*$", "", content)
            data = json.loads(content)
        except Exception:
            continue

        # 收集实体
        source_paths = [c.section_title for c in batch]
        for e in data.get("entities", []):
            all_entities.append(Entity(
                name=e.get("name", "").strip(),
                type=e.get("type", "METHOD"),
                description=e.get("description", "").strip(),
                source_ids=source_paths,
            ))

        # 收集关系
        for r in data.get("relations", []):
            all_relations.append(Relation(
                source=r.get("source", "").strip(),
                target=r.get("target", "").strip(),
                relation=r.get("relation", "uses"),
                description=r.get("description", "").strip(),
                source_ids=source_paths,
            ))

    # 按名称去重（不区分大小写），合并描述和来源
    return _deduplicate_entities(all_entities), all_relations


def _deduplicate_entities(entities: list[Entity]) -> list[Entity]:
    """合并同名的实体（不区分大小写）。"""
    seen: dict[str, Entity] = {}
    for e in entities:
        key = e.name.lower().strip()
        if key in seen:
            existing = seen[key]
            # 保留更长的描述
            if len(e.description) > len(existing.description):
                existing.description = e.description
            # 合并 source_ids
            existing.source_ids = list(set(existing.source_ids + e.source_ids))
            # 保留更具体的类型
            if e.type != existing.type and e.type != "METHOD":
                existing.type = e.type
        else:
            seen[key] = Entity(
                name=e.name.strip(),
                type=e.type,
                description=e.description,
                source_ids=e.source_ids,
            )
    return sorted(seen.values(), key=lambda e: e.name.lower())
