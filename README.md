# Academic GraphRAG

学术论文知识图谱增强检索系统。PDF 一键入库 → LLM 实体提取 → NetworkX 知识图谱构建 → 四阶段混合检索 → 智能问答。

## 架构

```
                     ┌─────────── 离线入库 ───────────┐
PDF → Marker OCR → 结构化分块 → LLM实体提取 → 知识图谱 → 双路存储
                                                        ├─ JSON (图结构)
                                                        └─ ChromaDB (向量)

                     ┌─────────── 在线检索 ───────────┐
Query → 查询变体 → 实体检索 → 图遍历 → 密集检索 → 重排序 → LLM生成
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API

```bash
cp .env.example .env
```

编辑 `.env`，填入 LLM API 配置：

```env
CHAT_API_KEY=your-api-key
CHAT_BASE_URL=https://api.openai.com/v1
CHAT_MODEL=gpt-4o
```

支持任何 OpenAI 兼容 API（DeepSeek、OpenAI、Claude via 代理等）。

### 3. 启动

```bash
streamlit run app.py
```

浏览器打开 `http://localhost:8501`。

### 4. 上传论文

- 侧边栏上传 PDF → 自动 Marker OCR → 分块 → 实体提取 → 图谱构建
- 等待入库完成，即可提问

## 项目结构

```
graphrag/
  embedder.py           # BGE-M3 本地 embedding
  query_utils.py        # 查询变体 / 论文路由 / 动态 top-k
  reranker.py           # BGE-Reranker 重排序
  entity_extractor.py   # LLM 实体提取 (9 类学术实体)
  graph_builder.py      # NetworkX 建图 + Louvain 社区检测
  graph_store.py        # JSON 持久化
  chunker.py            # 分块包装
  retriever.py          # 四阶段混合检索
  ingest.py             # 入库流水线
  document_manager.py   # 文档 CRUD

section_splitter.py     # 自研分块引擎 (独立模块)
app.py                  # Streamlit Web UI
```

## 核心特性

### 自研 Section-Aware 分块器

对数学公式、表格、伪代码做保护性切割，公式与上下文自动合并，表格独立成块时携带引语前缀。兼容 OCR 输出的 `**粗体**` 隐式标题和 `<sup>` 元数据误检测。

### 四阶段混合检索

```
Phase 1: LLM 查询变体生成 → 3 个学术表达变体
Phase 2: 实体向量检索 + 1-hop 图遍历 → 从知识图谱找关联段落
Phase 3: 多路密集块检索 (并行 + 论文增强)
Phase 4: BGE-Reranker 交叉编码器精排 → LLM 生成答案
```

### LLM 驱动的知识图谱

9 类学术实体提取 (METHOD / DATASET / METRIC / MODEL / TASK / CONSTRAINT / THEOREM / ALGORITHM / FRAMEWORK) + 11 种关系类型 + Louvain 社区检测自动发现知识簇。

### 本地模型推理

Embedding (BGE-M3) 和 Reranker (BGE-Reranker-v2-m3) 本地 GPU 加载，零外部服务依赖。自动解析 HuggingFace 缓存路径，跨平台兼容。

## 技术栈

| 组件 | 工具 |
|---|---|
| PDF 解析 | Marker (surya 模型族) |
| 分块 | langchain-text-splitters + tiktoken |
| Embedding | FlagEmbedding BGE-M3 |
| 重排序 | FlagEmbedding BGE-Reranker-v2-m3 |
| 向量库 | ChromaDB |
| 图引擎 | NetworkX + Louvain |
| LLM | OpenAI 兼容 API |
| UI | Streamlit |

## License

MIT
