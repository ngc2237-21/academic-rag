import os
import re
import shutil
import subprocess
import platform
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from graphrag.ingest import ingest_pdf
from graphrag.retriever import retrieve, retrieve_and_rerank
from graphrag.document_manager import list_documents, delete_document, rename_document, get_document_chunks

load_dotenv()

import chromadb
_collection = chromadb.PersistentClient(
    path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
).get_or_create_collection("academic_papers")

# ── LaTeX 数学公式渲染处理 ────────────────────────────────────────
# 匹配 LaTeX 数学命令: \命令名 + 可选的大括号参数 + 可选的下标/上标
_LATEX_CMD = (
    r'\\(?:'
    # 希腊字母
    r'alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|'
    r'pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|'
    r'Alpha|Beta|Gamma|Delta|Epsilon|Zeta|Eta|Theta|Iota|Kappa|Lambda|Mu|'
    r'Nu|Xi|Pi|Rho|Sigma|Tau|Upsilon|Phi|Chi|Psi|Omega|'
    r'varepsilon|vartheta|varpi|varrho|varsigma|varphi|'
    # 数学符号
    r'forall|exists|nexists|in|notin|ni|subset|subseteq|supset|supseteq|'
    r'cap|cup|emptyset|varnothing|infty|partial|nabla|'
    r'approx|sim|simeq|equiv|propto|neq|leq|geq|ll|gg|'
    r'cdot|times|div|pm|mp|oplus|ominus|otimes|oslash|odot|'
    r'to|rightarrow|leftarrow|Rightarrow|Leftarrow|Leftrightarrow|leftrightarrow|'
    r'mapsto|longrightarrow|Longrightarrow|longmapsto|hookrightarrow|'
    r'uparrow|downarrow|updownarrow|Uparrow|Downarrow|Updownarrow|'
    r'langle|rangle|lceil|rceil|lfloor|rfloor|llbracket|rrbracket|'
    r'mid|nmid|parallel|nparallel|perp|'
    r'cong|asymp|doteq|bowtie|propto|'
    r'prec|succ|preceq|succeq|precneq|succneq|'
    r'setminus|smallsetminus|'
    r'wedge|vee|neg|lnot|land|lor|'
    r'implies|iff|'
    r'aleph|hbar|imath|jmath|ell|wp|Re|Im|mho|'
    r'smile|frown|vdash|dashv|models|'
    r'star|ast|circ|bullet|diamond|triangle|angle|measuredangle|'
    r'sphericalangle|backslash|square|checkmark|maltese|diagup|diagdown|'
    # 数学函数
    r'sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|'
    r'sinh|cosh|tanh|coth|'
    r'log|ln|lg|exp|lim|max|min|sup|inf|det|dim|gcd|hom|ker|Pr|arg|deg|'
    r'mod|bmod|pmod|'
    # 装饰
    r'hat|tilde|bar|vec|dot|ddot|breve|check|acute|grave|'
    r'widehat|widetilde|overline|underline|overrightarrow|overleftarrow|'
    # 大型运算符
    r'sum|prod|int|oint|iint|iiint|iiiint|bigcup|bigcap|bigvee|bigwedge|'
    r'bigoplus|bigotimes|bigodot|bigsqcup|coprod|oint|idotsint|'
    # 其他常用
    r'frac|sqrt|binom|tbinom|dbinom|'
    r'mathbb|mathcal|mathbf|mathit|mathrm|mathsf|mathtt|mathfrak|mathscr|'
    r'left|right|middle|big|Big|bigg|Bigg|'
    r'begin|end|'
    r'ldots|cdots|vdots|ddots|hdots|dots|'
    r'text|textbf|textit|textsf|texttt|textrm|textnormal|textup|textit|'
    r'operatorname|DeclareMathOperator|'
    r'|'
    r')'
    r'(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})*'  # 可选的大括号参数
    r'(?:[ ]*(?:_\{(?:[^{}]|\{[^{}]*\})*\}|\^\{[^{}]*\}))*'  # 可选下标/上标
)

_LATEX_RE = re.compile(_LATEX_CMD)


def _wrap_latex_math(text: str) -> str:
    """将文本中的 LaTeX 数学命令用 $...$ 包裹，使 Streamlit 能正确渲染。"""
    # 按已存在的数学环境和代码块分割，避免重复包裹
    parts = re.split(
        r'(\$\$[\s\S]*?\$\$|\$[^$\n]{1,400}?\$|```[\s\S]*?```)',
        text,
    )

    result = []
    for part in parts:
        if part.startswith("$") or part.startswith("```"):
            result.append(part)
        else:
            # 将找到的 LaTeX 数学表达式逐个包裹在 $...$ 中
            result.append(_LATEX_RE.sub(r"$\g<0>$", part))

    return "".join(result)


def _open_file(path: str) -> None:
    """Open a file with the system default application."""
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(path)
        elif system == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:
        st.error(f"无法打开文件: {e}")


@st.dialog("论文切片详情")
def show_chunks_dialog(filename: str):
    """弹窗查看论文的正文切片。"""
    chunks_data = get_document_chunks(filename)
    chunks = chunks_data.get("chunks", [])
    if chunks:
        for i, chunk in enumerate(chunks):
            if isinstance(chunk, dict):
                meta = chunk.get("section", "")
                text = chunk.get("text", "")
            else:
                meta, text = "", chunk
            with st.container(border=True):
                st.caption(f"[{i}] {meta}" if meta else f"[{i}]")
                st.write(text)
    else:
        st.caption("无切片数据")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(BASE_DIR, "papers")
os.makedirs(PAPERS_DIR, exist_ok=True)

# ── LLM 配置（通过 .env 覆盖）──────────────────────────────
# 对话 LLM（用于问答生成）
CHAT_API_KEY = os.getenv("CHAT_API_KEY", "")
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "")

# 实体提取 LLM（用于入库时的实体/关系抽取）
EXTRACT_API_KEY = os.getenv("EXTRACT_API_KEY", os.getenv("CHAT_API_KEY", ""))
EXTRACT_BASE_URL = os.getenv("EXTRACT_BASE_URL", CHAT_BASE_URL)
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", CHAT_MODEL)

_llm = None
_llm_extract = None


def _get_chat_llm():
    """延迟初始化对话 LLM 客户端。"""
    global _llm
    if _llm is None:
        if not CHAT_API_KEY or not CHAT_BASE_URL:
            raise RuntimeError(
                "未配置对话 LLM。请在 .env 中设置 CHAT_API_KEY、CHAT_BASE_URL、CHAT_MODEL"
            )
        _llm = OpenAI(api_key=CHAT_API_KEY, base_url=CHAT_BASE_URL)
    return _llm


def _get_extract_llm():
    """延迟初始化实体提取 LLM 客户端。"""
    global _llm_extract
    if _llm_extract is None:
        key = EXTRACT_API_KEY
        url = EXTRACT_BASE_URL
        if not key or not url:
            raise RuntimeError(
                "未配置实体提取 LLM。请在 .env 中设置 EXTRACT_API_KEY、EXTRACT_BASE_URL、EXTRACT_MODEL"
            )
        _llm_extract = OpenAI(api_key=key, base_url=url)
    return _llm_extract

BASE_SYSTEM_PROMPT = (
    "你是一个学术助手，只根据提供的论文片段回答问题。"
    "如果片段中没有相关信息，请明确说明无法从已有论文中找到答案，不要编造内容。"
    "重要格式要求：回答中出现的所有数学符号和公式必须用 $...$（行内公式）或 $$...$$（独立公式）包裹，"
    "例如 $\\forall z \\in [d]$、$\\mathcal{O}(n^2)$、$\\frac{1}{2}$。"
    "不要输出未经 $ 包裹的 LaTeX 命令。"
)


def _build_system_prompt() -> str:
    """构建完整的 system prompt，包含对话摘要（如有）"""
    summary = st.session_state.conversation_summary
    if summary:
        return BASE_SYSTEM_PROMPT + (
            f"\n\n【前序对话摘要】\n{summary}\n"
            f"以上是之前对话的摘要，你可以参考其中的上下文来理解用户的追问。"
        )
    return BASE_SYSTEM_PROMPT

st.set_page_config(page_title="学术 RAG", layout="wide")
st.title("学术论文问答系统")

MAX_RECENT_TURNS = 3

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_summary" not in st.session_state:
    st.session_state.conversation_summary = ""
if "summarized_idx" not in st.session_state:
    st.session_state.summarized_idx = 0
if "view_target" not in st.session_state:
    st.session_state.view_target = None

# ── 侧边栏：论文管理 ──────────────────────────────────────────
with st.sidebar:
    st.header("论文管理")

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded_files = st.file_uploader(
        "上传 PDF", type="pdf", accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )
    if st.button("导入知识库", use_container_width=True):
        if not uploaded_files:
            st.warning("未选择文件。")
        else:
            msgs = []
            for f in uploaded_files:
                dest = os.path.join(PAPERS_DIR, f.name)
                with open(dest, "wb") as out:
                    out.write(f.read())
                count = ingest_pdf(dest, _get_extract_llm(), EXTRACT_MODEL)
                msgs.append(f"{f.name}: {'已存在，跳过' if count == 0 else f'导入 {count} 个片段'}")
            st.success("\n".join(msgs))
            st.session_state.uploader_key += 1
            st.rerun()

    docs = list_documents()
    if not docs:
        st.info("知识库为空，请先上传论文。")
    else:
        st.divider()
        st.subheader("已导入文档")
        search_term = st.text_input("搜索论文", placeholder="输入文件名关键词过滤...", key="search_papers", label_visibility="collapsed")

        if "rename_target" not in st.session_state:
            st.session_state.rename_target = None
        if "menu_target" not in st.session_state:
            st.session_state.menu_target = None

        filtered_docs = [d for d in docs if search_term.lower() in d["文件名"].lower()] if search_term else docs

        if search_term and not filtered_docs:
            st.caption("无匹配结果")
        else:
            for doc in filtered_docs:
                c1, c2, c3 = st.columns([4, 0.8, 0.5])
                with c1:
                    st.write(doc["文件名"])
                with c2:
                    st.caption(f"{doc['段落数']} 段")
                with c3:
                    if st.button("⋮", key=f"menu_{doc['文件名']}", help="操作"):
                        st.session_state.menu_target = doc["文件名"] if st.session_state.menu_target != doc["文件名"] else None
                        st.rerun()

                if st.session_state.menu_target == doc["文件名"]:
                    with st.container():
                        mc1, mc2, mc3 = st.columns(3)
                        with mc1:
                            if st.button("PDF", key=f"open_{doc['文件名']}"):
                                pdf_path = os.path.join(PAPERS_DIR, doc["文件名"])
                                if os.path.exists(pdf_path):
                                    _open_file(pdf_path)
                                else:
                                    st.error(f"PDF 文件不存在: {pdf_path}")
                        with mc2:
                            if st.button("✏️", key=f"rename_btn_{doc['文件名']}", help="重命名"):
                                st.session_state.rename_target = doc["文件名"] if st.session_state.rename_target != doc["文件名"] else None
                                st.session_state.view_target = None
                                st.session_state.menu_target = None
                                st.rerun()
                        with mc3:
                            if st.button("📄", key=f"view_btn_{doc['文件名']}", help="查看切片"):
                                st.session_state.view_target = doc["文件名"] if st.session_state.view_target != doc["文件名"] else None
                                st.session_state.rename_target = None
                                st.session_state.menu_target = None
                                st.rerun()

                if st.session_state.rename_target == doc["文件名"]:
                    with st.container():
                        new_name = st.text_input("新文件名", key=f"rename_input_{doc['文件名']}", placeholder="输入新文件名（可选 .pdf 后缀）")
                        rc1, rc2 = st.columns(2)
                        with rc1:
                            if st.button("确认", key=f"rename_confirm_{doc['文件名']}", use_container_width=True):
                                if not new_name.strip():
                                    st.error("请输入新文件名。")
                                elif rename_document(doc["文件名"], new_name.strip()):
                                    st.success(f"已重命名为 {new_name.strip() if new_name.strip().endswith('.pdf') else new_name.strip() + '.pdf'}")
                                    st.session_state.rename_target = None
                                    st.rerun()
                                else:
                                    st.error("重命名失败：文件不存在、目标文件名已存在，或新旧名称相同。")
                        with rc2:
                            if st.button("取消", key=f"rename_cancel_{doc['文件名']}", use_container_width=True):
                                st.session_state.rename_target = None
                                st.rerun()

        # ── 批量删除 ──────────────────────────────────────
        if "show_delete" not in st.session_state:
            st.session_state.show_delete = False
        if st.button("🗑️ 删除论文", key="toggle_delete", use_container_width=True):
            st.session_state.show_delete = not st.session_state.show_delete

        if st.session_state.show_delete:
            st.divider()
            st.subheader("删除论文")
            delete_search = st.text_input("搜索要删除的论文", placeholder="输入文件名关键词...", key="delete_search", label_visibility="collapsed")
            delete_filtered = [d for d in docs if delete_search.lower() in d["文件名"].lower()] if delete_search else docs

            # 全选/取消全选必须在 checkbox 渲染之前处理
            if "_delete_toggle" in st.session_state:
                do_select = st.session_state.pop("_delete_toggle")
                for doc in delete_filtered:
                    st.session_state[f"del_{doc['文件名']}"] = do_select

            if delete_search and not delete_filtered:
                st.caption("无匹配结果")
            else:
                selected = {}
                for doc in delete_filtered:
                    selected[doc["文件名"]] = st.checkbox(doc["文件名"], key=f"del_{doc['文件名']}")
                selected_files = [k for k, v in selected.items() if v]

                col1, col2 = st.columns(2)
                with col1:
                    all_checked = all(selected.values())
                    if st.button("全选" if not all_checked else "取消全选", key="toggle_all_delete", use_container_width=True):
                        st.session_state._delete_toggle = not all_checked
                        st.rerun()
                with col2:
                    disabled = len(selected_files) == 0
                    label = f"删除已选 ({len(selected_files)} 篇)" if selected_files else "删除已选"
                    if st.button(label, key="batch_delete_exec", type="primary", use_container_width=True, disabled=disabled):
                        total = 0
                        for f in selected_files:
                            total += delete_document(f)
                        st.success(f"已删除 {len(selected_files)} 篇论文，共移除 {total} 个片段。")
                        st.session_state.show_delete = False
                        st.rerun()

    st.caption(f"知识库共 {_collection.count()} 个片段")

if st.session_state.view_target:
    show_chunks_dialog(st.session_state.view_target)
    st.session_state.view_target = None

def _get_memory_context():
    """返回 (summary, recent_messages) 用于构建 prompt 和检索"""
    history = [m for m in st.session_state.messages if m["role"] in ("user", "assistant")]
    if history and history[-1]["role"] == "user":
        history = history[:-1]

    user_turns = sum(1 for m in history if m["role"] == "user")
    if user_turns <= MAX_RECENT_TURNS:
        return "", history

    recent_user_count = 0
    cutoff = len(history)
    for i in range(len(history) - 1, -1, -1):
        if history[i]["role"] == "user":
            recent_user_count += 1
        if recent_user_count >= MAX_RECENT_TURNS:
            cutoff = i
            break

    recent = history[cutoff:]
    return st.session_state.conversation_summary, recent


def _update_summary():
    """将超出 recent 窗口的旧轮次增量合并到 conversation_summary"""
    msgs = st.session_state.messages
    user_turns = sum(1 for m in msgs if m["role"] == "user")

    if user_turns <= MAX_RECENT_TURNS:
        return

    recent_user_count = 0
    cutoff = len(msgs)
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            recent_user_count += 1
        if recent_user_count >= MAX_RECENT_TURNS:
            cutoff = i
            break

    new_msgs = msgs[st.session_state.summarized_idx:cutoff]
    if not new_msgs:
        return

    new_text = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}: {m['content'][:300]}"
        for m in new_msgs
    )

    existing = st.session_state.conversation_summary
    if existing:
        prompt = (
            f"已有对话摘要：\n{existing}\n\n"
            f"新增对话：\n{new_text}\n\n"
            f"请将新增对话整合到已有摘要中，生成更新后的简洁摘要。"
            f"保留关键的学术问题、方法论讨论、重要结论和未解决的疑问。250字以内。"
        )
    else:
        prompt = (
            f"对话内容：\n{new_text}\n\n"
            f"请生成简洁摘要，保留关键的学术问题、方法论讨论、重要结论和未解决的疑问。250字以内。"
        )

    resp = _get_chat_llm().chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
        max_tokens=350,
    )
    st.session_state.conversation_summary = resp.choices[0].message.content.strip()
    st.session_state.summarized_idx = cutoff


# ── 主区域：对话 ──────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("输入问题..."):
    _update_summary()
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        summary, recent = _get_memory_context()

        # ── 检索阶段（带进度展示） ──────────────────────────
        with st.status("检索相关论文片段...", expanded=True) as status:
            def _retrieval_progress(stage, state, message, elapsed=None, details=None):
                if state == "running":
                    status.update(label=f"⏳ {message}")
                elif state == "done":
                    status.write(f"✅ {message}")
                    if details and "variants" in details:
                        for i, v in enumerate(details["variants"]):
                            status.write(f"   • 变体{i + 1}: {v}")

            result = retrieve_and_rerank(query, _get_chat_llm(), CHAT_MODEL,
                                         history=recent, summary=summary,
                                         on_progress=_retrieval_progress)
            chunks = result["chunks"]
            total_retrieval = sum(result["timings"].values())
            status.update(label=f"检索完成 (总计 {total_retrieval:.1f}s)", state="complete")

        if not chunks:
            response = "知识库中暂无相关论文，请先上传论文。"
            st.markdown(response)
        else:
            context = "\n\n---\n\n".join(chunks)
            api_messages = [{"role": "system", "content": _build_system_prompt()}]
            api_messages.extend(recent)
            api_messages.append({
                "role": "user",
                "content": f"参考以下论文片段：\n\n{context}\n\n问题：{query}",
            })

            gen_t0 = time.perf_counter()
            placeholder = st.empty()
            collected = []
            for chunk in _get_chat_llm().chat.completions.create(
                model=CHAT_MODEL, messages=api_messages, stream=True
            ):
                content = chunk.choices[0].delta.content or ""
                collected.append(content)
                placeholder.markdown("".join(collected))
            response = _wrap_latex_math("".join(collected))
            placeholder.markdown(response)
            gen_time = round(time.perf_counter() - gen_t0, 2)
            st.caption(f"💬 LLM 生成耗时: {gen_time:.1f}s")

    st.session_state.messages.append({"role": "assistant", "content": response})
    #st.rerun()
