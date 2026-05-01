import os
import re
import shutil
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from rag import ingest_pdf, retrieve, retrieve_and_rerank, collection, list_documents, delete_document

load_dotenv()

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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(BASE_DIR, "papers")
os.makedirs(PAPERS_DIR, exist_ok=True)

_llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
CHAT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

SYSTEM_PROMPT = (
    "你是一个学术助手，只根据提供的论文片段回答问题。"
    "如果片段中没有相关信息，请明确说明无法从已有论文中找到答案，不要编造内容。"
    "重要格式要求：回答中出现的所有数学符号和公式必须用 $...$（行内公式）或 $$...$$（独立公式）包裹，"
    "例如 $\\forall z \\in [d]$、$\\mathcal{O}(n^2)$、$\\frac{1}{2}$。"
    "不要输出未经 $ 包裹的 LaTeX 命令。"
)

st.set_page_config(page_title="学术 RAG", layout="wide")
st.title("学术论文问答系统")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── 侧边栏：论文管理 ──────────────────────────────────────────
with st.sidebar:
    st.header("论文管理")

    uploaded_files = st.file_uploader("上传 PDF", type="pdf", accept_multiple_files=True)
    if st.button("导入知识库", use_container_width=True):
        if not uploaded_files:
            st.warning("未选择文件。")
        else:
            msgs = []
            for f in uploaded_files:
                dest = os.path.join(PAPERS_DIR, f.name)
                with open(dest, "wb") as out:
                    out.write(f.read())
                count = ingest_pdf(dest)
                msgs.append(f"{f.name}: {'已存在，跳过' if count == 0 else f'导入 {count} 个片段'}")
            st.success("\n".join(msgs))
            st.rerun()

    st.divider()
    st.subheader("已导入文档")

    docs = list_documents()
    if docs:
        st.dataframe(docs, use_container_width=True, hide_index=True)
        to_delete = st.selectbox("选择要删除的文档", [d["文件名"] for d in docs])
        if st.button("删除选中文档", type="primary", use_container_width=True):
            count = delete_document(to_delete)
            st.success(f"已删除《{to_delete}》，移除 {count} 个片段。")
            st.rerun()
    else:
        st.info("知识库为空，请先上传论文。")

    st.caption(f"知识库共 {collection.count()} 个片段")

# ── 主区域：对话 ──────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("输入问题..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        chunks = retrieve_and_rerank(query, _llm, CHAT_MODEL)
        if not chunks:
            response = "知识库中暂无相关论文，请先上传论文。"
            st.markdown(response)
        else:
            context = "\n\n---\n\n".join(chunks)
            api_messages = [

                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"参考以下论文片段：\n\n{context}\n\n问题：{query}"},
            ]

            def _stream():
                for chunk in _llm.chat.completions.create(
                    model=CHAT_MODEL, messages=api_messages, stream=True
                ):
                    yield chunk.choices[0].delta.content or ""

            response = st.write_stream(_stream())
            response = _wrap_latex_math(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
