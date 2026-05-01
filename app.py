import os
import shutil
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from rag import ingest_pdf, retrieve, retrieve_and_rerank, collection, list_documents, delete_document

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(BASE_DIR, "papers")
os.makedirs(PAPERS_DIR, exist_ok=True)

_llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
CHAT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

SYSTEM_PROMPT = (
    "你是一个学术助手，只根据提供的论文片段回答问题。"
    "如果片段中没有相关信息，请明确说明无法从已有论文中找到答案，不要编造内容。"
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

            response = st.latex("你好")

    st.session_state.messages.append({"role": "assistant", "content": response})
