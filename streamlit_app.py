import os
import streamlit as st
from app import DocumentStore, build_qa_chain, UPLOADS_DIR

# ── Page Config ──────────────────────────────────────────────────────

st.set_page_config(
    page_title="DocChat – AI Document Q&A",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  .app-header {
    text-align: center;
    padding: 1.2rem 0 0.6rem;
  }
  .app-header h1 {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
  }
  .app-header p {
    color: #9ca3af;
    font-size: 0.95rem;
    margin-top: 0.2rem;
  }

  .gradient-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, #667eea, #764ba2, transparent);
    border: none;
    margin: 0.5rem 0 1rem;
  }

  .source-chip {
    display: inline-block;
    background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
    border: 1px solid #3a3a5c;
    border-radius: 8px;
    padding: 0.4rem 0.75rem;
    margin: 0.2rem 0.2rem 0.2rem 0;
    font-size: 0.8rem;
    color: #c4c4e0;
  }
  .source-chip strong { color: #a78bfa; }

  .doc-card {
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    border-radius: 8px;
    padding: 0.5rem 0.7rem;
    margin-bottom: 0.4rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .doc-card span {
    color: #d1d5db;
    font-size: 0.85rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 180px;
  }

  .no-docs-banner {
    text-align: center;
    padding: 3rem 1rem;
    color: #6b7280;
  }
  .no-docs-banner h3 { color: #9ca3af; }
</style>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "doc_store" not in st.session_state:
    st.session_state["doc_store"] = DocumentStore()

store: DocumentStore = st.session_state["doc_store"]

# ── Sidebar — Document Manager ───────────────────────────────────────

with st.sidebar:
    st.markdown("### 📄 Document Manager")
    st.caption("Upload documents to build your knowledge base")
    st.markdown("---")

    # File uploader
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "csv", "docx"],
        accept_multiple_files=True,
        key="file_uploader",
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("📥 Process & Add", use_container_width=True):
            for uf in uploaded_files:
                save_path = os.path.join(UPLOADS_DIR, uf.name)
                with open(save_path, "wb") as f:
                    f.write(uf.getbuffer())
                try:
                    n = store.add_document(save_path, uf.name)
                    st.success(f"✅ **{uf.name}** — {n} chunks added")
                except Exception as e:
                    st.error(f"❌ {uf.name}: {e}")
            st.rerun()

    st.markdown("---")

    # List loaded documents
    docs = store.list_documents()
    total_chunks = store.document_count()

    st.markdown(f"**Loaded Documents** ({len(docs)} files · {total_chunks} chunks)")

    if docs:
        for doc_name in docs:
            col1, col2 = st.columns([4, 1])
            with col1:
                ext = os.path.splitext(doc_name)[1].lower()
                icon = {".pdf": "📕", ".txt": "📝", ".csv": "📊", ".docx": "📘"}.get(ext, "📄")
                st.markdown(f"{icon} `{doc_name}`")
            with col2:
                if st.button("🗑️", key=f"del_{doc_name}", help=f"Delete {doc_name}"):
                    removed = store.delete_document(doc_name)
                    # Also remove the file from disk
                    disk_path = os.path.join(UPLOADS_DIR, doc_name)
                    if os.path.exists(disk_path):
                        os.remove(disk_path)
                    st.toast(f"Deleted {doc_name} ({removed} chunks)")
                    st.rerun()
    else:
        st.caption("No documents loaded yet.")

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()
    with col_b:
        if st.button("💣 Reset All", use_container_width=True, help="Delete all documents and chat"):
            store.reset()
            st.session_state["messages"] = []
            # Clean uploads folder
            for f in os.listdir(UPLOADS_DIR):
                os.remove(os.path.join(UPLOADS_DIR, f))
            st.rerun()

    st.markdown("---")
    st.caption("Supports: PDF · TXT · CSV · DOCX")

# ── Header ───────────────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
  <h1>📄 DocChat</h1>
  <p>Upload documents, ask anything — AI answers from your files</p>
</div>
<div class="gradient-divider"></div>
""", unsafe_allow_html=True)

# ── No-documents banner ─────────────────────────────────────────────

if not docs:
    st.markdown("""
    <div class="no-docs-banner">
      <h3>👋 Welcome to DocChat</h3>
      <p>Upload PDF, TXT, CSV, or DOCX files using the sidebar<br>
      then start asking questions about your documents.</p>
    </div>
    """, unsafe_allow_html=True)

# ── Render Chat History ──────────────────────────────────────────────

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📎 Sources", expanded=False):
                for src in msg["sources"]:
                    st.markdown(
                        f'<span class="source-chip"><strong>{src}</strong></span>',
                        unsafe_allow_html=True,
                    )

# ── Handle Input ─────────────────────────────────────────────────────

prompt = st.chat_input("Ask a question about your documents...")

if prompt:
    # Save & show user message
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    # Check if documents exist
    if store.document_count() == 0:
        answer = "⚠️ No documents loaded. Please upload files from the sidebar first."
        sources = []
    else:
        with st.spinner("Searching your documents..."):
            try:
                retriever = store.get_retriever()
                qa_chain = build_qa_chain(retriever)
                result = qa_chain.invoke({"query": prompt})
                answer = result["result"]
                sources = list(set(
                    doc.metadata.get("source", "Unknown")
                    for doc in result.get("source_documents", [])
                ))
            except Exception as e:
                answer = f"⚠️ Error: {e}"
                sources = []

    # Show assistant response
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(answer)
        if sources:
            with st.expander("📎 Sources", expanded=False):
                for src in sources:
                    st.markdown(
                        f'<span class="source-chip"><strong>{src}</strong></span>',
                        unsafe_allow_html=True,
                    )

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
