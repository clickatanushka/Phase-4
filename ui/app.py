"""
ui/app.py
DocuMind — Streamlit interface

Run: streamlit run ui/app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from pathlib import Path
import tempfile
import time

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* Background */
.stApp {
    background: #0e1117;
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #1f2937;
}

/* Header */
.dm-header {
    padding: 1.5rem 0 1rem;
    border-bottom: 1px solid #1f2937;
    margin-bottom: 1.5rem;
}
.dm-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.dm-subtitle {
    color: #64748b;
    font-size: 0.85rem;
    margin-top: 0.25rem;
    font-weight: 400;
}

/* Chunk card */
.chunk-card {
    background: #1a2235;
    border: 1px solid #1f2d45;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 0.82rem;
    line-height: 1.6;
}
.chunk-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #4ade80;
    margin-bottom: 6px;
    display: flex;
    gap: 12px;
}
.chunk-score {
    color: #fb923c;
}
.chunk-text {
    color: #cbd5e1;
}

/* Answer container */
.answer-box {
    background: #0f1923;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    line-height: 1.8;
    color: #e2e8f0;
    font-size: 0.95rem;
}

/* Phase badge */
.phase-badge {
    display: inline-block;
    background: #1a2235;
    border: 1px solid #38bdf8;
    color: #38bdf8;
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 12px;
}

/* Metric cards */
.metric-row {
    display: flex;
    gap: 12px;
    margin: 1rem 0;
}
.metric-card {
    flex: 1;
    background: #1a2235;
    border: 1px solid #1f2937;
    border-radius: 8px;
    padding: 12px;
    text-align: center;
}
.metric-val {
    font-size: 1.4rem;
    font-weight: 700;
    color: #38bdf8;
    font-family: 'JetBrains Mono', monospace;
}
.metric-lbl {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Button overrides */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #4338ca);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* Streamlit overrides */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #1a2235 !important;
    border: 1px solid #1f2937 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.stSlider > div { color: #e2e8f0; }

div[data-testid="stFileUploader"] {
    background: #1a2235;
    border: 2px dashed #2d4a6b;
    border-radius: 10px;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Env check ─────────────────────────────────────────────────────────────────
def check_env() -> list[str]:
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.getenv("PINECONE_API_KEY"):
        missing.append("PINECONE_API_KEY")
    return missing


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="phase-badge">PHASE 1 · BUILD CORE</div>', unsafe_allow_html=True)
    st.markdown("## ⚙️ Settings")

    st.markdown("#### Chunking")
    chunk_size = st.slider(
        "Chunk size (tokens)",
        min_value=100, max_value=800, value=400, step=50,
        help="Tokens per chunk. Smaller = more precise but loses context. Larger = more context but noisy retrieval."
    )
    chunk_overlap = st.slider(
        "Chunk overlap (tokens)",
        min_value=0, max_value=150, value=50, step=10,
        help="Overlap between consecutive chunks. Prevents context loss at boundaries."
    )

    st.markdown("#### Retrieval")
    top_k = st.slider(
        "Chunks to retrieve (top-k)",
        min_value=1, max_value=15, value=5, step=1,
        help="How many chunks to retrieve and pass to the LLM. Higher = more context, higher cost."
    )

    st.divider()
    st.markdown("#### Roadmap")
    st.markdown("""
    - ✅ **Phase 1** — Core RAG ← *you are here*
    - 🔲 **Phase 2** — Async ingestion
    - 🔲 **Phase 3** — Guardrails + cache + eval
    - 🔲 **Phase 4** — Observability
    """)


# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="dm-header">
    <h1 class="dm-title">🧠 DocuMind</h1>
    <p class="dm-subtitle">Enterprise document assistant · Production RAG Engineer Series</p>
</div>
""", unsafe_allow_html=True)

# Env warning
missing = check_env()
if missing:
    st.warning(f"⚠️ Missing API keys: **{', '.join(missing)}**. Add them to your `.env` file and restart the app.", icon="🔑")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_main, tab_docs = st.tabs(["🧠  DocuMind", "🗂️  Manage Documents"])


# ── Tab 1: Upload + Query (combined) ─────────────────────────────────────────
with tab_main:

    left_col, right_col = st.columns([1, 1], gap="large")

    # ── LEFT: Upload ──────────────────────────────────────────────────────────
    with left_col:
        st.markdown("### 📄 Upload Document")

        uploaded_file = st.file_uploader(
            "Drop a PDF here",
            type=["pdf"],
            help="Policy docs, manuals, SOPs. Larger files take longer to embed."
        )

        if uploaded_file:
            if st.button("⚡ Ingest Document", use_container_width=True):
                if missing:
                    st.error("API keys missing — check your `.env` file.")
                else:
                    try:
                        from core.pipeline import ingest_document

                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name

                        progress_bar = st.progress(0)
                        status_text  = st.empty()

                        def update_progress(step: str, pct: float):
                            progress_bar.progress(pct)
                            status_text.markdown(f"**{step}**")

                        result = ingest_document(
                            tmp_path,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            progress_callback=update_progress,
                        )
                        os.unlink(tmp_path)

                        if result.status == "error":
                            st.error(f"Ingestion failed: {result.error}")
                        else:
                            st.success(f"✅ **{result.doc_name}** ready!")
                            st.markdown(f"""
                            <div class="metric-row">
                                <div class="metric-card">
                                    <div class="metric-val">{result.chunk_count}</div>
                                    <div class="metric-lbl">Chunks</div>
                                </div>
                                <div class="metric-card">
                                    <div class="metric-val">{result.page_count}</div>
                                    <div class="metric-lbl">Pages</div>
                                </div>
                                <div class="metric-card">
                                    <div class="metric-val">{result.total_tokens:,}</div>
                                    <div class="metric-lbl">Tokens</div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                    except Exception as e:
                        st.error(f"Error: {e}")
        else:
            st.markdown(f"""
            <div class="metric-row">
                <div class="metric-card">
                    <div class="metric-val">{chunk_size}</div>
                    <div class="metric-lbl">Chunk size</div>
                </div>
                <div class="metric-card">
                    <div class="metric-val">{chunk_overlap}</div>
                    <div class="metric-lbl">Overlap</div>
                </div>
                <div class="metric-card">
                    <div class="metric-val">{top_k}</div>
                    <div class="metric-lbl">Top-k</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── RIGHT: Query ──────────────────────────────────────────────────────────
    with right_col:
        st.markdown("### 💬 Ask a Question")

        question = st.text_area(
            "Your question",
            placeholder='e.g. "What is the refund policy?" or "How many leaves can I carry forward?"',
            height=120,
        )

        col_q1, col_q2 = st.columns([2, 1])
        with col_q2:
            show_chunks = st.toggle("Show chunks", value=True)
        with col_q1:
            ask_btn = st.button("🔍 Get Answer", use_container_width=True)

        if ask_btn:
            if missing:
                st.error("API keys missing — check your `.env` file.")
            elif not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    from core.pipeline import query_document

                    with st.spinner("Retrieving relevant passages..."):
                        answer_gen, sources = query_document(
                            question=question,
                            top_k=top_k,
                            stream=True,
                        )

                    st.markdown("#### 💡 Answer")
                    st.write_stream(answer_gen)

                    if show_chunks and sources:
                        st.markdown(f"#### 📚 Retrieved Chunks ({len(sources)})")
                        for i, chunk in enumerate(sources, 1):
                            score_pct = int(chunk["score"] * 100)
                            bar = "█" * (score_pct // 10) + "░" * (10 - score_pct // 10)
                            st.markdown(f"""
                            <div class="chunk-card">
                                <div class="chunk-meta">
                                    <span>#{i}</span>
                                    <span>📄 {chunk["doc_name"]}</span>
                                    <span>p.{chunk["page_num"]}</span>
                                    <span class="chunk-score">▌{bar} {score_pct}%</span>
                                </div>
                                <div class="chunk-text">{chunk["text"][:400]}{"..." if len(chunk["text"]) > 400 else ""}</div>
                            </div>
                            """, unsafe_allow_html=True)
                    elif not sources:
                        st.info("No chunks retrieved. Ingest a document first.")

                except Exception as e:
                    st.error(f"Query failed: {e}")
                    st.exception(e)


# ── Tab 2: Manage Documents ───────────────────────────────────────────────────
with tab_docs:
    st.markdown("### Indexed Documents")

    col_d1, col_d2 = st.columns([2, 1])
    with col_d2:
        st.button("🔄 Refresh", use_container_width=True)

    if not missing:
        try:
            from core.vector_store import list_indexed_documents, get_index_stats

            stats = get_index_stats()
            st.markdown(f"""
            <div class="metric-row">
                <div class="metric-card">
                    <div class="metric-val">{stats['total_vectors']:,}</div>
                    <div class="metric-lbl">Total vectors</div>
                </div>
                <div class="metric-card">
                    <div class="metric-val">{stats['dimension']}</div>
                    <div class="metric-lbl">Dimensions</div>
                </div>
                <div class="metric-card">
                    <div class="metric-val">cosine</div>
                    <div class="metric-lbl">Metric</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            docs = list_indexed_documents()
            if docs:
                st.markdown(f"**{len(docs)} document(s) indexed:**")
                for doc in docs:
                    col_doc, col_del = st.columns([5, 1])
                    with col_doc:
                        st.markdown(f"📄 `{doc}`")
                    with col_del:
                        if st.button("🗑️", key=f"del_{doc}", help=f"Remove {doc}"):
                            from core.pipeline import remove_document
                            remove_document(doc)
                            st.success(f"Removed **{doc}**")
                            st.rerun()
            else:
                st.info("No documents indexed yet. Upload a PDF on the main tab.")

        except Exception as e:
            st.error(f"Could not connect to vector store: {e}")
    else:
        st.info("Add API keys to your `.env` file to see indexed documents.")