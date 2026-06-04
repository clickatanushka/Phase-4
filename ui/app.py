"""
ui/app.py — DocuMind Streamlit interface
Phase 1 + Phase 2: auto-detects Redis and switches to async ingestion.

Run:
    # Phase 1 (no Redis):
    streamlit run ui/app.py

    # Phase 2 (with Redis running):
    redis-server &
    celery -A phases.phase2_async.worker worker --loglevel=info &
    streamlit run ui/app.py
"""

import sys, os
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

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #0e1117; color: #e2e8f0; }
section[data-testid="stSidebar"] { background: #111827; border-right: 1px solid #1f2937; }
.dm-header { padding: 1.5rem 0 1rem; border-bottom: 1px solid #1f2937; margin-bottom: 1.5rem; }
.dm-title { font-size: 2rem; font-weight: 700; letter-spacing: -0.03em;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin: 0; }
.dm-subtitle { color: #64748b; font-size: 0.85rem; margin-top: 0.25rem; }
.chunk-card { background: #1a2235; border: 1px solid #1f2d45; border-left: 3px solid #38bdf8;
    border-radius: 8px; padding: 12px 16px; margin-bottom: 10px; font-size: 0.82rem; line-height: 1.6; }
.chunk-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #4ade80;
    margin-bottom: 6px; display: flex; gap: 12px; }
.chunk-score { color: #fb923c; }
.chunk-text { color: #cbd5e1; }
.metric-row { display: flex; gap: 12px; margin: 1rem 0; }
.metric-card { flex: 1; background: #1a2235; border: 1px solid #1f2937;
    border-radius: 8px; padding: 12px; text-align: center; }
.metric-val { font-size: 1.4rem; font-weight: 700; color: #38bdf8; font-family: 'JetBrains Mono', monospace; }
.metric-lbl { font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
.phase-badge { display: inline-block; background: #1a2235; border: 1px solid #38bdf8;
    color: #38bdf8; font-size: 0.7rem; font-family: 'JetBrains Mono', monospace;
    padding: 2px 8px; border-radius: 4px; margin-bottom: 12px; }
.async-badge { display: inline-block; background: #1a2f1a; border: 1px solid #4ade80;
    color: #4ade80; font-size: 0.7rem; font-family: 'JetBrains Mono', monospace;
    padding: 2px 8px; border-radius: 4px; margin-left: 8px; }
.job-box { background: #111827; border: 1px solid #1f2937; border-radius: 8px;
    padding: 12px 16px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; margin: 8px 0; }
.job-id { color: #64748b; font-size: 0.7rem; }
.stButton > button { background: linear-gradient(135deg, #1d4ed8, #4338ca); color: white;
    border: none; border-radius: 8px; font-family: 'Space Grotesk', sans-serif;
    font-weight: 600; padding: 0.5rem 1.5rem; }
.stTextInput > div > div > input, .stTextArea > div > div > textarea {
    background: #1a2235 !important; border: 1px solid #1f2937 !important;
    color: #e2e8f0 !important; border-radius: 8px !important; font-family: 'Space Grotesk', sans-serif !important; }
div[data-testid="stFileUploader"] { background: #1a2235; border: 2px dashed #2d4a6b; border-radius: 10px; padding: 1rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def check_env() -> list[str]:
    missing = []
    if not os.getenv("OPENAI_API_KEY"):  missing.append("OPENAI_API_KEY")
    if not os.getenv("PINECONE_API_KEY"): missing.append("PINECONE_API_KEY")
    return missing

def metrics_html(data: dict) -> str:
    items = "".join(
        f'<div class="metric-card"><div class="metric-val">{v}</div><div class="metric-lbl">{k}</div></div>'
        for k, v in data.items()
    )
    return f'<div class="metric-row">{items}</div>'


# ── Detect Phase 2 ────────────────────────────────────────────────────────────
from core.pipeline import async_available
ASYNC_MODE = async_available()

# ── Init session state early (before any tab renders) ────────────────────────
if "jobs" not in st.session_state:
    st.session_state.jobs = []

# Update job states so tab always has fresh data
if ASYNC_MODE and st.session_state.jobs:
    from core.pipeline import get_ingest_status
    for j in st.session_state.jobs:
        if j.get("state") not in ("SUCCESS", "FAILURE"):
            s = get_ingest_status(j["job_id"])
            j["state"] = s.state
            j["step"]  = s.step
            j["pct"]   = s.pct
            j["result"] = s.result
            j["error"]  = s.error


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    phase_label = "PHASE 2 · ASYNC" if ASYNC_MODE else "PHASE 1 · BUILD CORE"
    st.markdown(f'<div class="phase-badge">{phase_label}</div>', unsafe_allow_html=True)
    st.markdown("## ⚙️ Settings")

    st.markdown("#### Chunking")
    chunk_size    = st.slider("Chunk size (tokens)", 100, 800, 400, 50)
    chunk_overlap = st.slider("Chunk overlap (tokens)", 0, 150, 50, 10)

    st.markdown("#### Retrieval")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 15, 5, 1)

    st.divider()
    st.markdown("#### Status")
    if ASYNC_MODE:
        st.success("⚡ Async mode active (Redis + Celery)")
    else:
        st.info("🔄 Sync mode (set REDIS_URL to enable async)")

    st.divider()
    st.markdown("#### Roadmap")
    st.markdown(f"""
    - {'✅' if not ASYNC_MODE else '✅'} **Phase 1** — Core RAG
    - {'✅' if ASYNC_MODE else '🔲'} **Phase 2** — Async ingestion {'← *active*' if ASYNC_MODE else ''}
    - 🔲 **Phase 3** — Guardrails + cache + eval
    - 🔲 **Phase 4** — Observability
    """)


# ── Header ────────────────────────────────────────────────────────────────────
missing = check_env()
st.markdown("""
<div class="dm-header">
    <h1 class="dm-title">🧠 DocuMind</h1>
    <p class="dm-subtitle">Enterprise document assistant · Production RAG Engineer Series</p>
</div>
""", unsafe_allow_html=True)
if missing:
    st.warning(f"⚠️ Missing: **{', '.join(missing)}** — add to `.env` and restart.", icon="🔑")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_main, tab_jobs, tab_docs = st.tabs(["🧠  DocuMind", "📋  Job Queue", "🗂️  Manage Documents"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Main (Upload + Query side by side)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_main:
    left_col, right_col = st.columns([1, 1], gap="large")

    # ── LEFT: Upload ──────────────────────────────────────────────────────────
    with left_col:
        mode_label = "⚡ Async" if ASYNC_MODE else "🔄 Sync"
        st.markdown(f"### 📄 Upload Document <span style='font-size:0.75rem;color:#64748b'>{mode_label}</span>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader("Drop a PDF here", type=["pdf"])

        if uploaded_file:
            if st.button("⚡ Ingest Document", use_container_width=True):
                if missing:
                    st.error("API keys missing — check your `.env` file.")
                else:
                    # Save to temp file (needed for both sync + async)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    if ASYNC_MODE:
                        # ── Phase 2: submit job, return job_id instantly ──
                        from core.pipeline import submit_ingest_job
                        try:
                            job_id = submit_ingest_job(tmp_path, chunk_size, chunk_overlap)
                            st.success(f"✅ Job submitted instantly!")
                            st.markdown(f"""
                            <div class="job-box">
                                <div class="job-id">JOB ID</div>
                                <div style="color:#38bdf8">{job_id}</div>
                            </div>
                            """, unsafe_allow_html=True)
                            st.info("📋 Track progress in the **Job Queue** tab →")
                            # Save to session for quick access
                            if "jobs" not in st.session_state:
                                st.session_state.jobs = []
                            st.session_state.jobs.insert(0, {
                                "job_id": job_id,
                                "filename": uploaded_file.name,
                                "tmp_path": tmp_path,
                            })
                        except Exception as e:
                            st.error(f"Failed to submit job: {e}")

                    else:
                        # ── Phase 1: sync ingestion with progress bar ──────
                        from core.pipeline import ingest_document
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
                            st.markdown(metrics_html({
                                "Chunks": result.chunk_count,
                                "Pages": result.page_count,
                                "Tokens": f"{result.total_tokens:,}",
                            }), unsafe_allow_html=True)
        else:
            st.markdown(metrics_html({
                "Chunk size": chunk_size,
                "Overlap": chunk_overlap,
                "Top-k": top_k,
            }), unsafe_allow_html=True)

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
                        answer_gen, sources = query_document(question=question, top_k=top_k, stream=True)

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


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Job Queue (Phase 2 only)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_jobs:
    st.markdown("### 📋 Ingestion Job Queue")

    if not ASYNC_MODE:
        st.info("🔲 Job queue is a **Phase 2** feature. Start Redis and the Celery worker to enable async ingestion.\n\n```bash\nredis-server &\ncelery -A phases.phase2_async.worker worker --loglevel=info\n```\n\nThen add `REDIS_URL=redis://localhost:6379/0` to your `.env` and restart the app.")
    else:
        jobs = st.session_state.jobs

        col_j1, col_j2 = st.columns([3, 1])
        with col_j2:
            if st.button("🔄 Refresh status", use_container_width=True):
                st.rerun()

        # Auto-refresh every 3s while jobs are in-flight
        active = [j for j in jobs if j.get("state") not in ("SUCCESS", "FAILURE", None)]
        if active:
            import time as _t; _t.sleep(3); st.rerun()

        if not jobs:
            st.info("No jobs yet. Upload a document on the main tab.")
        else:
            for job in jobs:
                state  = job.get("state", "PENDING")
                step   = job.get("step", "Queued...")
                pct    = job.get("pct", 0.0)
                result = job.get("result")
                error  = job.get("error", "")

                color = {"SUCCESS": "#4ade80", "FAILURE": "#f87171",
                         "PROGRESS": "#38bdf8", "STARTED": "#facc15"}.get(state, "#64748b")

                st.markdown(f"""
                <div class="job-box">
                    <div style="display:flex; justify-content:space-between; align-items:center">
                        <span style="color:#e2e8f0; font-size:0.85rem">📄 {job.get('filename','unknown')}</span>
                        <span style="color:{color}; font-weight:600">{state}</span>
                    </div>
                    <div class="job-id" style="margin-top:4px">{job['job_id']}</div>
                    <div style="color:#94a3b8; margin-top:4px">{step}</div>
                </div>
                """, unsafe_allow_html=True)

                if state == "PROGRESS":
                    st.progress(pct)
                elif state == "SUCCESS" and result:
                    st.markdown(metrics_html({
                        "Chunks": result.get("chunk_count", "—"),
                        "Pages":  result.get("page_count", "—"),
                        "Tokens": f"{result.get('total_tokens', 0):,}",
                    }), unsafe_allow_html=True)
                elif state == "FAILURE":
                    st.error(f"Error: {error}")

        st.divider()
        st.markdown("**Worker status:** to check if the Celery worker is running:")
        st.code("celery -A phases.phase2_async.worker inspect ping", language="bash")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Manage Documents
# ═══════════════════════════════════════════════════════════════════════════════
with tab_docs:
    st.markdown("### 🗂️ Indexed Documents")

    col_d1, col_d2 = st.columns([2, 1])
    with col_d2:
        st.button("🔄 Refresh", use_container_width=True)

    if not missing:
        try:
            from core.vector_store import list_indexed_documents, get_index_stats
            stats = get_index_stats()
            st.markdown(metrics_html({
                "Vectors": f"{stats['total_vectors']:,}",
                "Dims": stats["dimension"],
                "Metric": "cosine",
            }), unsafe_allow_html=True)

            docs = list_indexed_documents()
            if docs:
                st.markdown(f"**{len(docs)} document(s) indexed:**")
                for doc in docs:
                    col_doc, col_del = st.columns([5, 1])
                    with col_doc:
                        st.markdown(f"📄 `{doc}`")
                    with col_del:
                        if st.button("🗑️", key=f"del_{doc}"):
                            from core.pipeline import remove_document
                            remove_document(doc)
                            st.success(f"Removed **{doc}**")
                            st.rerun()
            else:
                st.info("No documents indexed yet.")
        except Exception as e:
            st.error(f"Could not connect to vector store: {e}")
    else:
        st.info("Add API keys to `.env` to see indexed documents.")