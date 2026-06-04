"""
ui/app.py — DocuMind Streamlit interface
Phase 1 + Phase 2 + Phase 3: guardrails, semantic cache, eval metrics, drift alerts
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import tempfile, time

st.set_page_config(page_title="DocuMind", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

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
.chunk-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #4ade80; margin-bottom: 6px; display: flex; gap: 12px; }
.chunk-score { color: #fb923c; }
.chunk-text { color: #cbd5e1; }
.metric-row { display: flex; gap: 12px; margin: 1rem 0; }
.metric-card { flex: 1; background: #1a2235; border: 1px solid #1f2937; border-radius: 8px; padding: 12px; text-align: center; }
.metric-val { font-size: 1.4rem; font-weight: 700; color: #38bdf8; font-family: 'JetBrains Mono', monospace; }
.metric-lbl { font-size: 0.7rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
.phase-badge { display: inline-block; background: #1a2235; border: 1px solid #38bdf8; color: #38bdf8;
    font-size: 0.7rem; font-family: 'JetBrains Mono', monospace; padding: 2px 8px; border-radius: 4px; margin-bottom: 12px; }
.job-box { background: #111827; border: 1px solid #1f2937; border-radius: 8px;
    padding: 12px 16px; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; margin: 8px 0; }
.job-id { color: #64748b; font-size: 0.7rem; }
.guard-block { background: #2d1515; border: 1px solid #7f1d1d; border-radius: 8px; padding: 12px 16px; color: #fca5a5; font-size: 0.9rem; margin: 8px 0; }
.cache-hit { background: #0d2d1a; border: 1px solid #166534; border-radius: 8px; padding: 8px 14px; color: #86efac; font-size: 0.8rem; margin-bottom: 8px; }
.drift-alert { background: #2d1f00; border: 1px solid #92400e; border-radius: 8px; padding: 10px 14px; color: #fcd34d; font-size: 0.85rem; margin: 6px 0; }
.stButton > button { background: linear-gradient(135deg, #1d4ed8, #4338ca); color: white; border: none; border-radius: 8px; font-family: 'Space Grotesk', sans-serif; font-weight: 600; padding: 0.5rem 1.5rem; }
.stTextInput > div > div > input, .stTextArea > div > div > textarea { background: #1a2235 !important; border: 1px solid #1f2937 !important; color: #e2e8f0 !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] { background: #1a2235; border: 2px dashed #2d4a6b; border-radius: 10px; padding: 1rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def check_env():
    m = []
    if not os.getenv("OPENAI_API_KEY"):   m.append("OPENAI_API_KEY")
    if not os.getenv("PINECONE_API_KEY"): m.append("PINECONE_API_KEY")
    return m

def metrics_html(data: dict) -> str:
    items = "".join(
        f'<div class="metric-card"><div class="metric-val">{v}</div><div class="metric-lbl">{k}</div></div>'
        for k, v in data.items()
    )
    return f'<div class="metric-row">{items}</div>'


# ── Phase detection ───────────────────────────────────────────────────────────
from core.pipeline import async_available, phase3_available
ASYNC_MODE  = async_available()
PHASE3_MODE = phase3_available()

# ── Session state init ────────────────────────────────────────────────────────
if "jobs" not in st.session_state:
    st.session_state.jobs = []

# Update in-flight jobs
if ASYNC_MODE and st.session_state.jobs:
    from core.pipeline import get_ingest_status
    for j in st.session_state.jobs:
        if j.get("state") not in ("SUCCESS", "FAILURE"):
            s = get_ingest_status(j["job_id"])
            j["state"]  = s.state
            j["step"]   = s.step
            j["pct"]    = s.pct
            j["result"] = s.result
            j["error"]  = s.error


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    if PHASE3_MODE:
        phase_label = "PHASE 3 · HARDENING"
    elif ASYNC_MODE:
        phase_label = "PHASE 2 · ASYNC"
    else:
        phase_label = "PHASE 1 · BUILD CORE"
    st.markdown(f'<div class="phase-badge">{phase_label}</div>', unsafe_allow_html=True)
    st.markdown("## ⚙️ Settings")

    st.markdown("#### Chunking")
    chunk_size    = st.slider("Chunk size (tokens)", 100, 800, 400, 50)
    chunk_overlap = st.slider("Chunk overlap (tokens)", 0, 150, 50, 10)

    st.markdown("#### Retrieval")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 15, 5, 1)

    st.divider()
    st.markdown("#### System Status")
    async_txt  = "🟢 Async (Redis + Celery)" if ASYNC_MODE  else "🔘 Sync mode"
    phase3_txt = "🟢 Phase 3 hardening active" if PHASE3_MODE else "🔘 Phase 3 not active"
    st.markdown(async_txt + "  \n" + phase3_txt)

    st.divider()
    st.markdown("#### Roadmap")
    st.markdown(f"""
- ✅ **Phase 1** — Core RAG
- {'✅' if ASYNC_MODE else '🔲'} **Phase 2** — Async ingestion
- {'✅' if PHASE3_MODE else '🔲'} **Phase 3** — Guardrails + cache + eval {'← *active*' if PHASE3_MODE else ''}
- 🔲 **Phase 4** — Observability
""")


# ── Header ────────────────────────────────────────────────────────────────────
missing = check_env()
st.markdown("""<div class="dm-header">
    <h1 class="dm-title">🧠 DocuMind</h1>
    <p class="dm-subtitle">Enterprise document assistant · Production RAG Engineer Series</p>
</div>""", unsafe_allow_html=True)
if missing:
    st.warning(f"⚠️ Missing: **{', '.join(missing)}** — add to `.env` and restart.", icon="🔑")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_main, tab_jobs, tab_eval, tab_docs = st.tabs([
    "🧠  DocuMind", "📋  Job Queue", "📊  Eval & Metrics", "🗂️  Manage Documents"
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Main
# ═══════════════════════════════════════════════════════════════════════════════
with tab_main:
    left_col, right_col = st.columns([1, 1], gap="large")

    # ── Upload ────────────────────────────────────────────────────────────────
    with left_col:
        mode_label = "⚡ Async" if ASYNC_MODE else "🔄 Sync"
        st.markdown(f"### 📄 Upload Document <span style='font-size:0.75rem;color:#64748b'>{mode_label}</span>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Drop a PDF here", type=["pdf"])

        if uploaded_file:
            if st.button("⚡ Ingest Document", use_container_width=True):
                if missing:
                    st.error("API keys missing — check your `.env` file.")
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    if ASYNC_MODE:
                        from core.pipeline import submit_ingest_job
                        try:
                            job_id = submit_ingest_job(tmp_path, chunk_size, chunk_overlap)
                            st.success("✅ Job submitted instantly!")
                            st.markdown(f'<div class="job-box"><div class="job-id">JOB ID</div><div style="color:#38bdf8">{job_id}</div></div>', unsafe_allow_html=True)
                            st.info("📋 Track progress in the **Job Queue** tab →")
                            st.session_state.jobs.insert(0, {
                                "job_id": job_id, "filename": uploaded_file.name,
                                "tmp_path": tmp_path, "state": "PENDING", "step": "Queued...", "pct": 0.0,
                            })
                        except Exception as e:
                            st.error(f"Failed to submit: {e}")
                    else:
                        from core.pipeline import ingest_document
                        pb = st.progress(0)
                        st_txt = st.empty()
                        def _prog(step, pct):
                            pb.progress(pct); st_txt.markdown(f"**{step}**")
                        result = ingest_document(tmp_path, chunk_size, chunk_overlap, _prog)
                        os.unlink(tmp_path)
                        if result.status == "error":
                            st.error(f"Ingestion failed: {result.error}")
                        else:
                            st.success(f"✅ **{result.doc_name}** ready!")
                            st.markdown(metrics_html({"Chunks": result.chunk_count, "Pages": result.page_count, "Tokens": f"{result.total_tokens:,}"}), unsafe_allow_html=True)
        else:
            st.markdown(metrics_html({"Chunk size": chunk_size, "Overlap": chunk_overlap, "Top-k": top_k}), unsafe_allow_html=True)

    # ── Query ─────────────────────────────────────────────────────────────────
    with right_col:
        st.markdown("### 💬 Ask a Question")
        if PHASE3_MODE:
            st.markdown('<div style="font-size:0.75rem;color:#4ade80;margin-bottom:8px">🛡️ Guardrails active · 💾 Semantic cache active</div>', unsafe_allow_html=True)

        question = st.text_area("Your question",
            placeholder='"What is the refund policy?" or "How many leaves can I carry forward?"',
            height=120)

        col_q1, col_q2 = st.columns([2, 1])
        with col_q2:
            show_chunks = st.toggle("Show chunks", value=True)
        with col_q1:
            ask_btn = st.button("🔍 Get Answer", use_container_width=True)

        if ask_btn:
            if missing:
                st.error("API keys missing.")
            elif not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    from core.pipeline import query_document
                    with st.spinner("Retrieving..."):
                        answer_gen, sources = query_document(question=question, top_k=top_k, stream=True)

                    st.markdown("#### 💡 Answer")
                    full = st.write_stream(answer_gen)

                    # Phase 3: show cache stats inline
                    if PHASE3_MODE and ASYNC_MODE:
                        try:
                            from phases.phase3_hard.cache import SemanticCache
                            stats = SemanticCache().get_stats()
                            if stats["total"] > 0:
                                st.markdown(f'<div class="cache-hit">💾 Cache: {stats["hits"]} hits / {stats["total"]} queries · Hit rate: {stats["hit_rate"]}% · p50: {stats["p50_ms"]}ms</div>', unsafe_allow_html=True)
                        except Exception:
                            pass

                    if show_chunks and sources:
                        st.markdown(f"#### 📚 Retrieved Chunks ({len(sources)})")
                        for i, chunk in enumerate(sources, 1):
                            score_pct = int(chunk["score"] * 100)
                            bar = "█" * (score_pct // 10) + "░" * (10 - score_pct // 10)
                            st.markdown(f"""<div class="chunk-card">
                                <div class="chunk-meta"><span>#{i}</span><span>📄 {chunk["doc_name"]}</span><span>p.{chunk["page_num"]}</span><span class="chunk-score">▌{bar} {score_pct}%</span></div>
                                <div class="chunk-text">{chunk["text"][:400]}{"..." if len(chunk["text"]) > 400 else ""}</div>
                            </div>""", unsafe_allow_html=True)
                    elif not sources and "🚫" not in (full or ""):
                        st.info("No chunks retrieved. Ingest a document first.")

                except Exception as e:
                    st.error(f"Query failed: {e}")
                    st.exception(e)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Job Queue
# ═══════════════════════════════════════════════════════════════════════════════
with tab_jobs:
    st.markdown("### 📋 Ingestion Job Queue")
    if not ASYNC_MODE:
        st.info("Job queue is a Phase 2 feature. Start Redis + Celery and add `REDIS_URL` to `.env`.")
    else:
        jobs = st.session_state.jobs
        col_j1, col_j2 = st.columns([3, 1])
        with col_j2:
            if st.button("🔄 Refresh", use_container_width=True): st.rerun()

        active = [j for j in jobs if j.get("state") not in ("SUCCESS", "FAILURE", None)]
        if active:
            time.sleep(3); st.rerun()

        if not jobs:
            st.info("No jobs yet. Upload a document on the main tab.")
        else:
            for job in jobs:
                state  = job.get("state", "PENDING")
                step   = job.get("step", "Queued...")
                pct    = job.get("pct", 0.0)
                result = job.get("result")
                error  = job.get("error", "")
                color  = {"SUCCESS": "#4ade80", "FAILURE": "#f87171", "PROGRESS": "#38bdf8", "STARTED": "#facc15"}.get(state, "#64748b")
                st.markdown(f"""<div class="job-box">
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <span style="color:#e2e8f0;font-size:0.85rem">📄 {job.get('filename','unknown')}</span>
                        <span style="color:{color};font-weight:600">{state}</span>
                    </div>
                    <div class="job-id" style="margin-top:4px">{job['job_id']}</div>
                    <div style="color:#94a3b8;margin-top:4px">{step}</div>
                </div>""", unsafe_allow_html=True)
                if state == "PROGRESS": st.progress(pct)
                elif state == "SUCCESS" and result:
                    st.markdown(metrics_html({"Chunks": result.get("chunk_count","—"), "Pages": result.get("page_count","—"), "Tokens": f"{result.get('total_tokens',0):,}"}), unsafe_allow_html=True)
                elif state == "FAILURE": st.error(f"Error: {error}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Eval & Metrics (Phase 3)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.markdown("### 📊 Evaluation & Drift Monitoring")

    if not PHASE3_MODE:
        st.info("Phase 3 hardening is active — metrics will appear here after your first query.")
    else:
        col_e1, col_e2 = st.columns([3, 1])
        with col_e2:
            if st.button("🔄 Refresh metrics", use_container_width=True): st.rerun()

        try:
            from phases.phase3_hard.evaluation import get_metrics_summary, check_drift

            summary = get_metrics_summary()
            if summary["count"] == 0:
                st.info("No queries logged yet. Ask a question on the main tab.")
            else:
                st.markdown("#### Rolling Metrics (last 50 queries)")
                st.markdown(metrics_html({
                    "Queries":       summary["count"],
                    "Faithfulness":  summary["avg_faithfulness"],
                    "Retrieval":     summary["avg_retrieval_score"],
                    "Avg latency":   f"{summary['avg_latency_ms']}ms",
                    "p95 latency":   f"{summary['p95_latency_ms']}ms",
                    "Cache hit rate":f"{summary['cache_hit_rate']}%",
                }), unsafe_allow_html=True)

                # Drift alerts
                alerts = check_drift()
                if alerts:
                    st.markdown("#### ⚠️ Drift Alerts")
                    for alert in alerts:
                        icon = "🔴" if alert.severity == "critical" else "🟡"
                        st.markdown(f'<div class="drift-alert">{icon} <strong>{alert.metric}</strong> dropped {alert.drop_pct}% — baseline: {alert.baseline} → current: {alert.current}</div>', unsafe_allow_html=True)
                else:
                    st.success("✅ No drift detected — metrics within baseline.")

        except Exception as e:
            st.error(f"Could not load metrics: {e}")

        st.divider()
        st.markdown("#### 🧪 RAGAS Evaluation (Week 11)")
        st.markdown("Upload a labeled Q&A JSON file to run RAGAS scoring.")

        ragas_file = st.file_uploader("Upload test set JSON", type=["json"], key="ragas_upload")
        if ragas_file:
            import json
            test_data = json.load(ragas_file)
            st.info(f"Loaded {len(test_data)} Q&A pairs. Click below to run evaluation.")
            if st.button("▶️ Run RAGAS Evaluation"):
                with st.spinner("Running RAGAS... (this may take a few minutes)"):
                    try:
                        from phases.phase3_hard.ragas_eval import build_test_set_from_pipeline, run_ragas_evaluation
                        full_test_set = build_test_set_from_pipeline(test_data, top_k=top_k)
                        report = run_ragas_evaluation(full_test_set)
                        if "error" in report:
                            st.error(report["error"])
                            st.code("pip install ragas datasets")
                        else:
                            scores = report["scores"]
                            st.success("RAGAS evaluation complete!")
                            st.markdown(metrics_html({
                                "Faithfulness":       scores.get("faithfulness", "—"),
                                "Answer relevancy":   scores.get("answer_relevancy", "—"),
                                "Context precision":  scores.get("context_precision", "—"),
                                "Context recall":     scores.get("context_recall", "—"),
                            }), unsafe_allow_html=True)
                            st.info(f"Full report saved to: `{report.get('report_path','data/eval/')}`")
                    except Exception as e:
                        st.error(f"RAGAS failed: {e}")
                        st.code("pip install ragas datasets")

        st.markdown("**Test set JSON format:**")
        st.code('''[
  {"question": "What is the refund policy?", "ground_truth": "Refunds within 7 days."},
  {"question": "How many leaves can I carry forward?", "ground_truth": "Up to 10 days."}
]''', language="json")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Manage Documents
# ═══════════════════════════════════════════════════════════════════════════════
with tab_docs:
    st.markdown("### 🗂️ Indexed Documents")
    col_d1, col_d2 = st.columns([2, 1])
    with col_d2:
        st.button("🔄 Refresh", use_container_width=True, key="refresh_docs")

    if not missing:
        try:
            from core.vector_store import list_indexed_documents, get_index_stats
            stats = get_index_stats()
            st.markdown(metrics_html({"Vectors": f"{stats['total_vectors']:,}", "Dims": stats["dimension"], "Metric": "cosine"}), unsafe_allow_html=True)
            docs = list_indexed_documents()
            if docs:
                st.markdown(f"**{len(docs)} document(s) indexed:**")
                for doc in docs:
                    c1, c2 = st.columns([5, 1])
                    with c1: st.markdown(f"📄 `{doc}`")
                    with c2:
                        if st.button("🗑️", key=f"del_{doc}"):
                            from core.pipeline import remove_document
                            remove_document(doc); st.success(f"Removed **{doc}**"); st.rerun()
            else:
                st.info("No documents indexed yet.")
        except Exception as e:
            st.error(f"Could not connect to vector store: {e}")
    else:
        st.info("Add API keys to `.env` to see indexed documents.")