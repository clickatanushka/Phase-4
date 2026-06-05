"""
ui/app.py — DocuMind
Dark, clean, uncluttered.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import tempfile, time, datetime

st.set_page_config(
    page_title="DocuMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

* { font-family: 'Inter', sans-serif; }
code, .mono { font-family: 'JetBrains Mono', monospace; }

.stApp { background: #0f0f0f; color: #d4d4d4; }
section[data-testid="stSidebar"] { background: #0f0f0f; border-right: 1px solid #1e1e1e; }
.block-container { padding-top: 2.5rem; }

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { background: transparent; border-bottom: 1px solid #1e1e1e; gap: 0; }
.stTabs [data-baseweb="tab"] { background: transparent; color: #6b6b6b; border: none;
    padding: 8px 20px; font-size: 0.85rem; }
.stTabs [aria-selected="true"] { color: #ffffff; border-bottom: 2px solid #ffffff; }

/* inputs */
.stTextArea textarea, .stTextInput input {
    background: #161616 !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 6px !important;
    color: #d4d4d4 !important;
    font-size: 0.9rem !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #404040 !important;
    box-shadow: none !important;
}

/* file uploader */
div[data-testid="stFileUploader"] {
    background: #161616;
    border: 1px dashed #2a2a2a;
    border-radius: 6px;
}

/* sliders */
.stSlider [data-testid="stTickBar"] { display: none; }

/* buttons */
.stButton button {
    background: #1e1e1e;
    color: #d4d4d4;
    border: 1px solid #2a2a2a;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 6px 20px;
    transition: background 0.15s;
}
.stButton button:hover { background: #2a2a2a; border-color: #404040; color: #ffffff; }
.stButton button[kind="primary"] { background: #ffffff; color: #0f0f0f; border-color: #ffffff; }
.stButton button[kind="primary"]:hover { background: #e5e5e5; }

/* alerts */
.stAlert { background: #161616; border: 1px solid #2a2a2a; border-radius: 6px; }

/* progress */
.stProgress > div > div { background: #2a2a2a; }
.stProgress > div > div > div { background: #ffffff; }

/* divider */
hr { border-color: #1e1e1e; }

/* custom components */
.stat-row { display: flex; gap: 1px; margin: 16px 0; background: #1e1e1e; border-radius: 6px; overflow: hidden; }
.stat-box { flex: 1; padding: 16px 12px; text-align: center; background: #0f0f0f; }
.stat-val { font-size: 1.3rem; font-weight: 600; color: #ffffff; font-family: 'JetBrains Mono', monospace; }
.stat-lbl { font-size: 0.68rem; color: #6b6b6b; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 3px; }

.chunk-card {
    border: 1px solid #1e1e1e;
    border-radius: 6px;
    padding: 14px 16px;
    margin-bottom: 8px;
    background: #0f0f0f;
}
.chunk-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #6b6b6b; margin-bottom: 8px; }
.chunk-body { font-size: 0.85rem; color: #a3a3a3; line-height: 1.6; }

.job-card { border: 1px solid #1e1e1e; border-radius: 6px; padding: 14px 16px; margin-bottom: 8px; background: #0f0f0f; }
.job-id { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #6b6b6b; margin-top: 4px; }

.call-row { border-bottom: 1px solid #1e1e1e; padding: 10px 0; font-size: 0.82rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def stats(items: dict) -> str:
    boxes = "".join(
        f'<div class="stat-box"><div class="stat-val">{v}</div><div class="stat-lbl">{k}</div></div>'
        for k, v in items.items()
    )
    return f'<div class="stat-row">{boxes}</div>'

def check_env():
    m = []
    if not os.getenv("OPENAI_API_KEY"):   m.append("OPENAI_API_KEY")
    if not os.getenv("PINECONE_API_KEY"): m.append("PINECONE_API_KEY")
    return m


# ── Phase detection ───────────────────────────────────────────────────────────
from core.pipeline import async_available, phase3_available, phase4_available
ASYNC  = async_available()
P3     = phase3_available()
P4     = phase4_available()

# ── Session state ─────────────────────────────────────────────────────────────
if "jobs" not in st.session_state:
    st.session_state.jobs = []

if ASYNC and st.session_state.jobs:
    from core.pipeline import get_ingest_status
    for j in st.session_state.jobs:
        if j.get("state") not in ("SUCCESS", "FAILURE"):
            s = get_ingest_status(j["job_id"])
            j.update(state=s.state, step=s.step, pct=s.pct, result=s.result, error=s.error)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# DocuMind")
    st.divider()

    st.caption("CHUNKING")
    chunk_size    = st.slider("Chunk size", 100, 800, 400, 50, label_visibility="collapsed")
    st.caption(f"Size: {chunk_size} tokens")
    chunk_overlap = st.slider("Overlap", 0, 150, 50, 10, label_visibility="collapsed")
    st.caption(f"Overlap: {chunk_overlap} tokens")

    st.divider()
    st.caption("RETRIEVAL")
    top_k = st.slider("Top-k", 1, 15, 5, label_visibility="collapsed")
    st.caption(f"Top-k: {top_k} chunks")

    st.divider()
    st.caption("PHASES")
    for active, label in [
        (True,  "Phase 1 · Core RAG"),
        (ASYNC, "Phase 2 · Async"),
        (P3,    "Phase 3 · Guardrails"),
        (P4,    "Phase 4 · Observability"),
    ]:
        c = "#ffffff" if active else "#3a3a3a"
        st.markdown(f'<p style="color:{c};font-size:0.82rem;margin:4px 0">{"✓" if active else "·"} {label}</p>', unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
missing = check_env()
if missing:
    st.warning(f"Missing: {', '.join(missing)} — add to `.env` and restart.")

tab_ask, tab_jobs, tab_eval, tab_dash, tab_docs = st.tabs([
    "Ask", "Job Queue", "Eval", "Dashboard", "Documents"
])


# ═══════════════════════════════
# ASK
# ═══════════════════════════════
with tab_ask:
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("**Upload**")
        uploaded = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

        if uploaded:
            if st.button("Ingest document", use_container_width=True):
                if missing:
                    st.error("Add API keys first.")
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded.read())
                        tmp_path = tmp.name

                    if ASYNC:
                        from core.pipeline import submit_ingest_job
                        try:
                            job_id = submit_ingest_job(tmp_path, chunk_size, chunk_overlap)
                            st.success("Job submitted")
                            st.code(job_id)
                            st.caption("→ Track in Job Queue tab")
                            st.session_state.jobs.insert(0, {
                                "job_id": job_id, "filename": uploaded.name,
                                "tmp_path": tmp_path, "state": "PENDING", "step": "Queued...", "pct": 0.0,
                            })
                        except Exception as e:
                            st.error(str(e))
                    else:
                        from core.pipeline import ingest_document
                        pb = st.progress(0)
                        cap = st.empty()
                        def _p(step, pct): pb.progress(pct); cap.caption(step)
                        r = ingest_document(tmp_path, chunk_size, chunk_overlap, _p)
                        os.unlink(tmp_path)
                        if r.status == "error":
                            st.error(r.error)
                        else:
                            st.success(f"Ingested: {r.doc_name}")
                            st.markdown(stats({"Chunks": r.chunk_count, "Pages": r.page_count, "Tokens": f"{r.total_tokens:,}"}), unsafe_allow_html=True)
        else:
            st.markdown(stats({"Chunk size": chunk_size, "Overlap": chunk_overlap, "Top-k": top_k}), unsafe_allow_html=True)

    with right:
        st.markdown("**Question**")
        question = st.text_area("", placeholder="What is the refund policy?", height=110, label_visibility="collapsed")

        c1, c2 = st.columns([4, 1])
        with c2: show_chunks = st.toggle("Sources", value=True)
        with c1: ask = st.button("Ask", use_container_width=True)

        if ask:
            if missing: st.error("Add API keys first.")
            elif not question.strip(): st.warning("Enter a question.")
            else:
                try:
                    from core.pipeline import query_document
                    with st.spinner(""):
                        gen, sources = query_document(question=question, top_k=top_k, stream=True)
                    st.markdown("**Answer**")
                    st.write_stream(gen)

                    if show_chunks and sources:
                        st.divider()
                        st.caption(f"SOURCES — {len(sources)} chunks retrieved")
                        for i, c in enumerate(sources, 1):
                            pct = int(c["score"] * 100)
                            st.markdown(f"""<div class="chunk-card">
                                <div class="chunk-meta">#{i} · {c["doc_name"]} · p.{c["page_num"]} · {pct}% match</div>
                                <div class="chunk-body">{c["text"][:350]}{"…" if len(c["text"])>350 else ""}</div>
                            </div>""", unsafe_allow_html=True)
                    elif not sources:
                        st.caption("No chunks found — ingest a document first.")
                except Exception as e:
                    st.error(str(e))


# ═══════════════════════════════
# JOB QUEUE
# ═══════════════════════════════
with tab_jobs:
    st.markdown("**Ingestion jobs**")

    if not ASYNC:
        st.info("Start Redis + Celery to enable async ingestion.")
    else:
        if st.button("Refresh", key="rj"): st.rerun()

        jobs = st.session_state.jobs
        if [j for j in jobs if j.get("state") not in ("SUCCESS","FAILURE")]:
            time.sleep(3); st.rerun()

        if not jobs:
            st.caption("No jobs yet.")
        else:
            for job in jobs:
                state  = job.get("state","PENDING")
                colors = {"SUCCESS":"#4ade80","FAILURE":"#f87171","PROGRESS":"#facc15","STARTED":"#facc15"}
                color  = colors.get(state, "#6b6b6b")
                st.markdown(f"""<div class="job-card">
                    <div style="display:flex;justify-content:space-between">
                        <span style="font-size:0.9rem">{job.get("filename","—")}</span>
                        <span style="color:{color};font-size:0.8rem;font-weight:500">{state}</span>
                    </div>
                    <div class="job-id">{job["job_id"]}</div>
                    <div style="color:#6b6b6b;font-size:0.8rem;margin-top:6px">{job.get("step","")}</div>
                </div>""", unsafe_allow_html=True)
                if state == "PROGRESS": st.progress(job.get("pct",0))
                elif state == "SUCCESS" and job.get("result"):
                    r = job["result"]
                    st.markdown(stats({"Chunks":r.get("chunk_count","—"),"Pages":r.get("page_count","—"),"Tokens":f"{r.get('total_tokens',0):,}"}), unsafe_allow_html=True)
                elif state == "FAILURE": st.error(job.get("error",""))


# ═══════════════════════════════
# EVAL
# ═══════════════════════════════
with tab_eval:
    st.markdown("**Evaluation metrics**")

    if not P3:
        st.info("Ask a question to start logging metrics.")
    else:
        if st.button("Refresh", key="re"): st.rerun()
        try:
            from phases.phase3_hard.evaluation import get_metrics_summary, check_drift
            s = get_metrics_summary()
            if s["count"] == 0:
                st.caption("No queries logged yet.")
            else:
                st.markdown(stats({
                    "Queries":       s["count"],
                    "Faithfulness":  s["avg_faithfulness"],
                    "Retrieval":     s["avg_retrieval_score"],
                    "Avg latency":   f"{s['avg_latency_ms']}ms",
                    "p95 latency":   f"{s['p95_latency_ms']}ms",
                    "Cache hit rate":f"{s['cache_hit_rate']}%",
                }), unsafe_allow_html=True)

                alerts = check_drift()
                if alerts:
                    st.divider()
                    st.caption("DRIFT ALERTS")
                    for a in alerts:
                        st.warning(f"{a.metric} dropped {a.drop_pct}% — was {a.baseline}, now {a.current}")
                else:
                    st.success("No drift detected.")
        except Exception as e:
            st.error(str(e))

        st.divider()
        st.caption("RAGAS EVALUATION")
        ragas_file = st.file_uploader("Upload test set (.json)", type=["json","txt"], key="rf")
        if ragas_file:
            import json, re as _re
            raw = ragas_file.read()
            if isinstance(raw, bytes): raw = raw.decode("utf-8")
            raw = _re.sub(r"[\n\r]", " ", raw)
            raw = _re.sub(r" {2,}", " ", raw)
            try:
                data = json.loads(raw)
                st.caption(f"{len(data)} pairs loaded")
                if st.button("Run RAGAS"):
                    with st.spinner("Running evaluation..."):
                        try:
                            from phases.phase3_hard.ragas_eval import build_test_set_from_pipeline, run_ragas_evaluation
                            report = run_ragas_evaluation(build_test_set_from_pipeline(data, top_k=top_k))
                            if "error" in report:
                                st.error(report["error"])
                            else:
                                sc = report["scores"]
                                st.markdown(stats({
                                    "Faithfulness": sc.get("faithfulness","—"),
                                    "Relevancy":    sc.get("answer_relevancy","—"),
                                    "Precision":    sc.get("context_precision","—"),
                                    "Recall":       sc.get("context_recall","—"),
                                }), unsafe_allow_html=True)
                        except Exception as e:
                            st.error(str(e))
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")

        st.caption('Format: [{"question":"...","ground_truth":"..."}]')


# ═══════════════════════════════
# DASHBOARD
# ═══════════════════════════════
with tab_dash:
    st.markdown("**Cost · latency · usage**")

    if not P4:
        st.info("Ask a question to start logging observability data.")
    else:
        try:
            from phases.phase4_obs.metrics_store import get_summary, get_daily_costs, get_latency_series, get_recent_calls
            import pandas as pd

            c1, c2 = st.columns([5,1])
            with c2:
                days = st.selectbox("", [1,7,14,30], index=1, format_func=lambda x: f"{x}d", label_visibility="collapsed")
                if st.button("Refresh", key="rd"): st.rerun()

            s = get_summary(days=days)
            st.markdown(stats({
                "Calls":    s["llm_calls"],
                "Tokens":   f"{s['total_tokens']:,}",
                "Cost":     f"${s['total_cost_usd']:.4f}",
                "Avg lat":  f"{s['avg_latency_ms']}ms",
                "Cache":    f"{s['cache_hit_rate']}%",
            }), unsafe_allow_html=True)

            daily = get_daily_costs(days=days)
            if daily:
                df = pd.DataFrame(daily).set_index("day")
                st.caption("COST PER DAY ($)")
                st.bar_chart(df[["cost"]], height=160)
                st.caption("QUERIES PER DAY")
                st.bar_chart(df[["calls"]], height=160)

            latency = get_latency_series(days=days)
            if latency:
                st.caption("LATENCY (ms)")
                st.line_chart(pd.DataFrame(latency).set_index("day")[["avg_ms","p95_ms"]], height=160)

            recent = get_recent_calls(10)
            if recent:
                st.divider()
                st.caption("RECENT CALLS")
                for call in recent:
                    ts   = datetime.datetime.fromtimestamp(call["ts"]).strftime("%H:%M:%S")
                    icon = "⚡" if call["cache_hit"] else "→"
                    q    = (call["question"] or "")[:80]
                    st.markdown(f"""<div class="call-row">
                        <div style="display:flex;justify-content:space-between;color:#6b6b6b;font-size:0.75rem;font-family:monospace">
                            <span>{ts} &nbsp; {icon} {call["model"]}</span>
                            <span>{call["total_tokens"]} tok &nbsp; ${call["cost_usd"]:.5f} &nbsp; {call["latency_ms"]:.0f}ms</span>
                        </div>
                        <div style="color:#a3a3a3;font-size:0.83rem;margin-top:3px">{q}</div>
                    </div>""", unsafe_allow_html=True)
        except Exception as e:
            st.error(str(e))


# ═══════════════════════════════
# DOCUMENTS
# ═══════════════════════════════
with tab_docs:
    st.markdown("**Indexed documents**")
    if st.button("Refresh", key="rdoc"): st.rerun()

    if not missing:
        try:
            from core.vector_store import list_indexed_documents, get_index_stats
            s = get_index_stats()
            st.markdown(stats({"Vectors": f"{s['total_vectors']:,}", "Dimensions": s["dimension"], "Metric": "cosine"}), unsafe_allow_html=True)
            docs = list_indexed_documents()
            if docs:
                for doc in docs:
                    c1, c2 = st.columns([6,1])
                    with c1: st.markdown(f"`{doc}`")
                    with c2:
                        if st.button("Remove", key=f"d_{doc}"):
                            from core.pipeline import remove_document
                            remove_document(doc); st.rerun()
            else:
                st.caption("No documents indexed yet.")
        except Exception as e:
            st.error(str(e))
    else:
        st.caption("Add API keys to see documents.")