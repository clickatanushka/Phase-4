"""
core/pipeline.py
Orchestrator — Phase 1 (sync) + Phase 2 (async) + Phase 3 (hardening)
"""

from __future__ import annotations
import os
import time
from dataclasses import dataclass
from pathlib import Path

from core.ingestion    import ingest_pdf
from core.embeddings   import embed_chunks, embed_query
from core.vector_store import upsert_chunks, query_index, delete_document, get_index_stats
from core.generation   import generate_answer


def _async_available() -> bool:
    try:
        import celery, redis  # noqa
        return bool(os.getenv("REDIS_URL") or os.getenv("CELERY_BROKER_URL"))
    except ImportError:
        return False

def _phase3_available() -> bool:
    try:
        from phases.phase3_hard.guardrails import check_input  # noqa
        return True
    except ImportError:
        return False


@dataclass
class IngestResult:
    doc_name: str
    chunk_count: int
    page_count: int
    total_tokens: int
    status: str = "success"
    error: str = ""

@dataclass
class QueryResult:
    answer: str
    sources: list[dict]
    query: str
    top_k: int
    cache_hit: bool = False
    latency_ms: float = 0.0


# ── Phase 1: Sync ingestion ───────────────────────────────────────────────────

def ingest_document(
    pdf_path: str | Path,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    progress_callback=None,
) -> IngestResult:
    pdf_path = Path(pdf_path)
    try:
        if progress_callback: progress_callback("Extracting & chunking PDF...", 0.10)
        chunks = ingest_pdf(pdf_path, chunk_size, chunk_overlap)

        if progress_callback: progress_callback("Generating embeddings...", 0.40)
        embeddings = embed_chunks(chunks)

        if progress_callback: progress_callback("Uploading to vector store...", 0.80)
        upsert_chunks(chunks, embeddings)

        if progress_callback: progress_callback("Done.", 1.0)

        pages = sorted(set(c.page_num for c in chunks))
        return IngestResult(
            doc_name=pdf_path.stem,
            chunk_count=len(chunks),
            page_count=len(pages),
            total_tokens=sum(c.token_count for c in chunks),
        )
    except Exception as e:
        return IngestResult(doc_name=pdf_path.stem, chunk_count=0,
                            page_count=0, total_tokens=0, status="error", error=str(e))


# ── Phase 2: Async ingestion ──────────────────────────────────────────────────

def submit_ingest_job(pdf_path: str | Path, chunk_size: int = 400, chunk_overlap: int = 50) -> str:
    if not _async_available():
        raise RuntimeError("Phase 2 requires Redis. Set REDIS_URL in .env and start the Celery worker.")
    from phases.phase2_async.job_status import submit_ingest_job as _submit
    return _submit(str(pdf_path), chunk_size, chunk_overlap)

def get_ingest_status(job_id: str):
    from phases.phase2_async.job_status import get_job_status
    return get_job_status(job_id)


# ── Phase 3: Query with guardrails + cache + eval ─────────────────────────────

def query_document(
    question: str,
    top_k: int = 5,
    stream: bool = True,
    filter_doc: str | None = None,
):
    """
    Query pipeline with Phase 3 hardening:
      1. Guardrails: check + sanitize input
      2. Semantic cache: return cached answer if similar query seen before
      3. Retrieve + generate
      4. Guardrails: validate output grounding
      5. Cache: store new answer
      6. Evaluation: log metrics + check drift
    """
    t0 = time.time()
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    cache_hit = False

    # ── Phase 3: Guardrails input check ──────────────────────────────────────
    if _phase3_available():
        from phases.phase3_hard.guardrails import check_input, GuardrailError
        try:
            question = check_input(question)
        except GuardrailError as e:
            if stream:
                def _blocked():
                    yield f"🚫 **Blocked:** {e.reason}"
                return _blocked(), []
            else:
                return QueryResult(
                    answer=f"🚫 Blocked: {e.reason}",
                    sources=[], query=question, top_k=top_k,
                )

    # Embed query
    q_embedding = embed_query(question)

    # ── Phase 3: Semantic cache lookup ────────────────────────────────────────
    if _phase3_available() and _async_available():
        try:
            from phases.phase3_hard.cache import SemanticCache
            cache = SemanticCache()
            cached = cache.lookup(q_embedding)
            if cached:
                cache_hit = True
                latency_ms = (time.time() - t0) * 1000
                _log_metrics(question, cached["answer"], [], latency_ms, cache_hit=True)

                if stream:
                    def _cached_gen():
                        yield cached["answer"]
                        yield f"\n\n*⚡ Cache hit (similarity: {cached['score']})*"
                    return _cached_gen(), []
                else:
                    return QueryResult(
                        answer=cached["answer"], sources=[],
                        query=question, top_k=top_k,
                        cache_hit=True, latency_ms=latency_ms,
                    )
        except Exception:
            pass  # cache failure is non-fatal

    # ── Retrieve ──────────────────────────────────────────────────────────────
    sources = query_index(q_embedding, top_k=top_k, filter_doc=filter_doc)

    # ── Generate ──────────────────────────────────────────────────────────────
    if stream:
        def _stream_with_hooks():
            full_answer = ""
            for delta in generate_answer(question, sources, stream=True):
                full_answer += delta
                yield delta

            # Phase 3: output guardrail + cache store + eval log (after stream)
            if _phase3_available():
                try:
                    from phases.phase3_hard.guardrails import check_output
                    checked = check_output(full_answer, sources)
                    # If check_output added a warning, yield it
                    warning = checked[len(full_answer):]
                    if warning:
                        yield warning
                except Exception:
                    pass

                try:
                    if _async_available():
                        from phases.phase3_hard.cache import SemanticCache
                        SemanticCache().store(q_embedding, question, full_answer)
                except Exception:
                    pass

                latency_ms = (time.time() - t0) * 1000
                _log_metrics(question, full_answer, sources, latency_ms, cache_hit=False)

        return _stream_with_hooks(), sources

    else:
        answer = generate_answer(question, sources, stream=False)

        # Phase 3: output guardrail
        if _phase3_available():
            try:
                from phases.phase3_hard.guardrails import check_output
                answer = check_output(answer, sources)
            except Exception:
                pass

            try:
                if _async_available():
                    from phases.phase3_hard.cache import SemanticCache
                    SemanticCache().store(q_embedding, question, answer)
            except Exception:
                pass

        latency_ms = (time.time() - t0) * 1000
        _log_metrics(question, answer, sources, latency_ms, cache_hit=False)

        return QueryResult(
            answer=answer, sources=sources,
            query=question, top_k=top_k,
            cache_hit=False, latency_ms=latency_ms,
        )


# ── Eval helper ───────────────────────────────────────────────────────────────

def _log_metrics(question, answer, sources, latency_ms, cache_hit):
    try:
        from phases.phase3_hard.evaluation import (
            log_query, score_faithfulness, QueryMetrics
        )
        import time as _t
        avg_score = (sum(s.get("score", 0) for s in sources) / len(sources)) if sources else 0.0
        metrics = QueryMetrics(
            question=question,
            answer=answer[:500],
            retrieved_chunks=len(sources),
            retrieval_score=round(avg_score, 4),
            faithfulness=score_faithfulness(answer, sources),
            latency_ms=round(latency_ms, 1),
            cache_hit=cache_hit,
            timestamp=_t.time(),
        )
        log_query(metrics)
    except Exception:
        pass  # eval logging is never fatal


# ── Utilities ─────────────────────────────────────────────────────────────────

def remove_document(doc_name: str) -> None:
    delete_document(doc_name)

def index_stats() -> dict:
    return get_index_stats()

def async_available() -> bool:
    return _async_available()

def phase3_available() -> bool:
    return _phase3_available()