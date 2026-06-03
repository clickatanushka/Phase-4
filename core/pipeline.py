"""
core/pipeline.py
Phase 1 — end-to-end orchestrator

This is the single entry point the UI calls.
Phase 2: split ingest_document() into: submit_job() → returns job_id
                                        run_ingestion_task() → Celery task
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from core.ingestion  import ingest_pdf, Chunk
from core.embeddings import embed_chunks, embed_query
from core.vector_store import upsert_chunks, query_index, delete_document, get_index_stats
from core.generation import generate_answer


# ── Result models ─────────────────────────────────────────────────────────────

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
    answer: str          # full text (non-streaming path)
    sources: list[dict]  # retrieved chunks with scores
    query: str
    top_k: int


# ── Ingestion ─────────────────────────────────────────────────────────────────

def ingest_document(
    pdf_path: str | Path,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    progress_callback=None,   # callable(step: str, pct: float)
) -> IngestResult:
    """
    Full ingestion pipeline: PDF → chunks → embeddings → Pinecone upsert.

    progress_callback receives (step_name, 0.0–1.0) for UI progress bars.

    Phase 2: return job_id here; move everything below into Celery task.
    """
    pdf_path = Path(pdf_path)

    try:
        # Step 1: chunk
        if progress_callback:
            progress_callback("Extracting & chunking PDF...", 0.1)
        chunks = ingest_pdf(pdf_path, chunk_size, chunk_overlap)

        # Step 2: embed
        if progress_callback:
            progress_callback("Generating embeddings...", 0.4)
        embeddings = embed_chunks(chunks)

        # Step 3: upsert
        if progress_callback:
            progress_callback("Uploading to vector store...", 0.8)
        upsert_chunks(chunks, embeddings)

        if progress_callback:
            progress_callback("Done.", 1.0)

        pages = sorted(set(c.page_num for c in chunks))
        return IngestResult(
            doc_name=pdf_path.stem,
            chunk_count=len(chunks),
            page_count=len(pages),
            total_tokens=sum(c.token_count for c in chunks),
        )

    except Exception as e:
        return IngestResult(
            doc_name=pdf_path.stem,
            chunk_count=0,
            page_count=0,
            total_tokens=0,
            status="error",
            error=str(e),
        )


# ── Query ─────────────────────────────────────────────────────────────────────

def query_document(
    question: str,
    top_k: int = 5,
    stream: bool = True,
    filter_doc: str | None = None,
):
    """
    Query pipeline: question → embed → retrieve → generate.

    Returns:
        If stream=True:  (generator, sources_list)
        If stream=False: QueryResult

    Phase 3: wrap with guardrails.check_input() before embed_query()
    """
    question = question.strip()
    if not question:
        raise ValueError("Question cannot be empty.")

    # Retrieve
    q_embedding = embed_query(question)
    sources = query_index(q_embedding, top_k=top_k, filter_doc=filter_doc)

    # Generate
    if stream:
        answer_gen = generate_answer(question, sources, stream=True)
        return answer_gen, sources
    else:
        answer = generate_answer(question, sources, stream=False)
        return QueryResult(
            answer=answer,
            sources=sources,
            query=question,
            top_k=top_k,
        )


# ── Utilities ─────────────────────────────────────────────────────────────────

def remove_document(doc_name: str) -> None:
    """Delete all vectors for a document from the index."""
    delete_document(doc_name)


def index_stats() -> dict:
    """Return current Pinecone index statistics."""
    return get_index_stats()
