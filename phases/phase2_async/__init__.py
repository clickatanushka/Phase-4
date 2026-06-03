"""
phases/phase2_async/__init__.py

Phase 2 — Async Ingestion (Weeks 6–7)

WHAT TO BUILD:
  - Move ingest_document() into a Celery task
  - Upload endpoint returns job_id in < 500ms
  - /status/{job_id} endpoint returns progress
  - Redis as both broker and result backend

SWAP POINTS (search "Phase 2" in core/pipeline.py):
  - pipeline.ingest_document() → submit_ingestion_job() → job_id
  - Celery task calls the existing ingest_pdf / embed_chunks / upsert_chunks

STUB: uncomment requirements.txt lines for celery and redis first.
"""

# from celery import Celery
# from core.pipeline import ingest_document
#
# celery_app = Celery("documind", broker=os.getenv("CELERY_BROKER_URL"))
#
# @celery_app.task(bind=True)
# def ingest_task(self, pdf_path: str, chunk_size: int, chunk_overlap: int):
#     def progress(step, pct):
#         self.update_state(state="PROGRESS", meta={"step": step, "pct": pct})
#     return ingest_document(pdf_path, chunk_size, chunk_overlap, progress)
