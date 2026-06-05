"""
phases/phase4_obs/metrics_store.py
SQLite-backed metrics store for all observable events.

Tables:
  llm_calls    — every LLM request: tokens, cost, latency
  retrievals   — every vector search: top-k scores, latency
  ingestions   — every document ingested: chunks, pages, tokens, duration

Cost model (update if you change models):
  gpt-4o-mini  input:  $0.15 / 1M tokens
               output: $0.60 / 1M tokens
  text-embedding-3-small: $0.02 / 1M tokens
"""

from __future__ import annotations
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass

DB_PATH = Path(os.getenv("METRICS_DB", "data/metrics/documind.db"))

# Cost per 1M tokens (USD)
COST_TABLE = {
    "gpt-4o-mini":              {"input": 0.15,  "output": 0.60},
    "gpt-4o":                   {"input": 5.00,  "output": 15.00},
    "text-embedding-3-small":   {"input": 0.02,  "output": 0.0},
}


# ── DB setup ──────────────────────────────────────────────────────────────────

def _get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

@contextmanager
def _db():
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db():
    with _db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS llm_calls (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          REAL NOT NULL,
            model       TEXT NOT NULL,
            input_tokens  INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens  INTEGER NOT NULL DEFAULT 0,
            cost_usd    REAL NOT NULL DEFAULT 0,
            latency_ms  REAL NOT NULL DEFAULT 0,
            cache_hit   INTEGER NOT NULL DEFAULT 0,
            question    TEXT
        );

        CREATE TABLE IF NOT EXISTS retrievals (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          REAL NOT NULL,
            top_k       INTEGER NOT NULL,
            avg_score   REAL NOT NULL DEFAULT 0,
            latency_ms  REAL NOT NULL DEFAULT 0,
            doc_name    TEXT
        );

        CREATE TABLE IF NOT EXISTS ingestions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          REAL NOT NULL,
            doc_name    TEXT NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            page_count  INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            duration_ms REAL NOT NULL DEFAULT 0,
            embedding_cost_usd REAL NOT NULL DEFAULT 0
        );
        """)

init_db()


# ── Cost calculation ──────────────────────────────────────────────────────────

def calc_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = COST_TABLE.get(model, {"input": 0.0, "output": 0.0})
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


# ── Write helpers ─────────────────────────────────────────────────────────────

def log_llm_call(
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    cache_hit: bool = False,
    question: str = "",
):
    cost = calc_cost(model, input_tokens, output_tokens)
    with _db() as conn:
        conn.execute("""
            INSERT INTO llm_calls
            (ts, model, input_tokens, output_tokens, total_tokens, cost_usd, latency_ms, cache_hit, question)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (time.time(), model, input_tokens, output_tokens,
              input_tokens + output_tokens, cost, latency_ms,
              int(cache_hit), question[:200]))


def log_retrieval(top_k: int, scores: list[float], latency_ms: float, doc_name: str = ""):
    avg = sum(scores) / len(scores) if scores else 0.0
    with _db() as conn:
        conn.execute("""
            INSERT INTO retrievals (ts, top_k, avg_score, latency_ms, doc_name)
            VALUES (?,?,?,?,?)
        """, (time.time(), top_k, avg, latency_ms, doc_name))


def log_ingestion(doc_name: str, chunk_count: int, page_count: int,
                  total_tokens: int, duration_ms: float):
    emb_cost = calc_cost("text-embedding-3-small", total_tokens, 0)
    with _db() as conn:
        conn.execute("""
            INSERT INTO ingestions
            (ts, doc_name, chunk_count, page_count, total_tokens, duration_ms, embedding_cost_usd)
            VALUES (?,?,?,?,?,?,?)
        """, (time.time(), doc_name, chunk_count, page_count,
              total_tokens, duration_ms, emb_cost))


# ── Read helpers ──────────────────────────────────────────────────────────────

def get_summary(days: int = 7) -> dict:
    """Aggregate stats for the last N days."""
    since = time.time() - days * 86400
    with _db() as conn:
        llm = conn.execute("""
            SELECT COUNT(*) as calls,
                   COALESCE(SUM(total_tokens),0) as tokens,
                   COALESCE(SUM(cost_usd),0) as cost,
                   COALESCE(AVG(latency_ms),0) as avg_lat,
                   COALESCE(SUM(cache_hit),0) as cache_hits
            FROM llm_calls WHERE ts >= ?
        """, (since,)).fetchone()

        ret = conn.execute("""
            SELECT COUNT(*) as calls, COALESCE(AVG(avg_score),0) as avg_score,
                   COALESCE(AVG(latency_ms),0) as avg_lat
            FROM retrievals WHERE ts >= ?
        """, (since,)).fetchone()

        ing = conn.execute("""
            SELECT COUNT(*) as count, COALESCE(SUM(embedding_cost_usd),0) as cost
            FROM ingestions WHERE ts >= ?
        """, (since,)).fetchone()

    total_cost = (llm["cost"] or 0) + (ing["cost"] or 0)
    total_calls = llm["calls"] or 0
    cache_hits  = llm["cache_hits"] or 0
    hit_rate    = round(cache_hits / total_calls * 100, 1) if total_calls > 0 else 0.0

    return {
        "llm_calls":        total_calls,
        "total_tokens":     llm["tokens"] or 0,
        "total_cost_usd":   round(total_cost, 6),
        "avg_latency_ms":   round(llm["avg_lat"] or 0, 1),
        "cache_hit_rate":   hit_rate,
        "retrieval_calls":  ret["calls"] or 0,
        "avg_ret_score":    round(ret["avg_score"] or 0, 3),
        "docs_ingested":    ing["count"] or 0,
        "embedding_cost":   round(ing["cost"] or 0, 6),
    }


def get_daily_costs(days: int = 14) -> list[dict]:
    """Cost per day for time-series chart."""
    since = time.time() - days * 86400
    with _db() as conn:
        rows = conn.execute("""
            SELECT DATE(ts, 'unixepoch', 'localtime') as day,
                   SUM(cost_usd) as cost,
                   COUNT(*) as calls
            FROM llm_calls WHERE ts >= ?
            GROUP BY day ORDER BY day
        """, (since,)).fetchall()
    return [{"day": r["day"], "cost": round(r["cost"], 6), "calls": r["calls"]} for r in rows]


def get_latency_series(days: int = 7) -> list[dict]:
    """Latency over time for time-series chart."""
    since = time.time() - days * 86400
    with _db() as conn:
        rows = conn.execute("""
            SELECT DATE(ts, 'unixepoch', 'localtime') as day,
                   AVG(latency_ms) as avg_ms,
                   MAX(latency_ms) as p95_ms
            FROM llm_calls WHERE ts >= ?
            GROUP BY day ORDER BY day
        """, (since,)).fetchall()
    return [{"day": r["day"], "avg_ms": round(r["avg_ms"], 1), "p95_ms": round(r["p95_ms"], 1)} for r in rows]


def get_recent_calls(limit: int = 20) -> list[dict]:
    """Most recent LLM calls for the activity log."""
    with _db() as conn:
        rows = conn.execute("""
            SELECT ts, model, input_tokens, output_tokens, cost_usd,
                   latency_ms, cache_hit, question
            FROM llm_calls ORDER BY ts DESC LIMIT ?
        """, (limit,)).fetchall()
    return [dict(r) for r in rows]
