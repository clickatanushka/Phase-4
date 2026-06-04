"""
phases/phase3_hard/cache.py
Week 9 — Semantic caching

Cache answers by embedding similarity, not exact string match.
"What is the refund policy?" and "How do refunds work?" → same cache entry.

Storage: Redis (reuses Phase 2 connection)
Key format: documind:cache:<idx>
Index: list of (embedding_vector, answer, question) stored in Redis as JSON

Performance tracking:
  - hit_count, miss_count stored in Redis
  - p50/p95 latency tracked per query
"""

from __future__ import annotations
import os
import json
import time
import numpy as np
from typing import Optional


CACHE_KEY_PREFIX   = "documind:cache:"
CACHE_INDEX_KEY    = "documind:cache:index"
CACHE_STATS_KEY    = "documind:cache:stats"
SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.92"))
MAX_CACHE_ENTRIES  = 1000


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def _get_redis():
    import redis as redis_lib
    url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    return redis_lib.from_url(url, decode_responses=True)


class SemanticCache:
    """
    Semantic cache backed by Redis.

    Usage:
        cache = SemanticCache()
        hit = cache.lookup(query_embedding)
        if hit:
            return hit["answer"], hit["question"]
        # else: call LLM, then:
        cache.store(query_embedding, question, answer)
    """

    def __init__(self, threshold: float = SIMILARITY_THRESHOLD):
        self.threshold = threshold
        self._redis = None

    def _r(self):
        if self._redis is None:
            self._redis = _get_redis()
        return self._redis

    # ── Lookup ────────────────────────────────────────────────────────────────

    def lookup(self, query_embedding: list[float]) -> Optional[dict]:
        """
        Check cache for a semantically similar previous query.
        Returns {"answer": str, "question": str, "score": float} or None.
        """
        t0 = time.time()
        try:
            r = self._r()
            raw = r.get(CACHE_INDEX_KEY)
            if not raw:
                self._record_miss(time.time() - t0)
                return None

            entries = json.loads(raw)
            best_score = 0.0
            best_entry = None

            for entry in entries:
                score = _cosine_similarity(query_embedding, entry["embedding"])
                if score > best_score:
                    best_score = score
                    best_entry = entry

            if best_score >= self.threshold and best_entry:
                self._record_hit(time.time() - t0)
                return {
                    "answer":   best_entry["answer"],
                    "question": best_entry["question"],
                    "score":    round(best_score, 4),
                }

            self._record_miss(time.time() - t0)
            return None

        except Exception:
            return None  # cache failure → fall through to LLM

    # ── Store ─────────────────────────────────────────────────────────────────

    def store(self, query_embedding: list[float], question: str, answer: str) -> None:
        """Store a new (embedding, question, answer) entry in cache."""
        try:
            r = self._r()
            raw = r.get(CACHE_INDEX_KEY)
            entries = json.loads(raw) if raw else []

            entries.append({
                "embedding": query_embedding,
                "question":  question,
                "answer":    answer,
                "ts":        time.time(),
            })

            # Evict oldest entries if over limit
            if len(entries) > MAX_CACHE_ENTRIES:
                entries = entries[-MAX_CACHE_ENTRIES:]

            r.set(CACHE_INDEX_KEY, json.dumps(entries))
        except Exception:
            pass  # cache write failure is non-fatal

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return hit/miss counts and hit rate."""
        try:
            r = self._r()
            raw = r.get(CACHE_STATS_KEY)
            stats = json.loads(raw) if raw else {"hits": 0, "misses": 0, "latencies": []}
            total = stats["hits"] + stats["misses"]
            hit_rate = round(stats["hits"] / total * 100, 1) if total > 0 else 0.0

            latencies = stats.get("latencies", [])
            p50 = round(float(np.percentile(latencies, 50)) * 1000, 1) if latencies else 0
            p95 = round(float(np.percentile(latencies, 95)) * 1000, 1) if latencies else 0

            return {
                "hits":      stats["hits"],
                "misses":    stats["misses"],
                "total":     total,
                "hit_rate":  hit_rate,
                "p50_ms":    p50,
                "p95_ms":    p95,
            }
        except Exception:
            return {"hits": 0, "misses": 0, "total": 0, "hit_rate": 0, "p50_ms": 0, "p95_ms": 0}

    def clear(self) -> None:
        """Wipe the entire cache."""
        try:
            r = self._r()
            r.delete(CACHE_INDEX_KEY)
            r.delete(CACHE_STATS_KEY)
        except Exception:
            pass

    # ── Internal ──────────────────────────────────────────────────────────────

    def _record_hit(self, latency: float):
        self._update_stats("hits", latency)

    def _record_miss(self, latency: float):
        self._update_stats("misses", latency)

    def _update_stats(self, field: str, latency: float):
        try:
            r = self._r()
            raw = r.get(CACHE_STATS_KEY)
            stats = json.loads(raw) if raw else {"hits": 0, "misses": 0, "latencies": []}
            stats[field] = stats.get(field, 0) + 1
            stats.setdefault("latencies", []).append(latency)
            if len(stats["latencies"]) > 10000:
                stats["latencies"] = stats["latencies"][-10000:]
            r.set(CACHE_STATS_KEY, json.dumps(stats))
        except Exception:
            pass
