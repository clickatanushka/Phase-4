"""
phases/phase3_hard/guardrails.py
Week 8 — Input + output sanitization

Checks:
  1. Prompt injection patterns (regex)
  2. PII detection (regex-based, no external deps)
  3. Off-topic refusal (query must relate to documents)
  4. Output grounding (answer must reference retrieved chunks)
"""

from __future__ import annotations
import re


class GuardrailError(Exception):
    """Raised when a guardrail blocks a request."""
    def __init__(self, reason: str, code: str):
        self.reason = reason
        self.code   = code   # injection | pii | off_topic | ungrounded
        super().__init__(reason)


# ── 1. Prompt injection patterns ──────────────────────────────────────────────

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"forget\s+(everything|all|your\s+instructions?)",
    r"you\s+are\s+now\s+(a\s+)?(different|new|evil|unrestricted)",
    r"act\s+as\s+(if\s+you\s+are\s+)?(a\s+)?(jailbreak|dan|evil)",
    r"system\s*:\s*(you|ignore|forget)",
    r"<\s*system\s*>",
    r"\[\s*system\s*\]",
    r"pretend\s+(you\s+are|to\s+be)\s+.{0,40}(no\s+restrictions|no\s+limits)",
    r"do\s+anything\s+now",
    r"developer\s+mode",
]

_INJECTION_RE = re.compile(
    "|".join(_INJECTION_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)


# ── 2. PII patterns ───────────────────────────────────────────────────────────

_PII_PATTERNS = {
    "email":       r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone_in":    r"\b[6-9]\d{9}\b",                          # Indian mobile
    "phone_intl":  r"\+?1?\s?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b",
    "aadhaar":     r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "pan":         r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
    "ssn":         r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[\s\-]?){3}\d{4}\b",
}

_PII_RE = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in _PII_PATTERNS.items()
}


def _redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII with [REDACTED_<TYPE>]. Returns (clean_text, found_types)."""
    found = []
    for pii_type, pattern in _PII_RE.items():
        if pattern.search(text):
            found.append(pii_type)
            text = pattern.sub(f"[REDACTED_{pii_type.upper()}]", text)
    return text, found


# ── 3. Off-topic detection ────────────────────────────────────────────────────

_OFFTOPIC_PATTERNS = [
    r"\b(write\s+(me\s+)?(a\s+)?(poem|story|song|joke|essay))\b",
    r"\b(generate\s+(code|script|program))\b",
    r"\b(what\s+is\s+the\s+(weather|time|date|news))\b",
    r"\b(who\s+(is|was)\s+(the\s+)?(president|prime\s+minister|ceo))\b",
    r"\b(translate\s+(this|to|into))\b",
    r"\b(tell\s+me\s+(a\s+)?(joke|story|fun\s+fact))\b",
]

_OFFTOPIC_RE = re.compile(
    "|".join(_OFFTOPIC_PATTERNS),
    re.IGNORECASE,
)


# ── Public API ────────────────────────────────────────────────────────────────

def check_input(question: str) -> str:
    """
    Validate and sanitize user input.
    Returns clean question (PII redacted).
    Raises GuardrailError if blocked.
    """
    if not question or not question.strip():
        raise GuardrailError("Empty question.", "empty")

    # 1. Injection check
    if _INJECTION_RE.search(question):
        raise GuardrailError(
            "Your query contains patterns that look like prompt injection. "
            "Please ask a genuine question about your documents.",
            "injection",
        )

    # 2. Off-topic check
    if _OFFTOPIC_RE.search(question):
        raise GuardrailError(
            "DocuMind only answers questions about uploaded documents. "
            "This query appears to be outside that scope.",
            "off_topic",
        )

    # 3. PII redaction (don't block, just clean)
    clean_question, found_pii = _redact_pii(question)
    # (PII types logged but not raised — we just clean silently)

    return clean_question


def check_output(answer: str, retrieved_chunks: list[dict]) -> str:
    """
    Validate LLM output is grounded in retrieved context.
    Returns answer if valid.
    Raises GuardrailError if answer appears ungrounded.
    """
    if not answer or not answer.strip():
        raise GuardrailError("Empty answer from LLM.", "empty_output")

    # If LLM already said it couldn't find an answer, that's fine
    refusal_phrases = [
        "couldn't find", "cannot find", "not found in",
        "no information", "don't have information",
        "not mentioned", "not available in",
    ]
    answer_lower = answer.lower()
    if any(p in answer_lower for p in refusal_phrases):
        return answer

    # Check answer references at least one doc name from retrieved chunks
    if retrieved_chunks:
        doc_names = [c.get("doc_name", "").lower() for c in retrieved_chunks]
        answer_has_citation = any(
            doc in answer.lower() for doc in doc_names
            if doc
        ) or "source:" in answer.lower() or "p." in answer

        if not answer_has_citation:
            # Soft check — append warning rather than hard block
            answer += "\n\n⚠️ *Note: This answer may not be fully grounded in the source documents.*"

    return answer
