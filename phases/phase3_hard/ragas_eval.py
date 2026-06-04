"""
phases/phase3_hard/ragas_eval.py
Week 11 — RAGAS automated evaluation

Scores a labeled Q&A test set using RAGAS metrics:
  - faithfulness:       is the answer grounded in the context?
  - answer_relevancy:   does the answer address the question?
  - context_precision:  are retrieved chunks relevant?
  - context_recall:     does context cover the ground truth?

Usage:
    from phases.phase3_hard.ragas_eval import run_ragas_evaluation

    test_set = [
        {
            "question":       "What is the refund policy?",
            "ground_truth":   "Refunds are processed within 7 days.",
            "answer":         <LLM answer>,
            "contexts":       [<chunk texts>],
        },
        ...
    ]
    report = run_ragas_evaluation(test_set)
    # saves CSV + prints summary

Note: Requires 'ragas' package.
Install: pip install ragas
"""

from __future__ import annotations
import json
import os
import csv
from pathlib import Path
from datetime import datetime


REPORT_DIR = Path("data/eval")


def _check_ragas():
    try:
        import ragas  # noqa
        return True
    except ImportError:
        return False


def run_ragas_evaluation(
    test_set: list[dict],
    report_name: str | None = None,
) -> dict:
    """
    Run RAGAS evaluation on a labeled Q&A test set.

    Each item in test_set must have:
        question:     str
        ground_truth: str
        answer:       str  (from your RAG system)
        contexts:     list[str]  (retrieved chunk texts)

    Returns summary dict with mean scores.
    Saves CSV report to data/eval/.
    """
    if not _check_ragas():
        return {
            "error": "ragas not installed. Run: pip install ragas",
            "scores": {},
        }

    if not test_set:
        return {"error": "Empty test set", "scores": {}}

    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset

        # Build HuggingFace Dataset format RAGAS expects
        data = {
            "question":     [item["question"]     for item in test_set],
            "answer":       [item["answer"]        for item in test_set],
            "contexts":     [item["contexts"]      for item in test_set],
            "ground_truth": [item["ground_truth"]  for item in test_set],
        }
        dataset = Dataset.from_dict(data)

        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
        )

        scores = result.to_pandas()

        # Save CSV
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = report_name or f"ragas_report_{ts}"
        csv_path = REPORT_DIR / f"{name}.csv"
        scores.to_csv(csv_path, index=False)

        # Summary
        summary = {
            "faithfulness":      round(float(scores["faithfulness"].mean()), 3),
            "answer_relevancy":  round(float(scores["answer_relevancy"].mean()), 3),
            "context_precision": round(float(scores["context_precision"].mean()), 3),
            "context_recall":    round(float(scores["context_recall"].mean()), 3),
            "n_questions":       len(test_set),
            "report_path":       str(csv_path),
        }

        # Also save JSON summary
        json_path = REPORT_DIR / f"{name}_summary.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n── RAGAS Evaluation Report ──")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        print(f"\nFull report: {csv_path}\n")

        return {"scores": summary, "report_path": str(csv_path)}

    except Exception as e:
        return {"error": str(e), "scores": {}}


def load_test_set_from_json(path: str) -> list[dict]:
    """
    Load a labeled test set from a JSON file.

    Expected format:
    [
        {
            "question": "...",
            "ground_truth": "...",
        },
        ...
    ]
    The 'answer' and 'contexts' fields are added by running your RAG pipeline.
    """
    with open(path) as f:
        return json.load(f)


def build_test_set_from_pipeline(
    questions_and_truths: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """
    Run your RAG pipeline on each question to populate 'answer' and 'contexts'.
    questions_and_truths: list of {"question": str, "ground_truth": str}
    """
    from core.pipeline import query_document

    test_set = []
    for item in questions_and_truths:
        try:
            result = query_document(
                question=item["question"],
                top_k=top_k,
                stream=False,
            )
            test_set.append({
                "question":     item["question"],
                "ground_truth": item["ground_truth"],
                "answer":       result.answer,
                "contexts":     [c["text"] for c in result.sources],
            })
        except Exception as e:
            print(f"Skipped '{item['question']}': {e}")

    return test_set
