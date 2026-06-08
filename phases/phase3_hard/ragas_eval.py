"""
phases/phase3_hard/ragas_eval.py
Week 11 — RAGAS automated evaluation
"""

from __future__ import annotations
import json, os, asyncio
from pathlib import Path
from datetime import datetime

REPORT_DIR = Path("data/eval")


def run_ragas_evaluation(test_set: list[dict], report_name: str | None = None) -> dict:
    if not test_set:
        return {"error": "Empty test set", "scores": {}}

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from datasets import Dataset, Sequence, Value, Features
        import ragas.validation as rv

        # Monkey-patch ragas validation to accept our Sequence type
        original_validate = rv.validate_column_dtypes
        def _patched_validate(ds):
            pass  # skip dtype validation — we know our data is correct
        rv.validate_column_dtypes = _patched_validate

        llm = LangchainLLMWrapper(ChatOpenAI(
            model="gpt-4o-mini",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        ))
        emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        ))
        for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
            metric.llm = llm
            if hasattr(metric, "embeddings"):
                metric.embeddings = emb

        features = Features({
            "question":     Value("string"),
            "answer":       Value("string"),
            "contexts":     Sequence(Value("string")),
            "ground_truth": Value("string"),
        })

        dataset = Dataset.from_dict({
            "question":     [i["question"] for i in test_set],
            "answer":       [i["answer"] for i in test_set],
            "contexts":     [
                list(i["contexts"]) if isinstance(i["contexts"], (list, tuple))
                else [str(i["contexts"])]
                for i in test_set
            ],
            "ground_truth": [i["ground_truth"] for i in test_set],
        }, features=features)

        # Fix event loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                raise RuntimeError
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        scores = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        ).to_pandas()

        # Restore original validation
        rv.validate_column_dtypes = original_validate

        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        name     = report_name or f"ragas_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        csv_path = REPORT_DIR / f"{name}.csv"
        scores.to_csv(csv_path, index=False)

        summary = {
            "faithfulness":      round(float(scores["faithfulness"].mean()), 3),
            "answer_relevancy":  round(float(scores["answer_relevancy"].mean()), 3),
            "context_precision": round(float(scores["context_precision"].mean()), 3),
            "context_recall":    round(float(scores["context_recall"].mean()), 3),
            "n_questions":       len(test_set),
            "report_path":       str(csv_path),
        }
        (REPORT_DIR / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
        return {"scores": summary, "report_path": str(csv_path)}

    except Exception as e:
        import traceback
        return {"error": f"{e}\n{traceback.format_exc()}", "scores": {}}


def build_test_set_from_pipeline(questions_and_truths: list[dict], top_k: int = 5) -> list[dict]:
    from core.pipeline import query_document
    test_set = []
    for item in questions_and_truths:
        try:
            result = query_document(question=item["question"], top_k=top_k, stream=False)
            test_set.append({
                "question":     item["question"],
                "ground_truth": item["ground_truth"],
                "answer":       result.answer,
                "contexts":     [c["text"] for c in result.sources],
            })
        except Exception as e:
            print(f"Skipped '{item['question']}': {e}")
    return test_set


def load_test_set_from_json(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)