"""
ContextIQ — EvalOps Suite using RAGAS

Evaluates the full retrieval + LLM pipeline against a known fixture document.
No personal information is used anywhere in this file.

Metrics evaluated:
  - Faithfulness       : answer is grounded in retrieved context
  - Answer Relevancy   : answer addresses the question
  - Context Precision  : retrieved chunks are relevant
  - Context Recall     : retrieval found the needed information

Usage (from project root):
    venv/bin/python eval/ragas_eval.py

Pass thresholds (all metrics must exceed these to be considered passing):
    PASS_THRESHOLD = 0.60
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from langchain_ollama import ChatOllama, OllamaEmbeddings

from backend.agent.graph import AgentState, build_graph
from backend.ingestion.parser import ingest_file
from backend.retrieval.reranker import rerank
from backend.retrieval.vector_store import VectorStore

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

FIXTURE_DOC = Path(__file__).parent / "fixtures" / "sample_doc.txt"
PASS_THRESHOLD = 0.60
LLM_MODEL = "llama3.2"

# Eval questions are based on the content of eval/fixtures/sample_doc.txt.
# They contain no personal information.
EVAL_SAMPLES = [
    {
        "question": "What is ContextIQ?",
        "ground_truth": (
            "ContextIQ is an enterprise document intelligence platform that enables teams "
            "to query large document repositories using natural language."
        ),
    },
    {
        "question": "What file formats does ContextIQ support?",
        "ground_truth": "PDF, DOCX, TXT, Markdown (MD), CSV, XLSX, and PPTX.",
    },
    {
        "question": "What vector database does ContextIQ use?",
        "ground_truth": "ChromaDB, a local persistent vector database backed by SQLite.",
    },
    {
        "question": "What language model does ContextIQ use by default?",
        "ground_truth": "The llama3.2 model via Ollama for fully local inference.",
    },
    {
        "question": "What is multi-query expansion?",
        "ground_truth": (
            "ContextIQ expands each user query into up to three alternative phrasings "
            "before searching to improve retrieval recall."
        ),
    },
    {
        "question": "What RAGAS metrics are used for evaluation?",
        "ground_truth": (
            "Faithfulness, Answer Relevancy, Context Precision, and Context Recall. "
            "Target scores are above 0.6 for all four metrics."
        ),
    },
]


# ------------------------------------------------------------------
# Pipeline runner
# ------------------------------------------------------------------


def run_pipeline(question: str, store: VectorStore, graph) -> tuple[str, list[str]]:
    initial_state: AgentState = {
        "query": question,
        "condensed_query": question,
        "expanded_queries": [question],
        "history": [],
        "candidates": [],
        "reranked": [],
        "confident": False,
        "answer": "",
        "citations": [],
        "context": "",
    }
    result = graph.invoke(initial_state)

    candidates = store.hybrid_search(question, top_k=15)
    reranked = rerank(question, candidates, top_k=5)
    contexts = [chunk.text for chunk, _ in reranked]

    return result["answer"], contexts


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main() -> int:
    print("=== ContextIQ EvalOps ===\n")

    # Ensure fixture document exists
    if not FIXTURE_DOC.exists():
        print(f"ERROR: Fixture document not found at {FIXTURE_DOC}")
        print("       Run from the project root directory.")
        return 1

    print(f"Loading / building index from fixture: {FIXTURE_DOC.name}")
    store = VectorStore()

    # Ingest fixture if not already indexed (or force fresh for consistent eval)
    fixture_chunks = ingest_file(FIXTURE_DOC)
    store.build(fixture_chunks)
    print(f"  → {len(fixture_chunks)} chunks indexed\n")

    print("Loading LLM (llama3.2 via Ollama)…")
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    graph = build_graph(store, llm)

    print(f"Running {len(EVAL_SAMPLES)} eval samples…\n")

    questions, answers, contexts, ground_truths = [], [], [], []

    for i, sample in enumerate(EVAL_SAMPLES):
        print(f"[{i + 1}/{len(EVAL_SAMPLES)}] {sample['question']}")
        answer, ctx = run_pipeline(sample["question"], store, graph)
        short = answer[:120] + ("…" if len(answer) > 120 else "")
        print(f"  → {short}\n")

        questions.append(sample["question"])
        answers.append(answer)
        contexts.append(ctx if ctx else ["No context retrieved."])
        ground_truths.append(sample["ground_truth"])

    # Build RAGAS dataset using ragas 0.4.x API
    try:
        from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
        from ragas.metrics.collections import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from ragas import evaluate as ragas_evaluate

        samples = [
            SingleTurnSample(
                user_input=q,
                response=a,
                retrieved_contexts=ctx,
                reference=gt,
            )
            for q, a, ctx, gt in zip(questions, answers, contexts, ground_truths)
        ]
        dataset = EvaluationDataset(samples=samples)

        print("Running RAGAS evaluation (may take a minute)…\n")
        ollama_llm = ChatOllama(model=LLM_MODEL, temperature=0)
        ollama_emb = OllamaEmbeddings(model=LLM_MODEL)

        results = ragas_evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=ollama_llm,
            embeddings=ollama_emb,
            raise_exceptions=False,
        )

    except Exception as e:
        # Fallback to legacy datasets.Dataset API (ragas < 0.4)
        print(f"[warn] New API failed ({e}), trying legacy API…\n")
        from ragas import evaluate as ragas_evaluate  # noqa: F811
        from ragas.metrics.collections import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )

        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })
        ollama_llm = ChatOllama(model=LLM_MODEL, temperature=0)
        ollama_emb = OllamaEmbeddings(model=LLM_MODEL)
        results = ragas_evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=ollama_llm,
            embeddings=ollama_emb,
        )

    # Print results
    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    print("=" * 52)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 52)

    scores_df = results.to_pandas()
    scores: dict[str, float] = {}
    for col in metric_cols:
        if col in scores_df.columns:
            val = float(scores_df[col].mean())
            scores[col] = val
            status = "PASS" if val >= PASS_THRESHOLD else "FAIL"
            print(f"  {col:<28} {val:.4f}  [{status}]")

    print("=" * 52)

    passing = all(v >= PASS_THRESHOLD for v in scores.values())
    overall = "ALL METRICS PASSED" if passing else "SOME METRICS BELOW THRESHOLD"
    print(f"\n  Overall: {overall}")
    print(f"  Pass threshold: {PASS_THRESHOLD}\n")

    # Save results
    output_path = Path(__file__).parent / "results.json"
    output_path.write_text(json.dumps({
        "scores": scores,
        "threshold": PASS_THRESHOLD,
        "passed": passing,
    }, indent=2))
    print(f"Results saved to {output_path.relative_to(Path(__file__).parent.parent)}")

    return 0 if passing else 1


if __name__ == "__main__":
    sys.exit(main())
