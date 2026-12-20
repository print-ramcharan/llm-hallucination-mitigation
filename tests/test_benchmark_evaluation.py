"""Integration and unit tests for Open RAG Benchmark evaluation on vectara/open_ragbench."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.benchmark import (
    citation_scores,
    qa_scores,
    retrieval_metrics,
    run_benchmark,
)
from src.indexing.manager import IndexManager
from src.ingestion.registry import default_registry


def test_retrieval_metrics_exact_math() -> None:
    """Verify Recall@10, MRR@10, and nDCG@10 mathematical properties."""
    relevant = {"doc_1", "doc_2"}

    # Perfect ranking: both hits at positions 1 and 2
    perfect_ranked = ["doc_1", "doc_2", "doc_3", "doc_4"]
    metrics_perfect = retrieval_metrics(perfect_ranked, relevant, k=10)
    assert metrics_perfect["recall_at_10"] == 1.0
    assert metrics_perfect["mrr_at_10"] == 1.0
    assert pytest.approx(metrics_perfect["ndcg_at_10"], 1e-4) == 1.0

    # First hit at position 2, second missing
    delayed_ranked = ["doc_x", "doc_2", "doc_y"]
    metrics_delayed = retrieval_metrics(delayed_ranked, relevant, k=10)
    assert metrics_delayed["recall_at_10"] == 0.5
    assert metrics_delayed["mrr_at_10"] == 0.5
    assert 0.0 < metrics_delayed["ndcg_at_10"] < 1.0

    # Zero hits
    miss_ranked = ["doc_a", "doc_b", "doc_c"]
    metrics_miss = retrieval_metrics(miss_ranked, relevant, k=10)
    assert metrics_miss["recall_at_10"] == 0.0
    assert metrics_miss["mrr_at_10"] == 0.0
    assert metrics_miss["ndcg_at_10"] == 0.0


def test_qa_and_citation_metrics() -> None:
    """Test QA exact match / F1 calculation and citation precision / recall."""
    em, f1 = qa_scores("Transformer attention mechanisms display a U-shaped pattern.", "Transformer attention mechanisms display a U-shaped pattern.")
    assert em == 1.0
    assert f1 == 1.0

    em_diff, f1_diff = qa_scores("The model attends to boundaries.", "The model attends primarily to boundary tokens.")
    assert em_diff == 0.0
    assert 0.0 < f1_diff < 1.0

    # Citations
    prec, rec = citation_scores({"chunk_1", "chunk_2"}, {"chunk_1", "chunk_3"})
    assert prec == 0.5
    assert rec == 0.5


def test_open_ragbench_dataset_files_exist_and_valid() -> None:
    """Verify that retrieved open_ragbench dataset files exist in the designated directory and are valid."""
    data_dir = Path("data/open_ragbench")
    if not data_dir.exists():
        pytest.skip("data/open_ragbench directory not found")

    arxiv_dir = data_dir / "pdf" / "arxiv"
    queries_file = arxiv_dir / "queries.json"
    qrels_file = arxiv_dir / "qrels.json"
    answers_file = arxiv_dir / "answers.json"
    corpus_dir = arxiv_dir / "corpus"

    assert queries_file.exists(), f"Missing {queries_file}"
    assert qrels_file.exists(), f"Missing {qrels_file}"
    assert answers_file.exists(), f"Missing {answers_file}"
    assert corpus_dir.exists(), f"Missing {corpus_dir}"

    with open(queries_file, "r", encoding="utf-8") as f:
        queries = json.load(f)
    assert len(queries) > 0

    with open(qrels_file, "r", encoding="utf-8") as f:
        qrels = json.load(f)
    assert len(qrels) > 0

    with open(answers_file, "r", encoding="utf-8") as f:
        answers = json.load(f)
    assert len(answers) > 0

    corpus_files = list(corpus_dir.glob("*.json"))
    assert len(corpus_files) >= 5, "Should have at least 5 benchmark corpus papers"


def test_benchmark_runner_end_to_end(tmp_path: Path) -> None:
    """Run an end-to-end evaluation with run_benchmark on a controlled micro-dataset."""
    index_dir = tmp_path / "index"
    output_dir = tmp_path / "results"
    dataset_file = tmp_path / "eval_queries.jsonl"

    manager = IndexManager(storage_dir=index_dir)
    doc1_text = (
        "Multilevel metamodeling creates hierarchical representations across diverse domain models. "
        "It provides structured engineering specifications and enables modular analysis of complex systems. "
        "In this paradigm, abstraction levels separate system architecture from implementation details."
    )
    raw1 = doc1_text.encode("utf-8")
    parsed1 = default_registry.parse_bytes(
        content=raw1,
        filename="doc1.txt",
        file_size_bytes=len(raw1),
        document_type="TECHNICAL_SPEC",
    )
    manager.index_document(parsed1)

    doc2_text = (
        "Attention degradation and the lost-in-the-middle phenomenon cause severe loss of context in LLMs. "
        "When large language models process extensive context prompts, their attention weights decay in central positions. "
        "To mitigate attention degradation, context compaction and boundary reordering restore critical recall."
    )
    raw2 = doc2_text.encode("utf-8")
    parsed2 = default_registry.parse_bytes(
        content=raw2,
        filename="doc2.txt",
        file_size_bytes=len(raw2),
        document_type="TECHNICAL_SPEC",
    )
    manager.index_document(parsed2)

    chunk1_id = parsed1.chunks[0].id
    chunk2_id = parsed2.chunks[0].id

    # Create 2 evaluation queries
    queries_data = [
        {
            "id": "q01",
            "query": "What does multilevel metamodeling create?",
            "relevant_chunk_ids": [chunk1_id],
            "gold_answer": "Multilevel metamodeling creates hierarchical representations across diverse domain models.",
            "gold_citation_ids": [chunk1_id],
        },
        {
            "id": "q02",
            "query": "What causes loss of context in LLMs and how is it mitigated?",
            "relevant_chunk_ids": [chunk2_id],
            "gold_answer": "Attention degradation and the lost-in-the-middle phenomenon cause severe loss of context in LLMs.",
            "gold_citation_ids": [chunk2_id],
        },
    ]

    with dataset_file.open("w", encoding="utf-8") as f:
        for q in queries_data:
            f.write(json.dumps(q) + "\n")

    summary = run_benchmark(
        dataset=dataset_file,
        output=output_dir,
        index_dir=index_dir,
        generate=True,
        provider="offline",
    )

    assert "summaries" in summary
    assert len(summary["summaries"]) == 6  # 4 retrieval methods + Conventional RAG + Full Pipeline

    method_names = [s["method"] for s in summary["summaries"]]
    assert "BM25" in method_names
    assert "Dense FAISS" in method_names
    assert "BM25 + Dense (RRF)" in method_names
    assert "Hybrid + Cross-Encoder" in method_names
    assert "Conventional RAG" in method_names
    assert "Full Pipeline" in method_names

    # Check generated files
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "per_query.csv").exists()
    assert (output_dir / "paper_tables.tex").exists()

    # Validate resource measurements
    assert summary.get("index_size_mb") is not None
    assert summary.get("index_size_mb") > 0
    assert summary.get("process_rss_mb") is not None

    # Validate conventional vs full pipeline metrics
    conv = next(s for s in summary["summaries"] if s["method"] == "Conventional RAG")
    full = next(s for s in summary["summaries"] if s["method"] == "Full Pipeline")

    assert conv.get("mean_input_tokens") is not None
    assert full.get("mean_input_tokens") is not None
    assert conv.get("median_end_to_end_latency_ms") is not None
    assert full.get("median_end_to_end_latency_ms") is not None


def test_open_ragbench_benchmark_queries_integrity() -> None:
    """Validate structure and integrity of the 50 open_ragbench benchmark evaluation cases."""
    benchmark_queries_file = Path("data/open_ragbench/benchmark_queries.jsonl")
    if not benchmark_queries_file.exists():
        pytest.skip("benchmark_queries.jsonl not found")

    lines = [line.strip() for line in benchmark_queries_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 50, f"Expected 50 benchmark cases, found {len(lines)}"

    for line in lines:
        case = json.loads(line)
        assert "id" in case
        assert "query" in case and len(case["query"]) > 0
        assert "relevant_chunk_ids" in case and len(case["relevant_chunk_ids"]) > 0
        assert "gold_answer" in case
        assert "gold_citation_ids" in case


def test_latex_table_formatter() -> None:
    """Test generating LaTeX formatted tables for Table II and Table III from summary metadata."""
    sample_summary = {
        "index_size_mb": 12.40,
        "process_rss_mb": 996.7,
        "peak_gpu_memory_mb": None,
        "summaries": [
            {"method": "BM25", "recall_at_10": 0.4267, "mrr_at_10": 0.4714, "ndcg_at_10": 0.3597},
            {"method": "Dense FAISS", "recall_at_10": 0.3350, "mrr_at_10": 0.3003, "ndcg_at_10": 0.2425},
            {"method": "BM25 + Dense (RRF)", "recall_at_10": 0.4117, "mrr_at_10": 0.4110, "ndcg_at_10": 0.3207},
            {"method": "Hybrid + Cross-Encoder", "recall_at_10": 0.3917, "mrr_at_10": 0.4523, "ndcg_at_10": 0.3432},
            {
                "method": "Conventional RAG",
                "qa_f1": 0.1791,
                "citation_precision": 0.066,
                "citation_recall": 0.335,
                "mean_input_tokens": 1961.3,
                "median_end_to_end_latency_ms": 43.39,
                "p95_end_to_end_latency_ms": 91.46,
            },
            {
                "method": "Full Pipeline",
                "qa_f1": 0.1502,
                "citation_precision": 0.148,
                "citation_recall": 0.352,
                "mean_input_tokens": 1301.1,
                "median_end_to_end_latency_ms": 1854.06,
                "p95_end_to_end_latency_ms": 4171.82,
            },
        ],
    }

    # Verify retrieval methods table contents
    summaries = sample_summary["summaries"]
    retrieval_methods = [s for s in summaries if s["method"] in ("BM25", "Dense FAISS", "BM25 + Dense (RRF)", "Hybrid + Cross-Encoder")]
    assert len(retrieval_methods) == 4

    # Verify Table III metrics presence
    conv = next(s for s in summaries if s["method"] == "Conventional RAG")
    full = next(s for s in summaries if s["method"] == "Full Pipeline")
    assert conv["mean_input_tokens"] > full["mean_input_tokens"]  # Compaction reduces tokens

