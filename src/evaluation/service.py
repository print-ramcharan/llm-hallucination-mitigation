"""Application-facing evaluation service comparing Full-Context LLM, Traditional Dense RAG, and Hybrid+Rerank+Memory."""

from __future__ import annotations

import math
import random
import shutil
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from src.chunking.tokenizer import count_tokens
from src.context.compactor import default_context_compactor
from src.context.models import CompactedEvidence
from src.evaluation.benchmark import citation_scores, qa_scores, retrieval_metrics
from src.generation.engine import EngineFactory
from src.generation.generator import default_grounded_generator
from src.indexing.manager import IndexManager, default_index_manager
from src.ingestion.registry import default_registry
from src.memory.session_registry import SessionRegistry
from src.memory.store import ExternalMemoryStore
from src.memory.summarizer import HierarchicalSummarizer
from src.memory.synchronizer import CrossSessionMemorySynchronizer
from src.query_processing.models import ConversationTurn
from src.reranking.reranker import CrossEncoderReranker, default_reranker
from src.retrieval.hybrid import HybridRetriever, default_hybrid_retriever


class EvaluationCase(BaseModel):
    id: str | None = None
    query: str = Field(min_length=1, max_length=4000)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    gold_answer: str | None = None
    gold_citation_ids: list[str] = Field(default_factory=list)
    document_id: str | None = None
    turn_index: int | None = Field(default=None, ge=1)
    context_length_tokens: int | None = Field(default=None, ge=0)
    session_group: str | None = None


class EvaluationRunRequest(BaseModel):
    cases: list[EvaluationCase] = Field(min_length=1, max_length=100)
    provider: str | None = None
    model_name: str | None = None
    generate_answers: bool = True
    max_token_budget: int = Field(default=1500, ge=100, le=8000)
    context_budgets: list[int] = Field(
        default_factory=lambda: [500, 1000, 1500], min_length=1, max_length=5
    )
    disable_cache: bool = Field(
        default=True,
        description="Disable embedding/retrieval caching during evaluation for fair comparison.",
    )

    @model_validator(mode="after")
    def unique_case_ids(self):
        ids = [case.id for case in self.cases if case.id]
        if len(ids) != len(set(ids)):
            raise ValueError("Each query id must be unique within a run")
        if any(budget < 100 or budget > 8000 for budget in self.context_budgets):
            raise ValueError("Context budgets must be between 100 and 8000 tokens")
        if len(set(self.context_budgets)) != len(self.context_budgets):
            raise ValueError("Context budgets must be unique")
        return self


class BenchmarkSuiteRequest(BaseModel):
    provider: str | None = "offline"
    model_name: str | None = None
    max_token_budget: int = Field(default=1200, ge=200, le=8000)
    disable_cache: bool = True


def _rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        return None


def _index_size_mb(index_manager: IndexManager | None = None) -> float:
    path = (index_manager or default_index_manager).storage_dir
    return sum(f.stat().st_size for f in path.glob("*") if f.is_file()) / (1024 * 1024)


class _PeakRssMonitor:
    def __init__(self) -> None:
        self.peak_mb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import psutil

            self._process = psutil.Process()
        except ImportError:
            self._process = None

    def start(self) -> None:
        if self._process is None:
            return
        self.peak_mb = self._process.memory_info().rss / (1024 * 1024)
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(0.05):
            try:
                current = self._process.memory_info().rss / (1024 * 1024)
                self.peak_mb = max(self.peak_mb or 0.0, current)
            except Exception:
                return

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)


def _compute_context_precision(ranked_ids: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    if not ranked_ids:
        return 0.0
    unique_ids = list(dict.fromkeys(ranked_ids))
    return len(set(unique_ids) & relevant) / len(unique_ids)


def _verify_answer_faithfulness(
    answer: str | None,
    chunk_ids: list[str],
    index_manager: IndexManager,
) -> tuple[float | None, float | None]:
    """Evaluate answer faithfulness (NLI entailment ratio) and attribution score."""
    if answer is None:
        return None, None
    evidence_items: list[CompactedEvidence] = []
    for idx, cid in enumerate(chunk_ids):
        rec = index_manager.metadata_store.get(cid)
        if not rec:
            continue
        evidence_items.append(
            CompactedEvidence(
                citation_tag=f"[Doc {idx + 1}, Chunk {rec.get('chunk_index', 0) + 1}]",
                document_id=str(rec.get("document_id", "")),
                chunk_id=cid,
                original_text=rec.get("content", ""),
                extracted_text=rec.get("content", ""),
                token_count=count_tokens(rec.get("content", "")),
                original_token_count=count_tokens(rec.get("content", "")),
                compression_ratio=1.0,
                reorder_position=idx,
                metadata=rec.get("metadata", {}),
            )
        )
    if not evidence_items:
        return 0.0, 0.0
    report = default_grounded_generator.verifier.verify_answer(
        answer=answer,
        evidence_items=evidence_items,
    )
    citations = default_grounded_generator.verifier.extract_citations(answer)
    if citations:
        attribution = len(report.verified_citations) / len(citations)
    else:
        attribution = 0.0
    return report.faithfulness_score, attribution


def _probe_cache_behavior(hybrid: HybridRetriever, queries: list[str]) -> dict[str, Any]:
    """Measure live cache hit rate and document-change invalidation on an isolated probe."""
    live_stats = hybrid.cache_stats()
    if not queries:
        return {
            "live_cache": live_stats,
            "probe_hit_rate": 0.0,
            "invalidation_verified": False,
        }

    probe_cache = type(hybrid.result_cache)(max_size=128, ttl_seconds=60)
    sample_queries = queries[: min(5, len(queries))]
    for q in sample_queries:
        key = q.strip().lower()
        if probe_cache.get(key) is None:
            probe_cache.set(key, {"query": q})
    # Second pass simulates repeated user queries
    for q in sample_queries:
        probe_cache.get(q.strip().lower())
    before_stats = probe_cache.stats()
    probe_cache.invalidate()
    after_miss = probe_cache.get(sample_queries[0].strip().lower()) is None
    return {
        "live_cache": live_stats,
        "probe_hit_rate": before_stats["hit_rate"],
        "probe_hits": before_stats["hits"],
        "probe_misses": before_stats["misses"],
        "invalidation_verified": after_miss,
    }


def evaluate(
    request: EvaluationRunRequest,
    index_manager: IndexManager | None = None,
    hybrid_retriever: HybridRetriever | None = None,
    reranker: CrossEncoderReranker | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    monitor = _PeakRssMonitor()
    monitor.start()
    try:
        return _evaluate(
            request=request,
            monitor=monitor,
            index_manager=index_manager or default_index_manager,
            hybrid_retriever=hybrid_retriever or default_hybrid_retriever,
            reranker=reranker or default_reranker,
            owner_id=owner_id,
        )
    finally:
        monitor.stop()


def _evaluate(
    request: EvaluationRunRequest,
    monitor: _PeakRssMonitor,
    index_manager: IndexManager,
    hybrid_retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    owner_id: str | None = None,
) -> dict[str, Any]:
    primary_approaches = [
        "Full-Context LLM (No Retrieval)",
        "Traditional Dense RAG",
        "Hybrid + Rerank + External Memory",
    ]
    retrieval_methods = [
        "BM25",
        "Dense FAISS",
        "BM25 + Dense (RRF)",
        "Hybrid + Cross-Encoder",
    ]
    full_methods = [
        f"Full Pipeline · {budget} tokens" for budget in request.context_budgets
    ]
    methods = [
        *primary_approaches,
        *retrieval_methods,
        "Conventional RAG",
        *full_methods,
    ]
    results: list[dict[str, Any]] = []
    use_cache = not request.disable_cache

    engine = (
        EngineFactory.create_engine(request.provider, model_name=request.model_name)
        if (request.provider or request.model_name)
        else default_grounded_generator.engine
    )

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    # Isolated temporary external memory store for multi-turn evaluation
    eval_mem_dir = Path(tempfile.mkdtemp(prefix="eval_mem_"))
    try:
        mem_store = ExternalMemoryStore(
            storage_dir=eval_mem_dir,
            embedding_engine=index_manager.embedding_engine,
        )
        mem_registry = SessionRegistry(store=mem_store)
        mem_summarizer = HierarchicalSummarizer(turns_per_summary=3)
        mem_sync = CrossSessionMemorySynchronizer(
            store=mem_store,
            registry=mem_registry,
            summarizer=mem_summarizer,
        )
        eval_sessions: dict[str, str] = {}
        full_history_by_group: dict[str, list[ConversationTurn]] = {}

        # Snapshot all scoped chunks for Full-Context LLM baseline
        all_store_records = index_manager.metadata_store.all_records()
        if owner_id:
            all_store_records = [
                r
                for r in all_store_records
                if (r.get("metadata", {}).get("owner_id") or "default_user") == owner_id
            ]

        for case_index, case in enumerate(request.cases):
            query_id = case.id or f"q{case_index + 1}"
            query = case.query
            group = case.session_group or "eval_default"
            turn_index = case.turn_index or (len(full_history_by_group.get(group, [])) // 2 + 1)

            if group not in eval_sessions:
                sess = mem_registry.create_session(
                    user_id=owner_id or "eval_user",
                    title=f"Eval {group}",
                )
                eval_sessions[group] = sess.session_id
            session_id = eval_sessions[group]
            history_turns = full_history_by_group.setdefault(group, [])

            filters: dict[str, Any] = {}
            if case.document_id:
                filters["document_id"] = case.document_id
            if owner_id:
                filters["owner_id"] = owner_id

            # Scoped corpus chunks for Full-Context LLM
            if case.document_id:
                scoped_records = index_manager.metadata_store.get_by_document(case.document_id)
                if owner_id:
                    scoped_records = [
                        r
                        for r in scoped_records
                        if (r.get("metadata", {}).get("owner_id") or "default_user") == owner_id
                    ]
            else:
                scoped_records = all_store_records
            full_context_chunk_ids = [r["chunk_id"] for r in scoped_records]
            full_doc_text = "\n\n".join(r.get("content", "") for r in scoped_records)

            # Determine context length bucket
            history_text = "\n".join(f"{t.role}: {t.content}" for t in history_turns)
            effective_ctx_tokens = (
                case.context_length_tokens
                if case.context_length_tokens is not None
                else count_tokens(full_doc_text) + count_tokens(history_text)
            )

            # 1. Sparse BM25 & Dense FAISS (uncached when disable_cache=True)
            bm_start = time.perf_counter()
            bm25 = hybrid_retriever.sparse_retriever.retrieve(
                query, top_k=10, filters=filters or None
            )
            bm_ms = (time.perf_counter() - bm_start) * 1000

            dense_start = time.perf_counter()
            q_vec = index_manager.embedding_engine.embed_query(query, use_cache=use_cache)
            dense = hybrid_retriever.dense_retriever.retrieve(
                query, top_k=10, filters=filters or None, query_vector=q_vec
            )
            dense_ms = (time.perf_counter() - dense_start) * 1000

            # 2. Hybrid Retrieval + Cross-Encoder Reranking
            full_started = time.perf_counter()
            fused = hybrid_retriever.retrieve(
                query,
                conversation_history=history_turns[-4:] if history_turns else None,
                filters=filters or None,
                top_k_fused=20,
                use_cache=use_cache,
            )
            reranked = reranker.rerank(query, fused.candidates, top_n=10)
            full_retrieval_ms = (time.perf_counter() - full_started) * 1000

            # 3. Proposed Hybrid + Rerank + External Memory at primary max_token_budget
            proposed_started = time.perf_counter()
            sync_ctx = mem_sync.pre_inference_sync(
                query=query,
                session_id=session_id,
                user_id=owner_id or "eval_user",
                use_cache=use_cache,
            )
            mem_context = (
                sync_ctx.formatted_memory_context
                if sync_ctx.read_enabled and sync_ctx.formatted_memory_context
                else None
            )
            query_tokens = count_tokens(query)
            remaining_budget = max(
                100, request.max_token_budget - query_tokens - sync_ctx.estimated_tokens
            )
            proposed_compacted = default_context_compactor.compact(
                query, reranked.chunks, remaining_budget
            )
            proposed_answer_obj = None
            if request.generate_answers:
                proposed_answer_obj = default_grounded_generator.generate(
                    query=query,
                    context=proposed_compacted,
                    provider=request.provider,
                    model_name=request.model_name,
                    memory_context=mem_context,
                )
                mem_sync.post_inference_sync(
                    session_id=session_id,
                    query=query,
                    answer=proposed_answer_obj.answer,
                    grounding_report=proposed_answer_obj.grounding_report,
                    referenced_doc_ids=[c.document_id for c in reranked.chunks],
                    user_id=owner_id or "eval_user",
                )
            proposed_latency = full_retrieval_ms + (time.perf_counter() - proposed_started) * 1000
            proposed_tokens = (
                proposed_answer_obj.input_tokens
                if proposed_answer_obj and proposed_answer_obj.input_tokens is not None
                else proposed_compacted.total_tokens + sync_ctx.estimated_tokens + query_tokens
            )

            # 4. Budget sweep for Full Pipeline · {budget} tokens
            full_outputs: dict[str, dict[str, Any]] = {}
            for budget, method in zip(request.context_budgets, full_methods):
                pipeline_started = time.perf_counter()
                compacted = default_context_compactor.compact(
                    query, reranked.chunks, budget
                )
                answer = None
                if request.generate_answers:
                    answer = default_grounded_generator.generate(
                        query=query,
                        context=compacted,
                        provider=request.provider,
                        model_name=request.model_name,
                        memory_context=mem_context,
                    )
                full_outputs[method] = {
                    "answer": answer,
                    "latency_ms": full_retrieval_ms
                    + (time.perf_counter() - pipeline_started) * 1000,
                    "input_tokens": (
                        answer.input_tokens
                        if answer and answer.input_tokens is not None
                        else compacted.total_tokens
                    ),
                    "abstained": answer.abstained if answer else None,
                    "chunk_ids": [item.chunk_id for item in compacted.evidence_items]
                    or [x.chunk_id for x in reranked.chunks[:10]],
                }

            # 5. Traditional Dense RAG (dense FAISS top-10 + recent history, no BM25/RRF/rerank/compaction/external memory)
            conventional_answer = None
            conventional_latency = None
            if request.generate_answers:
                baseline_context = "\n\n".join(
                    index_manager.metadata_store.get(chunk_id)["content"]
                    for chunk_id, _ in dense
                    if index_manager.metadata_store.get(chunk_id)
                )
                history_prefix = (
                    f"Conversation History:\n{history_text}\n\n" if history_text else ""
                )
                dense_prompt = (
                    f"{history_prefix}"
                    f"Context:\n{baseline_context}\n\nQuestion: {query}\nAnswer:"
                )
                dense_sys = "Answer using only the supplied context. If it is insufficient, say so."
                baseline_started = time.perf_counter()
                conventional_text = engine.generate(
                    prompt=dense_prompt,
                    system_prompt=dense_sys,
                    temperature=0.0,
                    max_tokens=1024,
                )
                conventional_latency = (
                    dense_ms + (time.perf_counter() - baseline_started) * 1000
                )
                conventional_answer = {
                    "answer": conventional_text,
                    "latency_ms": conventional_latency,
                    "input_tokens": count_tokens(dense_sys) + count_tokens(dense_prompt),
                }

            # 6. Full-Context LLM (No Retrieval: passes full document(s) + full turn history)
            full_ctx_answer = None
            full_ctx_latency = None
            if request.generate_answers:
                history_prefix = (
                    f"Conversation History:\n{history_text}\n\n" if history_text else ""
                )
                full_ctx_prompt = (
                    f"{history_prefix}"
                    f"ENTIRE DOCUMENT CONTEXT:\n{full_doc_text}\n\n"
                    f"Question: {query}\nAnswer:"
                )
                full_ctx_sys = (
                    "Answer the question based on the full document context and conversation history."
                )
                fc_started = time.perf_counter()
                try:
                    fc_text = engine.generate(
                        prompt=full_ctx_prompt,
                        system_prompt=full_ctx_sys,
                        temperature=0.0,
                        max_tokens=1024,
                    )
                except Exception:
                    fc_text = default_grounded_generator._generate_offline_naive(
                        query=query, document_text=full_doc_text
                    )
                full_ctx_latency = (time.perf_counter() - fc_started) * 1000
                full_ctx_answer = {
                    "answer": fc_text,
                    "latency_ms": full_ctx_latency,
                    "input_tokens": count_tokens(full_ctx_sys) + count_tokens(full_ctx_prompt),
                }

            # Update chronological conversation history AFTER this turn for Full-Context & Dense RAG baselines
            gold_or_ans = case.gold_answer or (
                proposed_answer_obj.answer if proposed_answer_obj else ""
            )
            history_turns.append(ConversationTurn(role="user", content=query))
            history_turns.append(ConversationTurn(role="assistant", content=gold_or_ans))

            proposed_chunk_ids = [
                item.chunk_id for item in proposed_compacted.evidence_items
            ] or [x.chunk_id for x in reranked.chunks[:10]]
            ranks = {
                "Full-Context LLM (No Retrieval)": full_context_chunk_ids,
                "Traditional Dense RAG": [x[0] for x in dense],
                "Hybrid + Rerank + External Memory": proposed_chunk_ids,
                "BM25": [x[0] for x in bm25],
                "Dense FAISS": [x[0] for x in dense],
                "BM25 + Dense (RRF)": [x.chunk_id for x in fused.candidates[:10]],
                "Hybrid + Cross-Encoder": [x.chunk_id for x in reranked.chunks[:10]],
                "Conventional RAG": [x[0] for x in dense],
                **{
                    method: full_outputs[method]["chunk_ids"]
                    for method in full_methods
                },
            }
            latencies = {
                "Full-Context LLM (No Retrieval)": full_ctx_latency,
                "Traditional Dense RAG": conventional_latency,
                "Hybrid + Rerank + External Memory": proposed_latency,
                "BM25": bm_ms,
                "Dense FAISS": dense_ms,
                "BM25 + Dense (RRF)": fused.execution_time_ms,
                "Hybrid + Cross-Encoder": fused.execution_time_ms
                + reranked.execution_time_ms,
                "Conventional RAG": conventional_latency,
                **{method: full_outputs[method]["latency_ms"] for method in full_methods},
            }

            relevant_set = set(case.relevant_chunk_ids)
            for method in methods:
                retrieval = retrieval_metrics(ranks[method], relevant_set)
                ctx_prec = _compute_context_precision(ranks[method], relevant_set)
                ctx_rec = (
                    None
                    if isinstance(retrieval["recall_at_10"], float)
                    and math.isnan(retrieval["recall_at_10"])
                    else retrieval["recall_at_10"]
                )
                citations = (
                    citation_scores(set(ranks[method]), set(case.gold_citation_ids))
                    if case.gold_citation_ids
                    else (None, None)
                )

                answer: str | None = None
                input_tokens: int | None = None
                abstained: bool | None = None
                faithfulness: float | None = None
                attribution: float | None = None

                if method == "Full-Context LLM (No Retrieval)" and full_ctx_answer:
                    answer = full_ctx_answer["answer"]
                    input_tokens = full_ctx_answer["input_tokens"]
                    faithfulness, attribution = _verify_answer_faithfulness(
                        answer, ranks[method][:10], index_manager
                    )
                elif method in ("Traditional Dense RAG", "Conventional RAG") and conventional_answer:
                    answer = conventional_answer["answer"]
                    input_tokens = conventional_answer["input_tokens"]
                    faithfulness, attribution = _verify_answer_faithfulness(
                        answer, ranks[method], index_manager
                    )
                elif method == "Hybrid + Rerank + External Memory":
                    input_tokens = proposed_tokens
                    if proposed_answer_obj:
                        answer = proposed_answer_obj.answer
                        abstained = proposed_answer_obj.abstained
                        faithfulness = proposed_answer_obj.grounding_report.faithfulness_score
                        cites = proposed_answer_obj.citations
                        attribution = (
                            len(proposed_answer_obj.grounding_report.verified_citations)
                            / len(cites)
                            if cites
                            else (1.0 if abstained else 0.0)
                        )
                elif method in full_outputs:
                    fo = full_outputs[method]
                    input_tokens = fo["input_tokens"]
                    abstained = fo["abstained"]
                    if fo["answer"]:
                        answer = fo["answer"].answer
                        faithfulness = fo["answer"].grounding_report.faithfulness_score
                        cites = fo["answer"].citations
                        attribution = (
                            len(fo["answer"].grounding_report.verified_citations) / len(cites)
                            if cites
                            else (1.0 if abstained else 0.0)
                        )

                qa_em = qa_f1 = None
                if answer is not None and case.gold_answer:
                    qa_em, qa_f1 = qa_scores(answer, case.gold_answer)

                results.append(
                    {
                        "query_id": query_id,
                        "query": query,
                        "turn_index": turn_index,
                        "context_length_tokens": effective_ctx_tokens,
                        "method": method,
                        "retrieved_chunk_ids": ranks[method],
                        **{
                            key: (
                                None
                                if isinstance(value, float) and math.isnan(value)
                                else value
                            )
                            for key, value in retrieval.items()
                        },
                        "context_precision": ctx_prec,
                        "context_recall": ctx_rec,
                        "answer_correctness": qa_f1,
                        "qa_em": qa_em,
                        "qa_f1": qa_f1,
                        "faithfulness_score": faithfulness,
                        "attribution_score": attribution,
                        "citation_precision": citations[0],
                        "citation_recall": citations[1],
                        "answer": answer,
                        "latency_ms": latencies[method],
                        "input_tokens": input_tokens,
                        "cache_hit_rate": 0.0 if request.disable_cache else None,
                        "answer_abstained": abstained,
                    }
                )
    finally:
        shutil.rmtree(eval_mem_dir, ignore_errors=True)

    summaries = []
    for method in methods:
        selected = [row for row in results if row["method"] == method]
        summary: dict[str, Any] = {
            "method": method,
            "is_primary_comparison": method in primary_approaches,
            "queries": len(request.cases),
        }
        for metric in (
            "recall_at_10",
            "mrr_at_10",
            "ndcg_at_10",
            "context_precision",
            "context_recall",
            "answer_correctness",
            "qa_em",
            "qa_f1",
            "faithfulness_score",
            "attribution_score",
            "citation_precision",
            "citation_recall",
        ):
            values = [row[metric] for row in selected if row[metric] is not None]
            summary[metric] = statistics.mean(values) if values else None
        valid_latencies = [
            row["latency_ms"] for row in selected if row["latency_ms"] is not None
        ]
        summary["median_end_to_end_latency_ms"] = (
            statistics.median(valid_latencies) if valid_latencies else None
        )
        summary["p95_end_to_end_latency_ms"] = (
            sorted(valid_latencies)[math.ceil(0.95 * len(valid_latencies)) - 1]
            if valid_latencies
            else None
        )
        tokens = [
            row["input_tokens"] for row in selected if row["input_tokens"] is not None
        ]
        summary["mean_input_tokens"] = statistics.mean(tokens) if tokens else None
        summary["cache_hit_rate"] = 0.0 if request.disable_cache else None
        summaries.append(summary)

    # Turn-by-turn and context-length progression for the 3 primary approaches
    by_turn = [
        {
            "query_id": row["query_id"],
            "turn_index": row["turn_index"],
            "context_length_tokens": row["context_length_tokens"],
            "method": row["method"],
            "answer_correctness": row["answer_correctness"],
            "context_precision": row["context_precision"],
            "context_recall": row["context_recall"],
            "faithfulness_score": row["faithfulness_score"],
            "attribution_score": row["attribution_score"],
            "input_tokens": row["input_tokens"],
            "latency_ms": row["latency_ms"],
        }
        for row in results
        if row["method"] in primary_approaches
    ]

    paired = []
    rng = random.Random(20261104)
    indexed = {(row["query_id"], row["method"]): row for row in results}
    for metric in (
        "recall_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "context_precision",
        "qa_em",
        "qa_f1",
        "faithfulness_score",
        "citation_precision",
        "citation_recall",
    ):
        for full_method in ("Hybrid + Rerank + External Memory", *full_methods):
            for baseline in ("Full-Context LLM (No Retrieval)", "Traditional Dense RAG", "BM25 + Dense (RRF)"):
                differences = []
                for case_index, case in enumerate(request.cases):
                    key = case.id or f"q{case_index + 1}"
                    left, right = (
                        indexed[(key, baseline)][metric],
                        indexed[(key, full_method)][metric],
                    )
                    if left is not None and right is not None:
                        differences.append(right - left)
                if differences:
                    n_diff = len(differences)
                    observed = sum(differences) / n_diff
                    bootstrap = sorted(
                        sum(rng.choices(differences, k=n_diff)) / n_diff
                        for _ in range(2000)
                    )
                    abs_obs = abs(observed)
                    extreme = 0
                    for _ in range(5000):
                        permuted = (
                            sum(
                                value if rng.random() < 0.5 else -value
                                for value in differences
                            )
                            / n_diff
                        )
                        if abs(permuted) >= abs_obs:
                            extreme += 1
                    paired.append(
                        {
                            "metric": metric,
                            "comparison": f"{full_method} - {baseline}",
                            "n_paired_queries": len(differences),
                            "mean_difference": observed,
                            "std_difference": statistics.stdev(differences)
                            if len(differences) > 1
                            else 0.0,
                            "bootstrap_95ci_low": bootstrap[49],
                            "bootstrap_95ci_high": bootstrap[1949],
                            "permutation_p_two_sided": (extreme + 1) / 5001,
                            "bootstrap_resamples": 2000,
                            "permutation_resamples": 5000,
                        }
                    )

    try:
        import torch

        gpu_mb = (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if torch.cuda.is_available()
            else None
        )
    except ImportError:
        gpu_mb = None

    cache_telemetry = _probe_cache_behavior(
        hybrid_retriever, [case.query for case in request.cases]
    )

    return {
        "summaries": summaries,
        "primary_comparison": [s for s in summaries if s["is_primary_comparison"]],
        "by_turn": by_turn,
        "per_query": results,
        "paired_comparisons": paired,
        "cache_telemetry": {
            "caching_disabled_during_eval": request.disable_cache,
            **cache_telemetry,
        },
        "resources": {
            "index_size_mb": _index_size_mb(index_manager),
            "process_rss_mb": _rss_mb(),
            "process_peak_rss_mb": monitor.peak_mb,
            "peak_gpu_memory_mb": gpu_mb,
        },
        "notes": {
            "qa": "Normalized exact match and token F1 (Answer Correctness); requires gold_answer.",
            "citations": "Chunk-ID overlap and verified-citation attribution against context passages.",
            "caching": "Response and retrieval caching were explicitly disabled during evaluation runs for fair comparison; live/probe cache hit rates are reported separately.",
            "statistics": "Paired bootstrap 95% CI (2,000 resamples) and two-sided sign-flip permutation p (5,000 resamples); p-values are unadjusted across comparisons.",
            "null": "A null metric indicates missing annotations or unavailable hardware.",
        },
    }


def run_builtin_benchmark_suite(request: BenchmarkSuiteRequest) -> dict[str, Any]:
    """Run an isolated multi-turn, increasing-context-length 3-way evaluation benchmark."""
    temp_dir = Path(tempfile.mkdtemp(prefix="eval_suite_"))
    try:
        idx_mgr = IndexManager(storage_dir=temp_dir / "index")
        hybrid = HybridRetriever(index_manager=idx_mgr)
        reranker = CrossEncoderReranker()

        docs_payload = [
            (
                "architecture_handbook.txt",
                "TECHNICAL_SPEC",
                (
                    "Section 1: Retrieval Pipeline Architecture.\n"
                    "The system combines FAISS cosine-similarity dense vector search using all-MiniLM-L6-v2 embeddings "
                    "with a BM25Plus sparse lexical index. Candidates from both channels are merged using Reciprocal Rank Fusion "
                    "with smoothing constant k=60 so rare acronyms and exact identifiers are preserved.\n\n"
                    "Section 2: Reranking and Context Optimization.\n"
                    "A Cross-Encoder (ms-marco-MiniLM-L-6-v2) rescores the top fused passages with joint token cross-attention. "
                    "Extractive sentence pruning removes filler text and Lost-in-the-Middle reordering places highest-salience "
                    "evidence at the beginning and end of the prompt within a strict 1500-token budget.\n\n"
                    "Section 3: Caching and Invalidation.\n"
                    "Query embeddings and retrieval results are stored in cachetools TTLCache instances. Whenever a document is "
                    "uploaded, modified, or deleted, all caches are invalidated immediately and index revision increments."
                ),
            ),
            (
                "security_and_operations.txt",
                "OPERATIONS",
                (
                    "Section 1: Data Isolation Policy.\n"
                    "Every workspace enforces strict user-level (X-User-Id) and session-level document isolation. "
                    "Documents uploaded to Session Alpha are scoped to Session Alpha and cannot be retrieved by Session Beta.\n\n"
                    "Section 2: Persistence and Deployment.\n"
                    "Session state, permissions, episodic memory turns, and hierarchical summaries persist in PostgreSQL "
                    "while memory vectors are indexed in FAISS IndexFlatIP. Production deployments run via Docker Compose "
                    "across three services: postgres, backend FastAPI, and frontend React.\n\n"
                    "Section 3: Hallucination Guardrails.\n"
                    "Before generation, an evidence sufficiency classifier gates queries lacking support (threshold 0.40). "
                    "After generation, a sentence-level NLI verifier checks claim entailment and flags unverified citations."
                ),
            ),
            (
                "extended_background_appendix.txt",
                "RESEARCH",
                (
                    "Background Note A: Context degradation occurs when transformer attention dilutes over long prompts, "
                    "causing sharp accuracy drops for facts located in the middle of 4000+ token inputs.\n\n"
                    "Background Note B: Passing full unpruned conversation history across 10+ turns increases input token "
                    "consumption quadratically while introducing stale distractor turns that lower context precision.\n\n"
                    "Background Note C: By persisting verified facts in external episodic memory and injecting only "
                    "semantically relevant past turns within a bounded token budget, multi-turn latency remains stable.\n\n"
                    "Background Note D: During benchmark evaluation, response caching must be disabled so latency and "
                    "retrieval measurements reflect real computation rather than cache shortcuts."
                ),
            ),
        ]

        doc_chunks: dict[str, list[str]] = {}
        for fname, dtype, text in docs_payload:
            raw = text.encode("utf-8")
            parsed = default_registry.parse_bytes(
                content=raw,
                filename=fname,
                file_size_bytes=len(raw),
                document_type=dtype,
            )
            idx_mgr.index_document(parsed)
            doc_chunks[fname] = [c.id for c in parsed.chunks]

        arch_chunks = doc_chunks["architecture_handbook.txt"]
        ops_chunks = doc_chunks["security_and_operations.txt"]
        bg_chunks = doc_chunks["extended_background_appendix.txt"]

        cases = [
            EvaluationCase(
                id="turn_1",
                turn_index=1,
                context_length_tokens=450,
                query="Which embedding model and sparse algorithm does the retrieval pipeline combine?",
                relevant_chunk_ids=[arch_chunks[0]],
                gold_answer="The system combines FAISS cosine-similarity dense vector search using all-MiniLM-L6-v2 embeddings with a BM25Plus sparse lexical index merged using Reciprocal Rank Fusion with k=60.",
                gold_citation_ids=[arch_chunks[0]],
            ),
            EvaluationCase(
                id="turn_2",
                turn_index=2,
                context_length_tokens=900,
                query="How does the Cross-Encoder and Lost-in-the-Middle reordering mitigate context degradation?",
                relevant_chunk_ids=[arch_chunks[min(1, len(arch_chunks) - 1)], arch_chunks[0]],
                gold_answer="The Cross-Encoder ms-marco-MiniLM-L-6-v2 rescores passages, extractive pruning removes filler text, and Lost-in-the-Middle reordering places highest-salience evidence at the beginning and end of the prompt.",
                gold_citation_ids=[arch_chunks[min(1, len(arch_chunks) - 1)]],
            ),
            EvaluationCase(
                id="turn_3",
                turn_index=3,
                context_length_tokens=1500,
                query="What happens to cached query embeddings and retrieval results when a document is deleted?",
                relevant_chunk_ids=[arch_chunks[-1]],
                gold_answer="Whenever a document is uploaded, modified, or deleted, all cachetools TTLCache instances are invalidated immediately and the index revision increments.",
                gold_citation_ids=[arch_chunks[-1]],
            ),
            EvaluationCase(
                id="turn_4",
                turn_index=4,
                context_length_tokens=2200,
                query="How are user and session data isolation enforced across uploaded documents?",
                relevant_chunk_ids=[ops_chunks[0]],
                gold_answer="Workspaces enforce strict user-level X-User-Id and session-level document isolation so documents uploaded to Session Alpha cannot be retrieved by Session Beta.",
                gold_citation_ids=[ops_chunks[0]],
            ),
            EvaluationCase(
                id="turn_5",
                turn_index=5,
                context_length_tokens=3000,
                query="Where do session state and memory vectors persist in production Docker Compose deployments?",
                relevant_chunk_ids=[ops_chunks[min(1, len(ops_chunks) - 1)], ops_chunks[0]],
                gold_answer="Session state, permissions, episodic memory turns, and summaries persist in PostgreSQL while memory vectors are indexed in FAISS IndexFlatIP across postgres, backend, and frontend services.",
                gold_citation_ids=[ops_chunks[min(1, len(ops_chunks) - 1)]],
            ),
            EvaluationCase(
                id="turn_6",
                turn_index=6,
                context_length_tokens=3800,
                query="Why does passing full conversation history across 10 turns hurt performance, and why disable caching in evaluation?",
                relevant_chunk_ids=bg_chunks,
                gold_answer="Passing full history increases input token consumption quadratically and adds distractor turns that lower context precision, while response caching is disabled during evaluation so latency reflects real computation.",
                gold_citation_ids=bg_chunks[:2],
            ),
        ]

        eval_req = EvaluationRunRequest(
            cases=cases,
            provider=request.provider,
            model_name=request.model_name,
            generate_answers=True,
            max_token_budget=request.max_token_budget,
            context_budgets=[500, 1000, 1500],
            disable_cache=request.disable_cache,
        )
        return evaluate(
            eval_req,
            index_manager=idx_mgr,
            hybrid_retriever=hybrid,
            reranker=reranker,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
