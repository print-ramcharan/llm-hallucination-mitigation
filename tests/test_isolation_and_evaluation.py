"""Integration and unit tests for caching invalidation, user/session isolation, multi-turn chat, and 3-way evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.evaluation.service import BenchmarkSuiteRequest, run_builtin_benchmark_suite
from src.generation.engine import EngineFactory, OpenAIEngine
from src.indexing.manager import IndexManager, default_index_manager
from src.ingestion.registry import default_registry
from src.ingestion.store import default_store
from src.memory.store import (
    ExternalMemoryStore,
    _normalize_database_url,
    default_memory_store,
)
from src.retrieval.hybrid import HybridRetriever, default_hybrid_retriever

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_workspaces():
    default_store.clear()
    default_index_manager.clear()
    default_memory_store.clear_all()
    default_hybrid_retriever.invalidate_cache()
    yield
    default_store.clear()
    default_index_manager.clear()
    default_memory_store.clear_all()
    default_hybrid_retriever.invalidate_cache()


def test_cache_invalidation_on_document_change(tmp_path: Path) -> None:
    """Verify retrieval cache populates on repeat queries, bypasses when use_cache=False, and invalidates on index mutation."""
    manager = IndexManager(storage_dir=tmp_path / "idx")
    retriever = HybridRetriever(index_manager=manager)

    doc1 = default_registry.parse_bytes(
        content=b"Cache invalidation guarantees fresh retrieval after document changes.",
        filename="doc1.txt",
        file_size_bytes=68,
    )
    manager.index_document(doc1)

    first = retriever.retrieve("cache invalidation fresh retrieval")
    assert first.cache_hit is False

    second = retriever.retrieve("cache invalidation fresh retrieval")
    assert second.cache_hit is True
    stats = retriever.cache_stats()
    assert stats["combined"]["hits"] >= 1
    assert stats["combined"]["hit_rate"] > 0

    # Uncached mode must not report cache hit
    uncached = retriever.retrieve("cache invalidation fresh retrieval", use_cache=False)
    assert uncached.cache_hit is False

    # Mutating index invalidates caches automatically
    doc2 = default_registry.parse_bytes(
        content=b"Newly uploaded policy document about remote work reimbursement.",
        filename="doc2.txt",
        file_size_bytes=64,
    )
    manager.index_document(doc2)
    after_change = retriever.retrieve("cache invalidation fresh retrieval")
    assert after_change.cache_hit is False
    assert retriever.cache_stats()["combined"]["invalidations"] >= 1


def test_user_and_session_document_isolation() -> None:
    """Verify strict isolation across users (X-User-Id) and sessions."""
    # Create sessions for Alice and Bob
    s_alice = client.post(
        "/api/memory/sessions",
        headers={"X-User-Id": "alice"},
        json={"title": "Alice Session"},
    ).json()["session_id"]
    s_bob = client.post(
        "/api/memory/sessions",
        headers={"X-User-Id": "bob"},
        json={"title": "Bob Session"},
    ).json()["session_id"]

    # Alice uploads secret doc scoped to s_alice
    up_alice = client.post(
        "/api/ingest/text",
        headers={"X-User-Id": "alice"},
        json={
            "title": "alice_secret.txt",
            "content": "Project Apollo launch budget is exactly 42 million dollars.",
            "format": "txt",
            "session_id": s_alice,
        },
    )
    assert up_alice.status_code == 201
    alice_doc_id = up_alice.json()["document"]["id"]

    # Bob cannot see Alice's document or session
    bob_docs = client.get("/api/ingest/documents", headers={"X-User-Id": "bob"}).json()
    assert len(bob_docs) == 0
    assert client.get(f"/api/ingest/documents/{alice_doc_id}", headers={"X-User-Id": "bob"}).status_code == 404
    assert client.get(f"/api/memory/sessions/{s_alice}", headers={"X-User-Id": "bob"}).status_code == 404

    # Bob's retrieval cannot retrieve Alice's document
    bob_ret = client.post(
        "/api/retrieval/hybrid",
        headers={"X-User-Id": "bob"},
        json={"query": "Project Apollo launch budget"},
    )
    assert bob_ret.status_code == 200
    assert bob_ret.json()["total_candidates"] == 0

    # Alice's second session with its own document isolates retrieval to its session documents
    s_alice_2 = client.post(
        "/api/memory/sessions",
        headers={"X-User-Id": "alice"},
        json={"title": "Alice Second Session"},
    ).json()["session_id"]
    client.post(
        "/api/ingest/text",
        headers={"X-User-Id": "alice"},
        json={
            "title": "alice_notes.txt",
            "content": "Quarterly onboarding schedule covers safety training.",
            "format": "txt",
            "session_id": s_alice_2,
        },
    )
    chat_res = client.post(
        "/api/generate/chat",
        headers={"X-User-Id": "alice"},
        json={
            "query": "What is the Project Apollo launch budget?",
            "session_id": s_alice_2,
            "provider": "offline",
            "max_token_budget": 800,
        },
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    # s_alice_2 only has onboarding doc attached, so Apollo budget must not leak from s_alice
    assert "42 million" not in chat_data["grounded"]["answer"]
    assert chat_data["total_context_tokens"] <= 800

    # Ensure Bob's session still accessible to Bob
    assert client.get(f"/api/memory/sessions/{s_bob}", headers={"X-User-Id": "bob"}).status_code == 200


def test_memory_faiss_persistence_and_postgres_url_normalization(tmp_path: Path) -> None:
    """Verify ExternalMemoryStore builds FAISS memory.faiss and normalizes PostgreSQL URLs."""
    assert _normalize_database_url("postgres://u:p@host:5432/db").startswith("postgresql+psycopg://")
    assert _normalize_database_url("postgresql://u:p@host:5432/db").startswith("postgresql+psycopg://")

    store = ExternalMemoryStore(storage_dir=tmp_path / "mem")
    from src.memory.models import EpisodicMemoryItem, Session

    store.save_session(Session(session_id="s1", user_id="u1", title="T"))
    store.save_memory_item(
        EpisodicMemoryItem(
            memory_id="m1",
            session_id="s1",
            user_id="u1",
            turn_index=0,
            query="What is the vector store?",
            answer="FAISS IndexFlatIP stores memory embeddings.",
            verified_facts=["FAISS IndexFlatIP stores memory embeddings."],
        )
    )
    assert (tmp_path / "mem" / "memory.faiss").exists()

    reloaded = ExternalMemoryStore(storage_dir=tmp_path / "mem")
    items, scores = reloaded.search_memories("FAISS memory embeddings", session_id="s1", user_id="u1", min_similarity=0.05)
    assert len(items) == 1
    assert items[0].memory_id == "m1"
    assert scores[0] > 0


def test_openai_engine_and_providers_endpoint() -> None:
    """Verify OpenAI engine configuration and /api/generate/providers listing."""
    engine = EngineFactory.create_engine("openai", model_name="gpt-4o")
    assert isinstance(engine, OpenAIEngine)
    assert engine.base_url == "https://api.openai.com/v1"
    assert engine.model_name == "openai/gpt-4o"

    resp = client.get("/api/generate/providers")
    assert resp.status_code == 200
    ids = {p["id"] for p in resp.json()}
    assert {"openai", "gemini", "groq", "offline", "fallback"}.issubset(ids)


def test_three_way_benchmark_suite_and_cache_bypass() -> None:
    """Verify 3-way evaluation across turns/context lengths computes all 7 metrics with caching disabled."""
    report = run_builtin_benchmark_suite(
        BenchmarkSuiteRequest(provider="offline", max_token_budget=1200, disable_cache=True)
    )
    primary = report["primary_comparison"]
    methods = {row["method"] for row in primary}
    assert methods == {
        "Full-Context LLM (No Retrieval)",
        "Traditional Dense RAG",
        "Hybrid + Rerank + External Memory",
    }
    for row in primary:
        assert row["answer_correctness"] is not None
        assert row["context_precision"] is not None
        assert row["context_recall"] is not None
        assert row["faithfulness_score"] is not None
        assert row["attribution_score"] is not None
        assert row["mean_input_tokens"] is not None
        assert row["median_end_to_end_latency_ms"] is not None
        assert row["cache_hit_rate"] == 0.0

    assert report["cache_telemetry"]["caching_disabled_during_eval"] is True
    assert report["cache_telemetry"]["invalidation_verified"] is True
    assert len(report["by_turn"]) == 18  # 6 turns x 3 approaches

    # Verify HTTP endpoint works end-to-end
    api_resp = client.post(
        "/api/evaluation/benchmark-suite",
        json={"provider": "offline", "max_token_budget": 1000, "disable_cache": True},
    )
    assert api_resp.status_code == 200
    assert len(api_resp.json()["primary_comparison"]) == 3
