"""Regression tests for bugs and inconsistencies fixed during repository audit."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app
from src.context.compactor import ContextCompactor
from src.context.models import CompactedEvidence
from src.generation.engine import AnthropicEngine, FallbackInferenceEngine
from src.generation.sufficiency import EvidenceSufficiencyClassifier
from src.indexing.bm25_index import BM25Index
from src.indexing.manager import default_index_manager
from src.ingestion.html import HtmlParser
from src.ingestion.models import DocumentChunk
from src.ingestion.registry import default_registry
from src.ingestion.store import default_store
from src.memory.models import EpisodicMemoryItem, Session
from src.memory.store import ExternalMemoryStore, default_memory_store
from src.query_processing.models import ConversationTurn
from src.query_processing.rewriter import QueryRewriter
from src.reranking.models import RerankedChunk
from src.retrieval.filters import matches_metadata_filters
from src.retrieval.hybrid import default_hybrid_retriever

client = TestClient(app)


def test_retrieval_owner_id_cannot_be_spoofed():
    default_store.clear()
    default_index_manager.clear()
    default_memory_store.clear_all()
    default_hybrid_retriever.invalidate_cache()
    try:
        res = client.post(
            "/api/ingest/text",
            headers={"X-User-Id": "alice"},
            json={
                "title": "alice_only.txt",
                "content": "Top secret launch code is Zephyr-99.",
                "format": "txt",
            },
        )
        assert res.status_code == 201

        # Bob attempts to spoof filters.owner_id="alice" across retrieval/rerank/context routes
        for path in (
            "/api/retrieval/hybrid",
            "/api/rerank/pipeline",
            "/api/context/pipeline",
        ):
            r = client.post(
                path,
                headers={"X-User-Id": "bob"},
                json={
                    "query": "Zephyr-99 launch code",
                    "filters": {"owner_id": "alice"},
                },
            )
            assert r.status_code == 200
            if path == "/api/retrieval/hybrid":
                assert r.json()["total_candidates"] == 0
            elif path == "/api/rerank/pipeline":
                assert r.json()["retained_count"] == 0
            else:
                assert len(r.json()["evidence_items"]) == 0
    finally:
        default_store.clear()
        default_index_manager.clear()
        default_memory_store.clear_all()
        default_hybrid_retriever.invalidate_cache()


def test_bm25_doc_id_filter_does_not_leak_and_handles_reserved_words(tmp_path: Path):
    bm25 = BM25Index(storage_dir=tmp_path)
    chunks = [
        DocumentChunk(id="c1", document_id="doc_a", content="Alpha project guidelines."),
        DocumentChunk(id="c2", document_id="doc_b", content="Secret beta OR NOT AND rocket."),
    ]
    bm25.add_chunks(chunks)

    # Term absent from doc_a must NOT leak doc_b even when FTS5 returns empty
    assert bm25.search("rocket", top_k=5, doc_id="doc_a") == []
    # Reserved FTS5 keywords must not crash or trigger syntax errors
    res = bm25.search("beta OR NOT AND rocket", top_k=5, doc_id="doc_b")
    assert len(res) == 1
    assert res[0][0] == "c2"


def test_empty_document_type_does_not_match_type_filter():
    record = {
        "chunk_id": "c1",
        "document_id": "d1",
        "content": "Some content",
        "metadata": {"document_type": "", "file_type": ""},
    }
    assert matches_metadata_filters(record, {"document_type": "HR_POLICY"}) is False
    assert matches_metadata_filters({"chunk_id": "c2", "document_id": "d2", "content": "x", "metadata": {"document_type": "HR_POLICY"}}, {"document_type": "HR_POLICY"}) is True


def test_compactor_applies_budget_before_u_shaped_reordering():
    chunks = [
        RerankedChunk(
            chunk_id=f"c{i}",
            document_id=f"d{i}",
            chunk_index=0,
            content=f"Evidence item {i} discussing budget ordering policy details thoroughly.",
            rerank_score=1.0 - (i * 0.1),
            raw_score=5.0 - i,
            rerank_position=i,
        )
        for i in range(1, 6)
    ]
    # Tight budget admitting ~3 chunks: must keep top-3 (c1, c2, c3), NOT drop c2!
    compactor = ContextCompactor()
    res = compactor.compact(
        query="budget ordering policy",
        chunks=chunks,
        max_token_budget=85,
        enable_sentence_pruning=False,
        enable_deduplication=False,
        enable_lost_in_middle_reordering=True,
    )
    admitted_ids = [item.chunk_id for item in res.evidence_items]
    assert "c1" in admitted_ids
    assert "c2" in admitted_ids
    assert len(admitted_ids) < 5
    # Verify U-shape when 3 items fit: c1 first, c3 middle, c2 last
    if len(admitted_ids) == 3:
        assert admitted_ids == ["c1", "c3", "c2"]


def test_sufficiency_proper_suffix_stripping_no_false_match():
    ev = CompactedEvidence(
        citation_tag="[Doc 1, Chunk 1]",
        document_id="d1",
        chunk_id="c1",
        original_text="The account team completed the classic program schedule yesterday.",
        extracted_text="The account team completed the classic program schedule yesterday.",
        token_count=10,
        original_token_count=10,
        compression_ratio=1.0,
        reorder_position=1,
        metadata={},
    )
    classifier = EvidenceSufficiencyClassifier(default_threshold=0.40)
    # Previously "access".rstrip("s").rstrip("es") -> "acc" matched "account"!
    assessment = classifier.assess_sufficiency(
        query="What is the access process?",
        evidence_items=[ev],
    )
    assert "access" not in assessment.matched_aspects
    assert "process" not in assessment.matched_aspects


def test_rewriter_single_pass_pronoun_substitution():
    rewriter = QueryRewriter()
    history = [
        ConversationTurn(role="user", content="Explain this policy"),
    ]
    rewritten = rewriter.rewrite("How does it work?", history)
    # Must NOT recursively substitute "this" inside the substituted subject
    assert rewritten == "How does the Explain this policy work?"


def test_post_inference_sync_preserves_facts_and_citations():
    default_memory_store.clear_all()
    try:
        sess = client.post(
            "/api/memory/sessions", json={"title": "Facts Test"}
        ).json()
        sid = sess["session_id"]
        res = client.post(
            "/api/memory/sync/post",
            json={
                "session_id": sid,
                "query": "What is Python?",
                "answer": "Python is a versatile language.",
                "verified_facts": ["Explicit verified fact A."],
                "citations": ["[Doc 1, Chunk 2]"],
            },
        )
        assert res.status_code == 201
        data = res.json()
        assert data["verified_facts"] == ["Explicit verified fact A."]
        assert data["citations"] == ["[Doc 1, Chunk 2]"]
    finally:
        default_memory_store.clear_all()


def test_memory_store_turn_count_on_upsert_and_delete(tmp_path: Path):
    store = ExternalMemoryStore(storage_dir=tmp_path)
    store.save_session(Session(session_id="s1", user_id="u1", title="T"))
    item = EpisodicMemoryItem(
        memory_id="m1",
        session_id="s1",
        user_id="u1",
        turn_index=0,
        query="Q",
        answer="A",
    )
    store.save_memory_item(item)
    assert store.get_session("s1").turn_count == 1
    # Re-saving same memory_id must NOT double-count
    store.save_memory_item(item.model_copy(update={"answer": "Updated A"}))
    assert store.get_session("s1").turn_count == 1
    # Deleting must decrement
    assert store.delete_memory_item("m1") is True
    assert store.get_session("s1").turn_count == 0


def test_fallback_engine_supports_openai_and_anthropic_configured_check(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_ORDER", "openai,gemini,groq,openrouter")
    fb = FallbackInferenceEngine()
    names = [e.name for e in fb.engines]
    assert names[0] == "OpenAI"
    assert {"Gemini", "Groq", "OpenAI", "OpenRouter"}.issubset(set(names))

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert not AnthropicEngine(api_key="").is_configured()
    assert AnthropicEngine(api_key="sk-test").is_configured()


def test_parser_registry_md_precedence_and_html_no_duplicate_nested():
    md_doc = default_registry.parse_bytes(
        content=b"# Title\n\nBody text.",
        filename="notes.md",
        mime_type="text/plain",
    )
    assert md_doc.metadata.file_type.value == "md"

    html = b"<html><body><ul><li><p>Unique item sentence here.</p></li></ul></body></html>"
    html_doc = HtmlParser().parse_bytes(content=html, filename="page.html")
    assert html_doc.content.count("Unique item sentence here.") == 1
