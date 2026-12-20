"""FastAPI REST routes for Module 6: Grounded LLM Inference & Anti-Hallucination Guardrails."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from fastapi import APIRouter, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.chunking.tokenizer import count_tokens
from src.context.compactor import default_context_compactor
from src.context.models import CompactedEvidence
from src.generation.engine import EngineFactory
from src.generation.generator import default_grounded_generator
from src.generation.models import (
    ComparisonResponse,
    GenerationRequest,
    GenerationResponse,
    GroundingReport,
    NaiveGenerationResponse,
)
from src.memory.models import EpisodicMemoryItem, Session
from src.memory.session_registry import default_session_registry
from src.query_processing.models import ConversationTurn
from src.reranking.reranker import default_reranker
from src.retrieval.hybrid import default_hybrid_retriever

router = APIRouter(prefix="/api/generate", tags=["Grounded Generation & Guardrails"])
logger = logging.getLogger("uvicorn.error")


def _resolve_user(x_user_id: str | None) -> str:
    return (x_user_id or "default_user").strip() or "default_user"


def _validate_session(session_id: str, owner_id: str = "default_user") -> Session:
    session = default_session_registry.get_session(session_id)
    if session is None or session.user_id != owner_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session with ID '{session_id}' not found.",
        )
    return session


def _scoped_filters(
    explicit_filters: dict[str, Any] | None,
    owner_id: str,
    session: Session | None,
) -> dict[str, Any]:
    """Enforce user-level and session-level document isolation on retrieval filters."""
    scoped = dict(explicit_filters or {})
    scoped["owner_id"] = owner_id
    if (
        session is not None
        and session.active_document_ids
        and "document_id" not in scoped
        and "doc_id" not in scoped
    ):
        scoped["document_id"] = list(session.active_document_ids)
    return scoped


def _load_scoped_document_text(
    filters: dict[str, Any] | None,
    owner_id: str,
    session: Session | None,
) -> str:
    """Load raw document text strictly scoped to the user and session."""
    from src.ingestion.store import default_store

    target_doc = (filters or {}).get("document_id") or (filters or {}).get("doc_id")
    if isinstance(target_doc, str) and target_doc:
        doc = default_store.get(target_doc, owner_id=owner_id)
        if doc and doc.content:
            return doc.content
        return ""
    if isinstance(target_doc, list) and target_doc:
        parts = []
        for doc_id in target_doc:
            doc = default_store.get(str(doc_id), owner_id=owner_id)
            if doc and doc.content:
                parts.append(doc.content)
        return "\n\n".join(parts)

    if session is not None and session.active_document_ids:
        parts = []
        for doc_id in session.active_document_ids:
            doc = default_store.get(doc_id, owner_id=owner_id)
            if doc and doc.content:
                parts.append(doc.content)
        if parts:
            return "\n\n".join(parts)

    all_docs = default_store.list_all_documents(owner_id=owner_id)
    return "\n\n".join(d.content for d in all_docs if d.content)


class FullQAPipelineRequest(BaseModel):
    """Payload executing the complete end-to-end question answering pipeline:

    Query -> Hybrid Retrieval -> Cross-Encoder Rerank -> Context Compaction -> Grounded Generation / Abstention.
    """

    query: str = Field(..., description="User search query string.")
    conversation_history: list[ConversationTurn] | None = Field(
        default=None,
        description="Optional prior interactive conversational turns.",
    )
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional structured metadata filters.",
    )
    top_k_fused: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Candidate pool size to retrieve from Module 3 hybrid retrieval.",
    )
    rerank_threshold: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Cutoff threshold for Module 4 cross-encoder reranking.",
    )
    rerank_top_n: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Maximum candidates retained after Module 4 reranking.",
    )
    adaptive_pruning: bool = Field(
        default=True,
        description="Enable adaptive candidate gating before cross-encoder to accelerate inference.",
    )
    enable_hyde: bool = Field(
        default=False,
        description="Enable Hypothetical Document Embeddings (HyDE) for closer semantic alignment.",
    )
    max_token_budget: int = Field(
        default=4000,
        ge=100,
        le=16000,
        description="Target maximum token allowance for compacted prompt context.",
    )
    sufficiency_threshold: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Minimum sufficiency required before triggering truthful abstention.",
    )
    hallucination_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Minimum faithfulness score required before flagging hallucination warnings.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for LLM generation.",
    )
    max_tokens: int = Field(
        default=1024,
        ge=64,
        le=4096,
        description="Maximum generation token allowance.",
    )
    provider: str | None = Field(
        default=None,
        description="Optional LLM provider override ('offline', 'openai', 'gemini', 'groq', 'ollama').",
    )
    model_name: str | None = Field(
        default=None,
        description="Optional model identifier override for the chosen provider.",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional session ID to enable cross-session external memory sync (Module 7).",
    )
    use_cache: bool = Field(
        default=True,
        description="Whether to use LRU/TTL embedding & retrieval caching.",
    )
    compare_with_full_context: bool = Field(
        default=False,
        description="When true on chat endpoint, also compute a full-context baseline response.",
    )


class ChatTurnResponse(BaseModel):
    """Multi-turn grounded chat response with memory, citations, and token telemetry."""

    session_id: str
    grounded: GenerationResponse
    evidence_items: list[CompactedEvidence] = Field(default_factory=list)
    injected_memories: list[EpisodicMemoryItem] = Field(default_factory=list)
    memory_tokens: int = 0
    chunk_tokens: int = 0
    query_tokens: int = 0
    total_context_tokens: int = 0
    token_budget: int = 4000
    cache_hit: bool = False
    naive_comparison: NaiveGenerationResponse | None = None


@router.post(
    "/answer",
    response_model=GenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate grounded answer or trigger truthful abstention with anti-hallucination verification",
)
def generate_grounded_answer(payload: GenerationRequest) -> GenerationResponse:
    """Evaluate context sufficiency, synthesize grounded prompt, infer answer with citations,

    and verify claim faithfulness using sentence-level NLI.
    """
    return default_grounded_generator.generate_request(payload)


@router.post(
    "/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream real-time tokens and guardrail telemetry via Server-Sent Events (SSE)",
)
def stream_grounded_answer(payload: GenerationRequest) -> StreamingResponse:
    """Stream token-by-token output with sufficiency assessment and final NLI grounding report."""
    generator = default_grounded_generator.generate_stream(
        query=payload.query,
        context=payload.context,
        raw_evidence_chunks=payload.raw_evidence_chunks,
        conversation_history=payload.conversation_history,
        sufficiency_threshold=payload.sufficiency_threshold,
        hallucination_threshold=payload.hallucination_threshold,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        provider=payload.provider,
        model_name=payload.model_name,
    )
    return StreamingResponse(generator, media_type="text/event-stream")


@router.get(
    "/providers",
    status_code=status.HTTP_200_OK,
    summary="List configurable LLM providers and default models",
)
def list_llm_providers() -> list[dict[str, Any]]:
    """Return supported LLM providers, default models, and API key availability."""
    return EngineFactory.list_providers()


def _execute_qa_pipeline(
    payload: FullQAPipelineRequest, owner_id: str
) -> tuple[
    GenerationResponse,
    list[CompactedEvidence],
    list[EpisodicMemoryItem],
    int,
    int,
    int,
    bool,
    Session | None,
]:
    session: Session | None = None
    memory_context_str: str | None = None
    injected_memories: list[EpisodicMemoryItem] = []
    memory_tokens = 0

    if payload.session_id:
        session = _validate_session(payload.session_id, owner_id)
        from src.memory.synchronizer import default_memory_synchronizer

        sync_ctx = default_memory_synchronizer.pre_inference_sync(
            query=payload.query,
            session_id=payload.session_id,
            user_id=owner_id,
            use_cache=payload.use_cache,
        )
        if sync_ctx.read_enabled and sync_ctx.formatted_memory_context:
            memory_context_str = sync_ctx.formatted_memory_context
            injected_memories = sync_ctx.injected_memories
            memory_tokens = sync_ctx.estimated_tokens

    scoped_filters = _scoped_filters(payload.filters, owner_id, session)

    retrieval_res = default_hybrid_retriever.retrieve(
        query=payload.query,
        conversation_history=payload.conversation_history,
        filters=scoped_filters,
        top_k_fused=payload.top_k_fused,
        enable_hyde=payload.enable_hyde,
        use_cache=payload.use_cache,
    )

    ranked_context = default_reranker.rerank_retrieval_response(
        response=retrieval_res,
        threshold=payload.rerank_threshold,
        top_n=payload.rerank_top_n,
        adaptive_pruning=payload.adaptive_pruning,
    )

    query_tokens = count_tokens(payload.query)
    remaining_chunk_budget = max(
        100, payload.max_token_budget - query_tokens - memory_tokens
    )
    compacted_context = default_context_compactor.compact(
        query=payload.query,
        chunks=ranked_context.chunks,
        max_token_budget=remaining_chunk_budget,
    )

    response = default_grounded_generator.generate(
        query=payload.query,
        context=compacted_context,
        conversation_history=payload.conversation_history,
        sufficiency_threshold=payload.sufficiency_threshold,
        hallucination_threshold=payload.hallucination_threshold,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        provider=payload.provider,
        model_name=payload.model_name,
        memory_context=memory_context_str,
    )

    if payload.session_id:
        from src.memory.synchronizer import default_memory_synchronizer

        default_memory_synchronizer.post_inference_sync(
            session_id=payload.session_id,
            query=payload.query,
            answer=response.answer,
            grounding_report=response.grounding_report,
            referenced_doc_ids=[c.document_id for c in ranked_context.chunks],
            user_id=owner_id,
        )

    return (
        response,
        compacted_context.evidence_items,
        injected_memories,
        memory_tokens,
        compacted_context.total_tokens,
        query_tokens,
        retrieval_res.cache_hit,
        session,
    )


@router.post(
    "/pipeline/qa",
    response_model=GenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="End-to-End Pipeline: Retrieval (M3) -> Reranking (M4) -> Compaction (M5) -> Generation (M6) + Optional Memory (M7)",
)
def run_full_qa_pipeline(
    payload: FullQAPipelineRequest,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> GenerationResponse:
    """Execute end-to-end question answering pipeline."""
    response, *_ = _execute_qa_pipeline(payload, _resolve_user(x_user_id))
    return response


@router.post(
    "/chat",
    response_model=ChatTurnResponse,
    status_code=status.HTTP_200_OK,
    summary="Multi-turn grounded chat turn with persistent external memory and token budget telemetry",
)
def chat_turn(
    payload: FullQAPipelineRequest,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> ChatTurnResponse:
    """Execute a multi-turn chat query with external memory, session document isolation, and citations."""
    owner_id = _resolve_user(x_user_id)
    session_id = payload.session_id
    if not session_id:
        created = default_session_registry.get_or_create_default_session(
            user_id=owner_id
        )
        session_id = created.session_id
        payload = payload.model_copy(update={"session_id": session_id})

    (
        grounded,
        evidence_items,
        injected_memories,
        memory_tokens,
        chunk_tokens,
        query_tokens,
        cache_hit,
        session,
    ) = _execute_qa_pipeline(payload, owner_id)

    naive_res: NaiveGenerationResponse | None = None
    if payload.compare_with_full_context:
        doc_text = _load_scoped_document_text(payload.filters, owner_id, session)
        naive_res = default_grounded_generator.generate_naive(
            query=payload.query,
            document_text=doc_text,
            provider=payload.provider,
            model_name=payload.model_name,
        )

    return ChatTurnResponse(
        session_id=session_id,
        grounded=grounded,
        evidence_items=evidence_items,
        injected_memories=injected_memories,
        memory_tokens=memory_tokens,
        chunk_tokens=chunk_tokens,
        query_tokens=query_tokens,
        total_context_tokens=memory_tokens + chunk_tokens + query_tokens,
        token_budget=payload.max_token_budget,
        cache_hit=cache_hit,
        naive_comparison=naive_res,
    )


@router.post(
    "/compare",
    response_model=ComparisonResponse,
    status_code=status.HTTP_200_OK,
    summary="Side-by-Side Comparison: Naive LLM vs Our Grounded Mitigation Pipeline",
)
def compare_naive_vs_grounded(
    payload: FullQAPipelineRequest,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> ComparisonResponse:
    """Execute both pipelines in parallel on the same query:

    1. Naive baseline LLM (direct ungrounded generation)
    2. Full Grounded Mitigation Pipeline (Retrieval + Rerank + Compaction + Gate + Citations + NLI Verification)
    """
    owner_id = _resolve_user(x_user_id)
    grounded_res, _, _, _, _, _, _, session = _execute_qa_pipeline(payload, owner_id)
    entire_document_text = _load_scoped_document_text(payload.filters, owner_id, session)

    naive_res = default_grounded_generator.generate_naive(
        query=payload.query,
        document_text=entire_document_text,
        provider=payload.provider,
        model_name=payload.model_name,
    )

    # 3. Assemble Comparative Metrics
    metrics_comp = {
        "naive_citations_count": len(naive_res.citations),
        "grounded_citations_count": len(grounded_res.citations),
        "naive_faithfulness": "Unverified (0% anchored)",
        "grounded_faithfulness": f"{round(grounded_res.grounding_report.faithfulness_score * 100)}% verified",
        "naive_sufficiency_gate": "Disabled (Blind Generation)",
        "grounded_sufficiency_gate": (
            f"{'Sufficient' if grounded_res.sufficiency.is_sufficient else 'Abstained'} "
            f"({round(grounded_res.sufficiency.sufficiency_score * 100)}%)"
        ),
        "naive_nli_claims": "0 claims verified",
        "grounded_nli_claims": (
            f"{grounded_res.grounding_report.total_claims} verified "
            f"({grounded_res.grounding_report.entailed_claims_count} entailed, "
            f"{grounded_res.grounding_report.neutral_claims_count} neutral, "
            f"{grounded_res.grounding_report.contradicted_claims_count} contradicted)"
        ),
    }

    return ComparisonResponse(
        query=payload.query,
        naive=naive_res,
        grounded=grounded_res,
        metrics_comparison=metrics_comp,
    )


@router.post(
    "/compare/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream Real-Time Side-by-Side Comparison: Naive LLM vs Grounded Mitigation Pipeline",
)
def stream_compare_pipeline(
    payload: FullQAPipelineRequest,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> StreamingResponse:
    """Stream end-to-end question answering comparison with live token streaming and guardrail telemetry."""
    owner_id = _resolve_user(x_user_id)
    session = _validate_session(payload.session_id, owner_id) if payload.session_id else None
    scoped_filters = _scoped_filters(payload.filters, owner_id, session)

    def event_stream():
        start_time = time.perf_counter()
        try:
            # Stage 1: Retrieval
            yield f"event: stage\ndata: {json.dumps({'stage': 'retrieval', 'message': 'Executing Hybrid Retrieval (FAISS Dense + BM25 Sparse + RRF)...'})}\n\n"
            retrieval_res = default_hybrid_retriever.retrieve(
                query=payload.query,
                conversation_history=payload.conversation_history,
                filters=scoped_filters,
                top_k_fused=payload.top_k_fused,
                enable_hyde=payload.enable_hyde,
                use_cache=payload.use_cache,
            )

            # Stage 2: Cross-Encoder Rerank
            yield f"event: stage\ndata: {json.dumps({'stage': 'rerank', 'message': f'Cross-Encoder reranking {len(retrieval_res.candidates)} candidates and pruning unanchored noise...'})}\n\n"
            ranked_context = default_reranker.rerank_retrieval_response(
                response=retrieval_res,
                threshold=payload.rerank_threshold,
                top_n=payload.rerank_top_n,
                adaptive_pruning=payload.adaptive_pruning,
            )

            # Memory context if applicable (computed before chunk compaction to respect combined budget)
            memory_context_str = None
            memory_tokens = 0
            if payload.session_id:
                from src.memory.synchronizer import default_memory_synchronizer

                sync_ctx = default_memory_synchronizer.pre_inference_sync(
                    query=payload.query,
                    session_id=payload.session_id,
                    user_id=owner_id,
                    use_cache=payload.use_cache,
                )
                if sync_ctx.read_enabled and sync_ctx.formatted_memory_context:
                    memory_context_str = sync_ctx.formatted_memory_context
                    memory_tokens = sync_ctx.estimated_tokens

            # Stage 3: Extractive Compaction & Reordering within combined budget
            yield f"event: stage\ndata: {json.dumps({'stage': 'compaction', 'message': 'Compacting context to budget and mitigating Lost-in-the-Middle...'})}\n\n"
            query_tokens = count_tokens(payload.query)
            remaining_chunk_budget = max(
                100, payload.max_token_budget - query_tokens - memory_tokens
            )
            compacted_context = default_context_compactor.compact(
                query=payload.query,
                chunks=ranked_context.chunks,
                max_token_budget=remaining_chunk_budget,
            )

            # Stage 4: Sufficiency Gate
            yield f"event: stage\ndata: {json.dumps({'stage': 'sufficiency', 'message': 'Evaluating evidence sufficiency gate...'})}\n\n"
            sufficiency = (
                default_grounded_generator.sufficiency_classifier.assess_sufficiency(
                    query=payload.query,
                    context=compacted_context,
                    threshold=payload.sufficiency_threshold,
                )
            )
            yield f"event: sufficiency\ndata: {json.dumps(sufficiency.model_dump())}\n\n"

            # Stage 5: Grounded Inference Streaming
            engine = (
                EngineFactory.create_engine(payload.provider, model_name=payload.model_name)
                if (payload.provider or payload.model_name)
                else default_grounded_generator.engine
            )

            yield f"event: stage\ndata: {json.dumps({'stage': 'generation', 'message': f'Streaming grounded response via {engine.model_name}...'})}\n\n"
            yield f"event: provider\ndata: {json.dumps({'model': engine.model_name, 'provider': getattr(engine, 'last_used_name', 'Auto-Fallback')})}\n\n"

            grounded_answer_chunks = []
            if not sufficiency.is_sufficient:
                abstention_text = sufficiency.abstention_message or (
                    f"The available documents do not contain sufficient evidence to verify {sufficiency.topic}."
                )
                grounded_answer_chunks.append(abstention_text)
                yield f"event: abstention\ndata: {json.dumps({'answer': abstention_text, 'reason': sufficiency.reasoning})}\n\n"
                yield f"event: token\ndata: {json.dumps({'token': abstention_text})}\n\n"
            else:
                prompt = (
                    default_grounded_generator.prompt_synthesizer.synthesize_prompt(
                        query=payload.query,
                        context=compacted_context,
                        conversation_history=payload.conversation_history,
                        memory_context=memory_context_str,
                    )
                )
                yield (
                    "event: context\n"
                    f"data: {json.dumps([item.model_dump() for item in compacted_context.evidence_items])}\n\n"
                )
                for token in engine.generate_stream(
                    prompt=prompt,
                    system_prompt=default_grounded_generator.prompt_synthesizer.system_prompt,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                ):
                    grounded_answer_chunks.append(token)
                    yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

            full_grounded_answer = "".join(grounded_answer_chunks)

            # Stage 6: Post-generation NLI Verification (skip on truthful abstention)
            yield f"event: stage\ndata: {json.dumps({'stage': 'verification', 'message': 'Verifying grounded claims with sentence-level NLI...'})}\n\n"
            if not sufficiency.is_sufficient:
                grounding_report = GroundingReport(
                    faithfulness_score=1.0,
                    hallucination_detected=False,
                    total_claims=0,
                    entailed_claims_count=0,
                    neutral_claims_count=0,
                    contradicted_claims_count=0,
                    claims=[],
                    verified_citations=[],
                    unverified_citations=[],
                )
                citations = []
            else:
                grounding_report = default_grounded_generator.verifier.verify_answer(
                    answer=full_grounded_answer,
                    context=compacted_context,
                    tolerance=payload.hallucination_threshold,
                )
                citations = default_grounded_generator.verifier.extract_citations(
                    full_grounded_answer
                )
            yield f"event: grounding\ndata: {json.dumps(grounding_report.model_dump())}\n\n"

            # Stage 7: Naive Baseline LLM Generation
            yield f"event: stage\ndata: {json.dumps({'stage': 'naive', 'message': 'Evaluating Naive LLM monolithic baseline...'})}\n\n"
            entire_document_text = _load_scoped_document_text(
                payload.filters, owner_id, session
            )

            naive_res = default_grounded_generator.generate_naive(
                query=payload.query,
                document_text=entire_document_text,
                provider=payload.provider,
                model_name=payload.model_name,
            )
            yield f"event: naive\ndata: {json.dumps(naive_res.model_dump())}\n\n"

            # Assemble Metrics Comparison
            metrics_comp = {
                "naive_citations_count": len(naive_res.citations),
                "grounded_citations_count": len(citations),
                "naive_faithfulness": "Unverified (0% anchored)",
                "grounded_faithfulness": f"{round(grounding_report.faithfulness_score * 100)}% verified",
                "naive_sufficiency_gate": "Disabled (Blind Generation)",
                "grounded_sufficiency_gate": (
                    f"{'Sufficient' if sufficiency.is_sufficient else 'Abstained'} "
                    f"({round(sufficiency.sufficiency_score * 100)}%)"
                ),
                "naive_nli_claims": "0 claims verified",
                "grounded_nli_claims": (
                    f"{grounding_report.total_claims} verified "
                    f"({grounding_report.entailed_claims_count} entailed, "
                    f"{grounding_report.neutral_claims_count} neutral, "
                    f"{grounding_report.contradicted_claims_count} contradicted)"
                ),
            }

            if payload.session_id:
                default_memory_synchronizer.post_inference_sync(
                    session_id=payload.session_id,
                    query=payload.query,
                    answer=full_grounded_answer,
                    grounding_report=grounding_report,
                    referenced_doc_ids=[
                        chunk.document_id for chunk in ranked_context.chunks
                    ],
                    user_id=owner_id,
                )

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            yield f"event: done\ndata: {json.dumps({'model': getattr(engine, 'model_name', 'Auto-Fallback'), 'provider': getattr(engine, 'last_used_name', 'Auto-Fallback'), 'citations': citations, 'latency_ms': latency_ms, 'metrics_comparison': metrics_comp})}\n\n"
        except Exception as exc:
            logger.error(
                f"[stream_compare_pipeline] Stream failed with error: {exc}",
                exc_info=True,
            )
            yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/status",
    status_code=status.HTTP_200_OK,
    summary="Get status and configurations of the grounded generation and guardrails engine",
)
def get_generation_status() -> dict[str, Any]:
    """Retrieve engine status, active provider, and default thresholds."""
    return {
        "status": "ready",
        "module": "Grounded LLM Inference & Anti-Hallucination Guardrails",
        "active_model": default_grounded_generator.engine.model_name,
        "default_sufficiency_threshold": default_grounded_generator.sufficiency_classifier.default_threshold,
        "default_hallucination_threshold": default_grounded_generator.verifier.default_tolerance,
        "abstention_protocol": "enabled",
        "nli_verification": "sentence-level",
    }
