"""Evaluation endpoints used by the interactive research evaluation dashboard."""

from fastapi import APIRouter, Header

from src.evaluation.service import (
    BenchmarkSuiteRequest,
    EvaluationRunRequest,
    evaluate,
    run_builtin_benchmark_suite,
)

router = APIRouter(prefix="/api/evaluation", tags=["Research Evaluation"])


@router.post(
    "/run",
    summary="Run paired retrieval and answer evaluation against the live application index",
)
def run_evaluation(
    payload: EvaluationRunRequest,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
):
    """Evaluate annotated queries using the live application index with caching disabled by default."""
    owner_id = (x_user_id or "default_user").strip() or "default_user"
    return evaluate(payload, owner_id=owner_id)


@router.post(
    "/benchmark-suite",
    summary="Run isolated 3-way multi-turn benchmark across increasing context lengths",
)
def run_benchmark_suite(payload: BenchmarkSuiteRequest):
    """Compare Full-Context LLM, Traditional Dense RAG, and Hybrid+Rerank+Memory on an isolated multi-turn suite."""
    return run_builtin_benchmark_suite(payload)
