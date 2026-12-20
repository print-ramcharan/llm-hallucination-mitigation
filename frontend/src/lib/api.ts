import { Document, DocumentMetadata, HealthStatus, IngestApiResponse } from "@/types/ingestion";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

let currentUserId = "default_user";

export function getCurrentUserId(): string {
  if (typeof window !== "undefined") {
    const stored = window.localStorage.getItem("rag_user_id");
    if (stored && stored.trim()) {
      currentUserId = stored.trim();
    }
  }
  return currentUserId;
}

export function setCurrentUserId(userId: string): void {
  const clean = userId.trim() || "default_user";
  currentUserId = clean;
  if (typeof window !== "undefined") {
    window.localStorage.setItem("rag_user_id", clean);
  }
}

async function apiFetch(input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (!headers.has("X-User-Id")) {
    headers.set("X-User-Id", getCurrentUserId());
  }
  return fetch(input, { ...init, headers });
}

export interface EvaluationCase {
  id?: string;
  query: string;
  relevant_chunk_ids: string[];
  gold_answer?: string;
  gold_citation_ids?: string[];
  document_id?: string;
}

export interface EvaluationSummary {
  method: string;
  is_primary_comparison?: boolean;
  queries: number;
  recall_at_10: number | null;
  mrr_at_10: number | null;
  ndcg_at_10: number | null;
  context_precision?: number | null;
  context_recall?: number | null;
  answer_correctness?: number | null;
  qa_em: number | null;
  qa_f1: number | null;
  faithfulness_score?: number | null;
  attribution_score?: number | null;
  citation_precision: number | null;
  citation_recall: number | null;
  median_end_to_end_latency_ms: number | null;
  p95_end_to_end_latency_ms: number | null;
  mean_input_tokens: number | null;
  cache_hit_rate?: number | null;
  [key: string]: string | number | boolean | null | undefined;
}

export interface EvaluationQueryResult {
  query_id: string;
  query: string;
  turn_index?: number;
  context_length_tokens?: number;
  method: string;
  retrieved_chunk_ids: string[];
  recall_at_10: number | null;
  mrr_at_10: number | null;
  ndcg_at_10: number | null;
  context_precision?: number | null;
  context_recall?: number | null;
  answer_correctness?: number | null;
  qa_em: number | null;
  qa_f1: number | null;
  faithfulness_score?: number | null;
  attribution_score?: number | null;
  citation_precision: number | null;
  citation_recall: number | null;
  answer: string | null;
  latency_ms: number | null;
  input_tokens: number | null;
  cache_hit_rate?: number | null;
  answer_abstained: boolean | null;
  [key: string]: string | number | boolean | string[] | null | undefined;
}

export interface EvaluationTurnPoint {
  query_id: string;
  turn_index: number;
  context_length_tokens: number;
  method: string;
  answer_correctness: number | null;
  context_precision: number | null;
  context_recall: number | null;
  faithfulness_score: number | null;
  attribution_score: number | null;
  input_tokens: number | null;
  latency_ms: number | null;
}

export interface EvaluationPairedComparison {
  metric: string;
  comparison: string;
  n_paired_queries: number;
  mean_difference: number;
  std_difference: number;
  bootstrap_95ci_low: number;
  bootstrap_95ci_high: number;
  permutation_p_two_sided: number;
  [key: string]: string | number;
}

export interface CacheBucketStats {
  entries: number;
  max_size: number;
  hits: number;
  misses: number;
  hit_rate: number;
  invalidations: number;
  ttl_seconds: number;
}

export interface CacheStatsResponse {
  retrieval_cache: CacheBucketStats & { semantic_hits: number; semantic_entries: number };
  embedding_cache: CacheBucketStats;
  combined: {
    hits: number;
    misses: number;
    hit_rate: number;
    invalidations: number;
    index_revision: number;
  };
}

export interface LLMProviderOption {
  id: string;
  label: string;
  configured: boolean;
  default_model: string;
  models: string[];
}

export interface EvaluationResponse {
  summaries: EvaluationSummary[];
  primary_comparison?: EvaluationSummary[];
  by_turn?: EvaluationTurnPoint[];
  per_query: EvaluationQueryResult[];
  paired_comparisons: EvaluationPairedComparison[];
  cache_telemetry?: {
    caching_disabled_during_eval: boolean;
    probe_hit_rate: number;
    probe_hits?: number;
    probe_misses?: number;
    invalidation_verified: boolean;
    live_cache?: CacheStatsResponse;
  };
  resources: { index_size_mb: number; process_rss_mb: number | null; process_peak_rss_mb: number | null; peak_gpu_memory_mb: number | null };
  notes: Record<string, string>;
}

export async function runApplicationEvaluation(payload: {
  cases: EvaluationCase[];
  provider?: string;
  model_name?: string;
  generate_answers: boolean;
  context_budgets: number[];
  max_token_budget?: number;
  disable_cache?: boolean;
}): Promise<EvaluationResponse> {
  const response = await apiFetch(`${API_BASE_URL}/api/evaluation/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(body.detail || "Evaluation run failed");
  }
  return response.json();
}

export async function runBenchmarkSuite(payload: {
  provider?: string;
  model_name?: string;
  max_token_budget?: number;
  disable_cache?: boolean;
}): Promise<EvaluationResponse> {
  const response = await apiFetch(`${API_BASE_URL}/api/evaluation/benchmark-suite`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(body.detail || "Benchmark suite run failed");
  }
  return response.json();
}

export async function checkHealth(): Promise<HealthStatus> {
  const res = await apiFetch(`${API_BASE_URL}/api/health`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`API health check failed with status ${res.status}`);
  }
  return res.json();
}

export async function uploadDocumentFile(
  file: File,
  sessionId?: string
): Promise<IngestApiResponse> {
  const formData = new FormData();
  formData.append("file", file);
  if (sessionId) {
    formData.append("session_id", sessionId);
  }

  const res = await apiFetch(`${API_BASE_URL}/api/ingest/upload`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errorData.detail || "Failed to upload and parse document");
  }

  return res.json();
}

export async function ingestRawText(
  title: string,
  content: string,
  format: "txt" | "md" | "html",
  sessionId?: string
): Promise<IngestApiResponse> {
  const res = await apiFetch(`${API_BASE_URL}/api/ingest/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, content, format, session_id: sessionId || undefined }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errorData.detail || "Failed to ingest text content");
  }

  return res.json();
}

export async function fetchDocuments(sessionId?: string): Promise<DocumentMetadata[]> {
  const url = sessionId
    ? `${API_BASE_URL}/api/ingest/documents?session_id=${encodeURIComponent(sessionId)}`
    : `${API_BASE_URL}/api/ingest/documents`;
  const res = await apiFetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error("Failed to fetch documents list");
  }
  return res.json();
}

export async function fetchDocumentById(docId: string): Promise<Document> {
  const res = await apiFetch(`${API_BASE_URL}/api/ingest/documents/${encodeURIComponent(docId)}`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to fetch document ${docId}`);
  }
  return res.json();
}

export async function deleteDocumentById(docId: string): Promise<void> {
  const res = await apiFetch(`${API_BASE_URL}/api/ingest/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    throw new Error(`Failed to delete document ${docId}`);
  }
}

export type ClaimStatus = "entailed" | "neutral" | "contradicted";

export interface SufficiencyAssessment {
  is_sufficient: boolean;
  sufficiency_score: number;
  threshold: number;
  topic: string;
  abstention_message?: string;
  reasoning: string;
  matched_aspects: string[];
  missing_aspects: string[];
}

export interface ClaimVerification {
  claim_text: string;
  status: ClaimStatus;
  confidence: number;
  cited_sources: string[];
  entailing_chunk_id?: string;
  evidence_snippet?: string;
  reasoning?: string;
}

export interface GroundingReport {
  faithfulness_score: number;
  hallucination_detected: boolean;
  total_claims: number;
  entailed_claims_count: number;
  neutral_claims_count: number;
  contradicted_claims_count: number;
  claims: ClaimVerification[];
  verified_citations: string[];
  unverified_citations: string[];
}

export interface GroundedAnswerResponse {
  query: string;
  answer: string;
  abstained: boolean;
  abstention_reason?: string;
  sufficiency: SufficiencyAssessment;
  grounding_report: GroundingReport;
  citations: string[];
  latency_ms: number;
  model_name: string;
}

export interface NaiveGenerationResponse {
  query: string;
  answer: string;
  has_citations: boolean;
  citations: string[];
  faithfulness_score?: number;
  hallucination_risk: string;
  latency_ms: number;
  model_name: string;
}

export interface ComparisonResponse {
  query: string;
  naive: NaiveGenerationResponse;
  grounded: GroundedAnswerResponse;
  metrics_comparison: Record<string, string | number | null>;
}

export interface CompactedEvidence {
  citation_tag: string;
  document_id: string;
  chunk_id: string;
  original_text: string;
  extracted_text: string;
  token_count: number;
  original_token_count: number;
  compression_ratio: number;
  reorder_position: number;
  metadata: Record<string, unknown>;
}

export async function submitQuestionComparison(
  query: string,
  sessionId?: string,
  documentId?: string,
  provider?: string
): Promise<ComparisonResponse> {
  const payload: {
    query: string;
    session_id?: string;
    filters?: Record<string, string>;
    provider?: string;
  } = { query };

  if (sessionId) {
    payload.session_id = sessionId;
  }
  if (documentId && documentId !== "all") {
    payload.filters = { document_id: documentId };
  }
  if (provider && provider !== "fallback") {
    payload.provider = provider;
  }

  let res: Response;
  try {
    res = await apiFetch(`${API_BASE_URL}/api/generate/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new Error(
      `Cannot connect to backend server at ${API_BASE_URL}. Ensure uvicorn is running: uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload`
    );
  }

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(
      errorData.detail || "Failed to execute side-by-side comparison"
    );
  }
  return res.json();
}

export interface StreamCompareCallbacks {
  onStage?: (stage: string, message: string) => void;
  onProvider?: (model: string, provider: string) => void;
  onSufficiency?: (sufficiency: SufficiencyAssessment) => void;
  onAbstention?: (abstention: { answer: string; reason?: string }) => void;
  onToken?: (token: string) => void;
  onGrounding?: (report: GroundingReport) => void;
  onNaive?: (naive: NaiveGenerationResponse) => void;
  onContext?: (evidence: CompactedEvidence[]) => void;
  onDone?: (data: {
    model: string;
    provider: string;
    citations: string[];
    latency_ms: number;
    metrics_comparison: Record<string, string | number | null>;
  }) => void;
  onError?: (error: string) => void;
}

export async function streamQuestionComparison(
  query: string,
  sessionId?: string,
  documentId?: string,
  callbacks?: StreamCompareCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const payload: {
    query: string;
    session_id?: string;
    filters?: Record<string, string>;
  } = { query };

  if (sessionId) {
    payload.session_id = sessionId;
  }
  if (documentId && documentId !== "all") {
    payload.filters = { document_id: documentId };
  }

  let res: Response;
  try {
    res = await apiFetch(`${API_BASE_URL}/api/generate/compare/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch {
    if (signal?.aborted) return;
    throw new Error(
      `Cannot connect to backend server at ${API_BASE_URL}. Ensure uvicorn is running: uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload`
    );
  }

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errorData.detail || "Streaming comparison failed");
  }

  const reader = res.body?.getReader();
  if (!reader) {
    throw new Error("Streaming is not supported by your browser or server");
  }

  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      const lines = block.split("\n");
      let eventType = "message";
      let eventDataStr = "";

      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventType = line.replace("event:", "").trim();
        } else if (line.startsWith("data:")) {
          eventDataStr = line.replace("data:", "").trim();
        }
      }

      if (!eventDataStr) continue;

      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(eventDataStr);
      } catch {
        // Skip unparseable malformed frames
        continue;
      }

      if (eventType === "stage") callbacks?.onStage?.(String(parsed.stage ?? ""), String(parsed.message ?? ""));
      else if (eventType === "provider") callbacks?.onProvider?.(String(parsed.model ?? ""), String(parsed.provider ?? ""));
      else if (eventType === "sufficiency") callbacks?.onSufficiency?.(parsed as unknown as SufficiencyAssessment);
      else if (eventType === "abstention") callbacks?.onAbstention?.(parsed as unknown as { answer: string; reason?: string });
      else if (eventType === "token") callbacks?.onToken?.(String(parsed.token ?? ""));
      else if (eventType === "grounding") callbacks?.onGrounding?.(parsed as unknown as GroundingReport);
      else if (eventType === "naive") callbacks?.onNaive?.(parsed as unknown as NaiveGenerationResponse);
      else if (eventType === "context") callbacks?.onContext?.(parsed as unknown as CompactedEvidence[]);
      else if (eventType === "done") callbacks?.onDone?.(parsed as unknown as {
        model: string;
        provider: string;
        citations: string[];
        latency_ms: number;
        metrics_comparison: Record<string, string | number | null>;
      });
      else if (eventType === "error") {
        const errMsg = String(parsed.error || "Streaming error");
        callbacks?.onError?.(errMsg);
        throw new Error(errMsg);
      }
    }
  }
}

export async function submitQuestion(
  query: string,
  sessionId?: string,
  documentId?: string
): Promise<GroundedAnswerResponse> {
  const payload: {
    query: string;
    session_id?: string;
    filters?: Record<string, string>;
  } = { query };

  if (sessionId) {
    payload.session_id = sessionId;
  }
  if (documentId && documentId !== "all") {
    payload.filters = { document_id: documentId };
  }

  let res: Response;
  try {
    res = await apiFetch(`${API_BASE_URL}/api/generate/pipeline/qa`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw new Error(
      `Cannot connect to backend server at ${API_BASE_URL}. Ensure uvicorn is running: uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload`
    );
  }

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(
      errorData.detail || "Failed to generate grounded answer"
    );
  }
  return res.json();
}

// ============================================================================
// Module 7: Cross-Session External Memory & Client Sync
// ============================================================================

export interface MemoryPermissions {
  read_enabled: boolean;
  write_enabled: boolean;
  auto_summarize: boolean;
  max_injected_memories: number;
  max_injected_tokens: number;
}

export interface Session {
  session_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  active_document_ids: string[];
  turn_count: number;
  is_active: boolean;
  summary?: string;
  metadata: Record<string, unknown>;
}

export interface EpisodicMemoryItem {
  memory_id: string;
  session_id: string;
  turn_index: number;
  query: string;
  intent?: string;
  answer: string;
  verified_facts: string[];
  referenced_doc_ids: string[];
  citations: string[];
  timestamp: string;
  importance_score: number;
  tags: string[];
  metadata: Record<string, unknown>;
}

export interface HierarchicalSummary {
  summary_id: string;
  session_id: string;
  level: number;
  title: string;
  summary_text: string;
  key_entities: string[];
  turn_count: number;
  created_at: string;
}

export interface SessionDetailsResponse {
  session: Session;
  permissions: MemoryPermissions;
  turns: EpisodicMemoryItem[];
  summaries: HierarchicalSummary[];
}

export interface MemorySearchResult {
  query: string;
  memories: EpisodicMemoryItem[];
  summaries: HierarchicalSummary[];
  scores: number[];
  total_found: number;
}

export async function fetchSessions(): Promise<Session[]> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/sessions`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to fetch sessions");
  return res.json();
}

export async function createSession(title: string, activeDocumentIds: string[] = []): Promise<Session> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, active_document_ids: activeDocumentIds }),
  });
  if (!res.ok) throw new Error("Failed to create new session");
  return res.json();
}

export async function fetchSessionDetails(sessionId: string): Promise<SessionDetailsResponse> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/sessions/${encodeURIComponent(sessionId)}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch session ${sessionId}`);
  return res.json();
}

export async function updateSessionPermissions(
  sessionId: string,
  permissions: MemoryPermissions
): Promise<MemoryPermissions> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/sessions/${encodeURIComponent(sessionId)}/permissions`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(permissions),
  });
  if (!res.ok) throw new Error("Failed to update session permissions");
  return res.json();
}

export async function clearSessionMemory(sessionId: string): Promise<void> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/sessions/${encodeURIComponent(sessionId)}/clear`, {
    method: "POST",
  });
  if (!res.ok) throw new Error("Failed to clear session memory");
}

export async function searchMemory(query: string, sessionId?: string): Promise<MemorySearchResult> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, session_id: sessionId || null }),
  });
  if (!res.ok) throw new Error("Failed to search memory");
  return res.json();
}

export async function captureWebContent(payload: {
  url: string;
  title: string;
  selected_text: string;
  session_id?: string;
}): Promise<EpisodicMemoryItem> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/capture-web`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("Failed to capture web context");
  return res.json();
}

export async function exportSessionMemoryMarkdown(sessionId: string): Promise<string> {
  const res = await apiFetch(`${API_BASE_URL}/api/memory/sessions/${encodeURIComponent(sessionId)}/export?format=markdown`);
  if (!res.ok) throw new Error("Failed to export memory");
  return res.text();
}

export async function fetchProviders(): Promise<LLMProviderOption[]> {
  const res = await apiFetch(`${API_BASE_URL}/api/generate/providers`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to fetch LLM providers");
  return res.json();
}

export async function fetchCacheStats(): Promise<CacheStatsResponse> {
  const res = await apiFetch(`${API_BASE_URL}/api/retrieval/cache/stats`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to fetch cache statistics");
  return res.json();
}

export async function clearRetrievalCache(): Promise<{ status: string; cache: CacheStatsResponse }> {
  const res = await apiFetch(`${API_BASE_URL}/api/retrieval/cache/clear`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to clear cache");
  return res.json();
}

export interface ChatTurnResponse {
  session_id: string;
  grounded: GroundedAnswerResponse;
  evidence_items: CompactedEvidence[];
  injected_memories: EpisodicMemoryItem[];
  memory_tokens: number;
  chunk_tokens: number;
  query_tokens: number;
  total_context_tokens: number;
  token_budget: number;
  cache_hit: boolean;
  naive_comparison?: NaiveGenerationResponse | null;
}

export async function sendChatTurn(payload: {
  query: string;
  session_id?: string;
  conversation_history?: { role: string; content: string }[];
  filters?: Record<string, string>;
  provider?: string;
  model_name?: string;
  max_token_budget?: number;
  use_cache?: boolean;
  compare_with_full_context?: boolean;
}): Promise<ChatTurnResponse> {
  const res = await apiFetch(`${API_BASE_URL}/api/generate/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errorData.detail || "Chat request failed");
  }
  return res.json();
}
