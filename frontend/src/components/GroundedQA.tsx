"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Cpu,
  Layers,
  Loader2,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import {
  CompactedEvidence,
  createSession,
  EpisodicMemoryItem,
  fetchProviders,
  fetchSessionDetails,
  fetchSessions,
  GroundingReport,
  LLMProviderOption,
  NaiveGenerationResponse,
  sendChatTurn,
  Session,
} from "@/lib/api";
import { UploadZone } from "@/components/UploadZone";
import { Document, DocumentMetadata } from "@/types/ingestion";

interface GroundedQAProps {
  userId: string;
  documents: DocumentMetadata[];
  selectedDocId: string | null;
  onSelectDocId: (documentId: string | null) => void;
  onUploadSuccess: (document: Document) => void;
  onContext: (query: string, evidence: CompactedEvidence[]) => void;
  onCacheUpdated?: () => void;
}

interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: string[];
  modelName?: string;
  latencyMs?: number;
  abstained?: boolean;
  grounding?: GroundingReport;
  tokenSummary?: {
    memoryTokens: number;
    chunkTokens: number;
    queryTokens: number;
    totalTokens: number;
    budget: number;
  };
  cacheHit?: boolean;
  injectedMemoriesCount?: number;
  naiveComparison?: NaiveGenerationResponse | null;
}

export const GroundedQA: React.FC<GroundedQAProps> = ({
  userId,
  documents,
  selectedDocId,
  onSelectDocId,
  onUploadSuccess,
  onContext,
  onCacheUpdated,
}) => {
  const [query, setQuery] = useState("");
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sessionId, setSessionId] = useState<string | undefined>();
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [providers, setProviders] = useState<LLMProviderOption[]>([]);
  const [provider, setProvider] = useState("fallback");
  const [modelName, setModelName] = useState("");
  const [tokenBudget, setTokenBudget] = useState(1500);
  const [isolateToSession, setIsolateToSession] = useState(false);
  const [compareFullContext, setCompareFullContext] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isUploaderOpen, setIsUploaderOpen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setIsUploaderOpen(documents.length === 0);
  }, [documents.length]);

  useEffect(() => {
    fetchProviders()
      .then((items) => setProviders(items))
      .catch(() => setProviders([]));
  }, []);

  const loadSessionMessages = useCallback(async (targetSessionId: string) => {
    try {
      const details = await fetchSessionDetails(targetSessionId);
      const historyMsgs: ChatMessageItem[] = [];
      details.turns.forEach((turn: EpisodicMemoryItem) => {
        historyMsgs.push({
          id: `${turn.memory_id}_u`,
          role: "user",
          content: turn.query,
        });
        historyMsgs.push({
          id: `${turn.memory_id}_a`,
          role: "assistant",
          content: turn.answer,
          citations: turn.citations,
        });
      });
      setMessages(historyMsgs);
    } catch {
      setMessages([]);
    }
  }, []);

  const refreshSessions = useCallback(async (preserveSessionId?: string) => {
    try {
      const existing = await fetchSessions();
      if (existing.length > 0) {
        setSessions(existing);
        const target =
          preserveSessionId && existing.some((s) => s.session_id === preserveSessionId)
            ? preserveSessionId
            : existing[0].session_id;
        setSessionId(target);
        if (target !== preserveSessionId) {
          await loadSessionMessages(target);
        }
        return;
      }
      const created = await createSession("Conversation 1");
      setSessions([created]);
      setSessionId(created.session_id);
      setMessages([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not initialize conversation.");
    }
  }, [loadSessionMessages]);

  useEffect(() => {
    setSessionId(undefined);
    setMessages([]);
    void refreshSessions();
  }, [userId, refreshSessions]);

  const handleSelectSession = async (nextId: string) => {
    setSessionId(nextId);
    setError("");
    await loadSessionMessages(nextId);
  };

  const handleNewSession = async () => {
    try {
      const created = await createSession(`Conversation ${sessions.length + 1}`);
      setSessions((prev) => [created, ...prev]);
      setSessionId(created.session_id);
      setMessages([]);
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to create session.");
    }
  };

  const handleDocumentIngested = (document: Document) => {
    onUploadSuccess(document);
    setIsUploaderOpen(false);
    void refreshSessions(sessionId);
  };

  const selectedProviderMeta = providers.find((item) => item.id === provider);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    const question = query.trim();
    if (!question || isLoading) return;

    const userMsg: ChatMessageItem = {
      id: `local_u_${Date.now()}`,
      role: "user",
      content: question,
    };
    const recentTurns = messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, userMsg]);
    setQuery("");
    setIsLoading(true);
    setError("");

    try {
      const filters: Record<string, string> | undefined =
        selectedDocId && selectedDocId !== "all"
          ? { document_id: selectedDocId }
          : undefined;

      const res = await sendChatTurn({
        query: question,
        session_id: sessionId,
        conversation_history: recentTurns,
        filters,
        provider,
        model_name: modelName.trim() || undefined,
        max_token_budget: tokenBudget,
        use_cache: true,
        compare_with_full_context: compareFullContext,
      });

      setSessionId(res.session_id);
      setSessions((prev) =>
        prev.map((sess) =>
          sess.session_id === res.session_id
            ? { ...sess, turn_count: sess.turn_count + 1 }
            : sess
        )
      );
      onContext(question, res.evidence_items);
      onCacheUpdated?.();

      const assistantMsg: ChatMessageItem = {
        id: `local_a_${Date.now()}`,
        role: "assistant",
        content: res.grounded.answer,
        citations: res.grounded.citations,
        modelName: res.grounded.model_name,
        latencyMs: res.grounded.latency_ms,
        abstained: res.grounded.abstained,
        grounding: res.grounded.grounding_report,
        tokenSummary: {
          memoryTokens: res.memory_tokens,
          chunkTokens: res.chunk_tokens,
          queryTokens: res.query_tokens,
          totalTokens: res.total_context_tokens,
          budget: res.token_budget,
        },
        cacheHit: res.cache_hit,
        injectedMemoriesCount: res.injected_memories.length,
        naiveComparison: res.naive_comparison,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate grounded response.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <section className="grid gap-5 lg:grid-cols-12">
      {/* Left Sidebar: Sessions, Scope & Model Configuration */}
      <aside className="space-y-4 lg:col-span-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Conversations</h2>
            <button
              type="button"
              onClick={handleNewSession}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" />
              New chat
            </button>
          </div>

          <select
            aria-label="Active conversation session"
            value={sessionId ?? ""}
            onChange={(event) => void handleSelectSession(event.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
          >
            {sessions.map((sess) => (
              <option key={sess.session_id} value={sess.session_id}>
                {sess.title} ({sess.turn_count} turns)
              </option>
            ))}
          </select>

          <div className="space-y-2 border-t border-slate-800 pt-3">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-slate-300" htmlFor="qa-document">
                Document scope
              </label>
              <button
                type="button"
                onClick={() => setIsUploaderOpen((open) => !open)}
                className="inline-flex items-center gap-1 text-xs text-indigo-400 hover:text-indigo-300"
              >
                <UploadCloud className="h-3.5 w-3.5" />
                {isUploaderOpen ? "Hide upload" : "Upload"}
              </button>
            </div>
            <select
              id="qa-document"
              value={selectedDocId ?? ""}
              onChange={(event) => onSelectDocId(event.target.value || null)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
            >
              <option value="">All documents ({documents.length})</option>
              {documents.map((document) => (
                <option key={document.document_id} value={document.document_id}>
                  {document.source_name}
                </option>
              ))}
            </select>
            <label className="flex items-center gap-2 text-xs text-slate-400">
              <input
                type="checkbox"
                checked={isolateToSession}
                onChange={(event) => setIsolateToSession(event.target.checked)}
                className="accent-indigo-500"
              />
              Attach new uploads to this session only
            </label>
          </div>

          <div className="space-y-3 border-t border-slate-800 pt-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
              <Cpu className="h-3.5 w-3.5 text-cyan-400" />
              Model & Context Budget
            </div>

            <div>
              <label className="mb-1 block text-[11px] text-slate-400" htmlFor="chat-provider">
                LLM Provider
              </label>
              <select
                id="chat-provider"
                value={provider}
                onChange={(event) => {
                  setProvider(event.target.value);
                  setModelName("");
                }}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
              >
                {providers.length > 0 ? (
                  providers.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.label} {item.configured ? "" : "(API key needed)"}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="fallback">Auto-Fallback Cascade</option>
                    <option value="gemini">Google Gemini</option>
                    <option value="groq">Groq Cloud</option>
                    <option value="openai">OpenAI</option>
                    <option value="offline">Offline Grounded</option>
                  </>
                )}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-[11px] text-slate-400" htmlFor="chat-model">
                Model override (optional)
              </label>
              <input
                id="chat-model"
                type="text"
                value={modelName}
                onChange={(event) => setModelName(event.target.value)}
                placeholder={selectedProviderMeta?.default_model || "Default model"}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                <span>Token budget</span>
                <span className="font-mono text-cyan-300">{tokenBudget} tokens</span>
              </div>
              <input
                type="range"
                min={300}
                max={4000}
                step={100}
                value={tokenBudget}
                onChange={(event) => setTokenBudget(Number(event.target.value))}
                className="w-full accent-indigo-500"
              />
            </div>

            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={compareFullContext}
                onChange={(event) => setCompareFullContext(event.target.checked)}
                className="accent-indigo-500"
              />
              Compare with Full-Context LLM baseline
            </label>
          </div>
        </div>

        {isUploaderOpen && (
          <UploadZone
            onIngestSuccess={handleDocumentIngested}
            sessionId={isolateToSession ? sessionId : undefined}
          />
        )}
      </aside>

      {/* Right Main Panel: Persistent Multi-Turn Chat */}
      <div className="flex min-h-[560px] flex-col rounded-xl border border-slate-800 bg-slate-900 lg:col-span-8">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              Grounded Multi-Turn Chat
            </h2>
          </div>
          <span className="text-xs text-slate-400">
            External Memory + Hybrid RRF + Cross-Encoder
          </span>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5 max-h-[540px]">
          {messages.length === 0 ? (
            <div className="flex h-full min-h-[300px] flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 p-8 text-center">
              <Brain className="h-8 w-8 text-indigo-400/70" />
              <p className="mt-3 text-sm font-medium text-slate-200">
                Ask questions across your documents and conversation history
              </p>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                Instead of stuffing the entire conversation into the prompt, relevant turns are retrieved from external memory and combined with reranked chunks inside your {tokenBudget}-token budget.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`rounded-xl border p-4 ${
                  msg.role === "user"
                    ? "ml-8 border-indigo-500/30 bg-indigo-950/30"
                    : "mr-4 border-slate-800 bg-slate-950/70"
                }`}
              >
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                  <span className="font-semibold uppercase tracking-wide text-slate-300">
                    {msg.role === "user" ? "You" : `Assistant · ${msg.modelName || "Grounded RAG"}`}
                  </span>
                  {msg.role === "assistant" && (
                    <div className="flex flex-wrap items-center gap-2">
                      {msg.grounding && (
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                            msg.abstained
                              ? "bg-amber-500/15 text-amber-300"
                              : msg.grounding.hallucination_detected
                                ? "bg-rose-500/15 text-rose-300"
                                : "bg-emerald-500/15 text-emerald-300"
                          }`}
                        >
                          {msg.abstained ? (
                            <ShieldAlert className="h-3 w-3" />
                          ) : (
                            <CheckCircle2 className="h-3 w-3" />
                          )}
                          {msg.abstained
                            ? "Abstained"
                            : `Faithfulness ${(msg.grounding.faithfulness_score * 100).toFixed(0)}%`}
                        </span>
                      )}
                      {msg.cacheHit && (
                        <span className="rounded-full bg-cyan-500/15 px-2 py-0.5 text-[10px] text-cyan-300">
                          Cache Hit
                        </span>
                      )}
                      {msg.latencyMs != null && (
                        <span className="font-mono text-slate-400">
                          {msg.latencyMs.toFixed(0)} ms
                        </span>
                      )}
                    </div>
                  )}
                </div>

                <p className="whitespace-pre-wrap text-sm leading-6 text-slate-200">
                  {msg.content}
                </p>

                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {msg.citations.map((cite, idx) => (
                      <span
                        key={`${msg.id}-c-${idx}`}
                        className="rounded border border-indigo-500/30 bg-indigo-950/40 px-2 py-0.5 font-mono text-[10px] text-indigo-300"
                      >
                        {cite}
                      </span>
                    ))}
                  </div>
                )}

                {msg.tokenSummary && (
                  <div className="mt-3 flex flex-wrap items-center gap-3 border-t border-slate-800/80 pt-2 text-[11px] text-slate-400">
                    <span className="inline-flex items-center gap-1">
                      <Layers className="h-3 w-3 text-cyan-400" />
                      Context: {msg.tokenSummary.totalTokens}/{msg.tokenSummary.budget} tokens
                    </span>
                    <span>Chunks: {msg.tokenSummary.chunkTokens}t</span>
                    <span>
                      Memory: {msg.tokenSummary.memoryTokens}t ({msg.injectedMemoriesCount ?? 0} turns)
                    </span>
                  </div>
                )}

                {msg.naiveComparison && (
                  <div className="mt-3 rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                    <div className="flex items-center justify-between text-[11px] text-amber-300">
                      <span className="font-semibold">
                        Full-Context Baseline ({msg.naiveComparison.model_name})
                      </span>
                      <span>{msg.naiveComparison.latency_ms.toFixed(0)} ms · Unverified</span>
                    </div>
                    <p className="mt-1.5 whitespace-pre-wrap text-xs leading-5 text-slate-400">
                      {msg.naiveComparison.answer}
                    </p>
                  </div>
                )}
              </div>
            ))
          )}
          {isLoading && (
            <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-400">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
              Retrieving external memory, hybrid chunks, reranking, and verifying claims…
            </div>
          )}
        </div>

        {error && (
          <div role="alert" className="mx-5 mb-3 rounded-lg border border-rose-900 bg-rose-950/40 p-3 text-xs text-rose-300">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex gap-2 border-t border-slate-800 p-4">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Ask a follow-up or search your documents..."
            aria-label="Question"
            className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
          <button
            type="submit"
            disabled={isLoading || !query.trim()}
            className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-indigo-600 px-5 py-3 text-sm font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            Send
          </button>
        </form>
      </div>
    </section>
  );
};
