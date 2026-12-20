"use client";

import React, { useMemo, useState } from "react";
import { BarChart3, Clipboard, Download, FileUp, Play, Sparkles, Table2 } from "lucide-react";
import {
  EvaluationCase,
  EvaluationResponse,
  EvaluationSummary,
  EvaluationTurnPoint,
  runApplicationEvaluation,
  runBenchmarkSuite,
} from "@/lib/api";
import { Document } from "@/types/ingestion";

interface Props {
  document: Document | null;
  documentId: string | null;
}

const EXAMPLE = '{"id":"q1","turn_index":1,"query":"Enter a question answerable from the selected document","relevant_chunk_ids":["paste-a-relevant-chunk-id"],"gold_answer":"Enter the reference answer","gold_citation_ids":["paste-a-supporting-chunk-id"]}';

const PRIMARY_COLORS: Record<string, { bar: string; stroke: string; badge: string }> = {
  "Full-Context LLM (No Retrieval)": {
    bar: "bg-amber-500",
    stroke: "#f59e0b",
    badge: "border-amber-500/30 bg-amber-950/20 text-amber-300",
  },
  "Traditional Dense RAG": {
    bar: "bg-indigo-500",
    stroke: "#6366f1",
    badge: "border-indigo-500/30 bg-indigo-950/20 text-indigo-300",
  },
  "Hybrid + Rerank + External Memory": {
    bar: "bg-emerald-500",
    stroke: "#10b981",
    badge: "border-emerald-500/30 bg-emerald-950/20 text-emerald-300",
  },
};

function parseCases(text: string): EvaluationCase[] {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("Add at least one annotated query first.");
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    parsed = trimmed.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
  }
  const cases = Array.isArray(parsed) ? parsed : [parsed];
  if (!cases.length || cases.length > 100) throw new Error("Provide between 1 and 100 queries.");
  cases.forEach((item, index) => {
    if (!item || typeof item.query !== "string" || !Array.isArray(item.relevant_chunk_ids)) {
      throw new Error(`Query ${index + 1} needs a query string and relevant_chunk_ids array.`);
    }
  });
  return cases as EvaluationCase[];
}

function csvCell(value: unknown): string {
  const text = value == null ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

function downloadFile(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
}

function fmtPct(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function fmtNum(value: number | null | undefined, digits = 1): string {
  if (value == null || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

export function EvaluationWorkbench({ document: selectedDocument, documentId }: Props) {
  const [dataset, setDataset] = useState("");
  const [provider, setProvider] = useState("offline");
  const [modelName, setModelName] = useState("");
  const [generateAnswers, setGenerateAnswers] = useState(true);
  const [contextBudgets, setContextBudgets] = useState("500,1000,1500");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluationResponse | null>(null);
  const [selectedQuery, setSelectedQuery] = useState(0);

  const readyChunks = selectedDocument?.chunks ?? [];
  const primarySummaries: EvaluationSummary[] = useMemo(() => {
    if (!result) return [];
    if (result.primary_comparison?.length) return result.primary_comparison;
    return result.summaries.filter((s) =>
      ["Full-Context LLM (No Retrieval)", "Traditional Dense RAG", "Hybrid + Rerank + External Memory"].includes(s.method)
    );
  }, [result]);

  const queryIds = useMemo(
    () => Array.from(new Set(result?.per_query.map((row) => row.query_id) ?? [])),
    [result]
  );
  const currentRows = useMemo(
    () => result?.per_query.filter((row) => row.query_id === queryIds[selectedQuery]) ?? [],
    [result, queryIds, selectedQuery]
  );

  const addExample = () => setDataset((prev) => (prev ? `${prev.trimEnd()}\n${EXAMPLE}` : EXAMPLE));
  const loadFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) setDataset(await file.text());
    event.target.value = "";
  };

  const runCustom = async () => {
    setError(null);
    setResult(null);
    try {
      const cases = parseCases(dataset).map((item) => ({
        ...item,
        document_id: item.document_id || (documentId && documentId !== "all" ? documentId : undefined),
      }));
      const budgets = contextBudgets.split(",").map((value) => Number(value.trim())).filter(Number.isFinite);
      if (!budgets.length || budgets.length > 5 || budgets.some((value) => value < 100 || value > 8000) || new Set(budgets).size !== budgets.length) {
        throw new Error("Enter 1–5 unique context budgets between 100 and 8000 tokens, separated by commas.");
      }
      setRunning(true);
      setResult(
        await runApplicationEvaluation({
          cases,
          provider,
          model_name: modelName.trim() || undefined,
          generate_answers: generateAnswers,
          context_budgets: budgets,
          disable_cache: true,
        })
      );
      setSelectedQuery(0);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to run the evaluation.");
    } finally {
      setRunning(false);
    }
  };

  const runPresetSuite = async () => {
    setError(null);
    setResult(null);
    try {
      setRunning(true);
      setResult(
        await runBenchmarkSuite({
          provider,
          model_name: modelName.trim() || undefined,
          max_token_budget: 1200,
          disable_cache: true,
        })
      );
      setSelectedQuery(0);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to run benchmark suite.");
    } finally {
      setRunning(false);
    }
  };

  const exportCsv = () => {
    if (!result?.per_query.length) return;
    const columns = Object.keys(result.per_query[0]);
    const content = [
      columns.map(csvCell).join(","),
      ...result.per_query.map((row) => columns.map((key) => csvCell(row[key])).join(",")),
    ].join("\r\n");
    downloadFile("application-evaluation-per-query.csv", content, "text/csv;charset=utf-8");
  };

  const exportLatex = () => {
    if (!result) return;
    const esc = (value: string) => value.replaceAll("&", "\\&").replaceAll("_", "\\_");
    const fmt = (value: unknown) => (typeof value === "number" ? value.toFixed(3) : "--");
    const lines = [
      "\\begin{table*}[t]",
      "\\centering",
      "\\caption{Comparative evaluation across retrieval, faithfulness, tokens, and latency (caching disabled)}",
      "\\begin{tabular}{lrrrrrrrr}",
      "\\toprule Method & Correctness & Ctx Prec & Ctx Rec & Faithfulness & Attribution & Median ms & Input tokens & Cache Hit \\\\",
      "\\midrule",
      ...result.summaries.map(
        (row) =>
          `${esc(row.method)} & ${fmt(row.answer_correctness ?? row.qa_f1)} & ${fmt(row.context_precision)} & ${fmt(row.context_recall ?? row.recall_at_10)} & ${fmt(row.faithfulness_score)} & ${fmt(row.attribution_score)} & ${fmt(row.median_end_to_end_latency_ms)} & ${fmt(row.mean_input_tokens)} & ${fmt(row.cache_hit_rate)} \\\\`
      ),
      "\\bottomrule",
      "\\end{tabular}",
      "\\end{table*}",
    ];
    downloadFile("application-evaluation-table.tex", lines.join("\n"), "application/x-tex");
  };

  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 sm:p-7">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="rounded-xl bg-cyan-500/10 p-3 text-cyan-300">
              <Table2 className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-xl font-semibold text-white">Evaluation Dashboard</h2>
              <p className="mt-1 max-w-3xl text-sm leading-6 text-slate-400">
                Compare Full-Context LLM (no retrieval), Traditional Dense RAG, and Hybrid Retrieval + Reranking + External Memory across increasing context lengths and conversation turns. Response caching is disabled during evaluation for fair comparison.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={runPresetSuite}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-60"
          >
            <Sparkles className="h-4 w-4" />
            {running ? "Running suite…" : "Run 3-Way Multi-Turn Suite"}
          </button>
        </div>

        <div className="mt-6 grid gap-5 lg:grid-cols-[minmax(0,1fr)_300px]">
          <div>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="eval-jsonl" className="text-sm font-medium text-slate-200">
                Custom annotated query set (JSON or JSONL)
              </label>
              <div className="flex gap-2">
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800">
                  <FileUp className="h-3.5 w-3.5" /> Import file
                  <input type="file" accept=".json,.jsonl,.txt,application/json" onChange={loadFile} className="hidden" />
                </label>
                <button
                  type="button"
                  onClick={addExample}
                  className="rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  Insert example
                </button>
              </div>
            </div>
            <textarea
              id="eval-jsonl"
              value={dataset}
              onChange={(event) => setDataset(event.target.value)}
              spellCheck={false}
              placeholder={EXAMPLE}
              className="min-h-44 w-full resize-y rounded-xl border border-slate-700 bg-slate-950 p-4 font-mono text-xs leading-5 text-slate-200 outline-none focus:border-cyan-500"
            />
            <p className="mt-2 text-xs leading-5 text-slate-500">
              Use the 1-click Multi-Turn Suite above or paste JSON/JSONL cases with <code>query</code>, <code>relevant_chunk_ids</code>, optional <code>turn_index</code>, <code>gold_answer</code>, and <code>gold_citation_ids</code>.
            </p>
          </div>

          <aside className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Evaluation LLM Provider (identical across approaches)
              </label>
              <select
                value={provider}
                onChange={(event) => setProvider(event.target.value)}
                disabled={!generateAnswers}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200"
              >
                <option value="offline">Offline grounded</option>
                <option value="fallback">Auto-Fallback Cascade</option>
                <option value="gemini">Gemini</option>
                <option value="groq">Groq</option>
                <option value="openai">OpenAI</option>
                <option value="openrouter">OpenRouter</option>
                <option value="ollama">Ollama</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Model override (optional)
              </label>
              <input
                type="text"
                value={modelName}
                onChange={(event) => setModelName(event.target.value)}
                placeholder="Default provider model"
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200"
              />
            </div>

            <label className="flex items-start gap-2 text-xs leading-5 text-slate-300">
              <input
                type="checkbox"
                checked={generateAnswers}
                onChange={(event) => setGenerateAnswers(event.target.checked)}
                className="mt-1 accent-cyan-500"
              />
              Generate answers for Correctness, Faithfulness & Tokens
            </label>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Context budgets (tokens)
              </label>
              <input
                type="text"
                value={contextBudgets}
                onChange={(event) => setContextBudgets(event.target.value)}
                placeholder="500,1000,1500"
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200"
              />
            </div>

            <button
              type="button"
              onClick={runCustom}
              disabled={running}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-cyan-500 disabled:cursor-wait disabled:opacity-60"
            >
              <Play className="h-4 w-4" />
              {running ? "Evaluating…" : "Run custom dataset"}
            </button>
          </aside>
        </div>

        {readyChunks.length > 0 && (
          <div className="mt-5 rounded-xl border border-slate-800 bg-slate-950/50 p-4">
            <div className="mb-2 flex items-center justify-between gap-2">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                Chunk IDs in selected document · {readyChunks.length}
              </p>
              <span className="text-xs text-slate-500">Click to copy an ID</span>
            </div>
            <div className="flex max-h-24 flex-wrap gap-2 overflow-y-auto">
              {readyChunks.slice(0, 80).map((chunk) => (
                <button
                  key={chunk.id}
                  type="button"
                  title={chunk.content.slice(0, 180)}
                  onClick={() => navigator.clipboard?.writeText(chunk.id)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900 px-2 py-1 font-mono text-[10px] text-cyan-300 hover:border-cyan-700"
                >
                  <Clipboard className="h-3 w-3" />
                  {chunk.id}
                </button>
              ))}
            </div>
          </div>
        )}

        {error && (
          <div role="alert" className="mt-4 rounded-lg border border-rose-500/30 bg-rose-950/30 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}
      </section>

      {result && (
        <>
          {/* Primary 3-Way Approach Comparison Cards */}
          {primarySummaries.length > 0 && (
            <section className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <BarChart3 className="h-5 w-5 text-emerald-400" />
                  <h3 className="text-base font-semibold text-white">
                    3-Way Approach Comparison (7 Core Metrics)
                  </h3>
                </div>
                {result.cache_telemetry && (
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="rounded-full border border-emerald-500/30 bg-emerald-950/30 px-3 py-1 text-emerald-300">
                      Eval Cache: {result.cache_telemetry.caching_disabled_during_eval ? "Disabled (0.0%)" : "Enabled"}
                    </span>
                    <span className="rounded-full border border-cyan-500/30 bg-cyan-950/30 px-3 py-1 text-cyan-300">
                      Probe Cache Hit Rate: {fmtPct(result.cache_telemetry.probe_hit_rate)} · Invalidation:{" "}
                      {result.cache_telemetry.invalidation_verified ? "Verified" : "Pending"}
                    </span>
                  </div>
                )}
              </div>

              <div className="grid gap-4 lg:grid-cols-3">
                {primarySummaries.map((row) => {
                  const style = PRIMARY_COLORS[row.method] || PRIMARY_COLORS["Traditional Dense RAG"];
                  return (
                    <article
                      key={row.method}
                      className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${style.badge}`}>
                          {row.method}
                        </span>
                        <span className="text-xs text-slate-400">{row.queries} turns</span>
                      </div>

                      <div className="grid grid-cols-2 gap-2.5 text-xs">
                        <MetricPill label="Answer Correctness" value={fmtPct(row.answer_correctness ?? row.qa_f1)} />
                        <MetricPill label="Faithfulness" value={fmtPct(row.faithfulness_score)} />
                        <MetricPill label="Context Precision" value={fmtPct(row.context_precision)} />
                        <MetricPill label="Context Recall" value={fmtPct(row.context_recall ?? row.recall_at_10)} />
                        <MetricPill label="Attribution" value={fmtPct(row.attribution_score)} />
                        <MetricPill label="Input Tokens" value={fmtNum(row.mean_input_tokens, 0)} />
                        <MetricPill label="Median Latency" value={`${fmtNum(row.median_end_to_end_latency_ms, 1)} ms`} />
                        <MetricPill label="Eval Cache Hit" value={fmtPct(row.cache_hit_rate)} />
                      </div>
                    </article>
                  );
                })}
              </div>

              {/* Visual Bar Charts + Turn/Context-Length Progression */}
              <div className="grid gap-4 lg:grid-cols-2">
                <ComparisonBarCard
                  title="Quality & Grounding (%)"
                  rows={primarySummaries}
                  metrics={[
                    { key: "answer_correctness", label: "Answer Correctness" },
                    { key: "context_precision", label: "Context Precision" },
                    { key: "context_recall", label: "Context Recall" },
                    { key: "faithfulness_score", label: "Faithfulness" },
                  ]}
                />
                <TokenAndContextProgression
                  points={result.by_turn ?? []}
                />
              </div>
            </section>
          )}

          {/* Aggregate Table */}
          <section className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/60">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 p-5">
              <div>
                <h3 className="font-semibold text-white">Full Method & Ablation Breakdown</h3>
                <p className="mt-1 text-xs text-slate-400">
                  Identical dataset and model configuration across all methods.
                </p>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={exportCsv}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> Per-query CSV
                </button>
                <button
                  type="button"
                  onClick={exportLatex}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" /> LaTeX Table
                </button>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[1150px] text-left text-xs">
                <thead className="bg-slate-950/70 text-slate-400">
                  <tr>
                    {[
                      "Method",
                      "Correctness",
                      "Ctx Precision",
                      "Ctx Recall",
                      "Faithfulness",
                      "Attribution",
                      "MRR@10",
                      "nDCG@10",
                      "Median ms",
                      "Input Tokens",
                      "Cache Hit",
                    ].map((x) => (
                      <th key={x} className="px-3 py-3 font-medium">
                        {x}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.summaries.map((row) => (
                    <tr
                      key={row.method}
                      className={`border-t border-slate-800 ${
                        row.is_primary_comparison ? "bg-cyan-950/15" : ""
                      }`}
                    >
                      <td className="whitespace-nowrap px-3 py-3 font-medium text-slate-200">
                        {row.method}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.answer_correctness ?? row.qa_f1, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.context_precision, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.context_recall ?? row.recall_at_10, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.faithfulness_score, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.attribution_score, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.mrr_at_10, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.ndcg_at_10, 3)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.median_end_to_end_latency_ms, 1)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtNum(row.mean_input_tokens, 0)}
                      </td>
                      <td className="px-3 py-3 tabular-nums text-slate-300">
                        {fmtPct(row.cache_hit_rate)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Per-Query Inspector */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-semibold text-white">Per-turn answers & token usage</h3>
                <p className="mt-1 text-xs text-slate-400">
                  Inspect answers, citations, faithfulness, and input tokens across turns.
                </p>
              </div>
              <select
                value={selectedQuery}
                onChange={(event) => setSelectedQuery(Number(event.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
              >
                {queryIds.map((id, index) => (
                  <option key={`${id}-${index}`} value={index}>
                    {String(id)}
                  </option>
                ))}
              </select>
            </div>
            <p className="mb-4 rounded-lg bg-slate-950 p-3 text-sm text-slate-200">
              {currentRows[0]?.query}
            </p>
            <div className="grid gap-3 lg:grid-cols-3">
              {currentRows
                .filter((r) => PRIMARY_COLORS[r.method])
                .map((row) => (
                  <article key={row.method} className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                    <div className="flex justify-between gap-2">
                      <h4 className="text-xs font-semibold text-cyan-200">{row.method}</h4>
                      <span className="text-[11px] text-slate-400">
                        {row.input_tokens ?? 0} tok · {fmtNum(row.latency_ms, 0)} ms
                      </span>
                    </div>
                    <p className="mt-3 whitespace-pre-wrap text-xs leading-5 text-slate-300">
                      {row.answer || "No answer generated."}
                    </p>
                  </article>
                ))}
            </div>
          </section>

          <p className="text-xs leading-5 text-slate-500">
            {result.notes.caching} {result.notes.qa} {result.notes.statistics}
          </p>
        </>
      )}
    </div>
  );
}

function MetricPill({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2">
      <p className="text-[10px] text-slate-400">{label}</p>
      <p className="mt-0.5 text-sm font-semibold text-slate-100">{value}</p>
    </div>
  );
}

function ComparisonBarCard({
  title,
  rows,
  metrics,
}: {
  title: string;
  rows: EvaluationSummary[];
  metrics: { key: keyof EvaluationSummary; label: string }[];
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
      <h4 className="text-sm font-semibold text-white">{title}</h4>
      <div className="space-y-4">
        {metrics.map((m) => (
          <div key={String(m.key)} className="space-y-1.5">
            <p className="text-xs font-medium text-slate-300">{m.label}</p>
            {rows.map((row) => {
              const raw = Number(row[m.key] ?? 0);
              const pct = Math.max(0, Math.min(100, raw * 100));
              const style = PRIMARY_COLORS[row.method] || PRIMARY_COLORS["Traditional Dense RAG"];
              return (
                <div key={`${String(m.key)}-${row.method}`} className="flex items-center gap-2 text-[11px]">
                  <span className="w-44 truncate text-slate-400">{row.method}</span>
                  <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
                    <div className={`h-full rounded-full ${style.bar}`} style={{ width: `${pct}%` }} />
                  </div>
                  <span className="w-12 text-right font-mono text-slate-300">{pct.toFixed(0)}%</span>
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

function TokenAndContextProgression({ points }: { points: EvaluationTurnPoint[] }) {
  const methods = Object.keys(PRIMARY_COLORS);
  const turns = Array.from(new Set(points.map((p) => p.turn_index))).sort((a, b) => a - b);
  const maxTokens = Math.max(100, ...points.map((p) => p.input_tokens ?? 0));

  if (!points.length || !turns.length) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 text-xs text-slate-400">
        Turn progression chart will appear once multi-turn results are available.
      </div>
    );
  }

  const width = 460;
  const height = 210;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xForTurn = (turn: number) => {
    if (turns.length <= 1) return padL + plotW / 2;
    const idx = turns.indexOf(turn);
    return padL + (idx / (turns.length - 1)) * plotW;
  };
  const yForTokens = (tokens: number) => padT + plotH - (tokens / maxTokens) * plotH;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-semibold text-white">
          Input Token Consumption Across Turns & Context Growth
        </h4>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9" fill="#94a3b8">
                {Math.round(maxTokens * frac)}
              </text>
            </g>
          );
        })}
        {turns.map((turn) => {
          const sample = points.find((p) => p.turn_index === turn);
          return (
            <text
              key={turn}
              x={xForTurn(turn)}
              y={height - 6}
              textAnchor="middle"
              fontSize="9"
              fill="#94a3b8"
            >
              T{turn} ({sample?.context_length_tokens ?? 0}t)
            </text>
          );
        })}
        {methods.map((method) => {
          const mPts = points
            .filter((p) => p.method === method && p.input_tokens != null)
            .sort((a, b) => a.turn_index - b.turn_index);
          if (!mPts.length) return null;
          const pathD = mPts
            .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xForTurn(p.turn_index)} ${yForTokens(p.input_tokens ?? 0)}`)
            .join(" ");
          const stroke = PRIMARY_COLORS[method].stroke;
          return (
            <g key={method}>
              <path d={pathD} fill="none" stroke={stroke} strokeWidth="2.5" />
              {mPts.map((p) => (
                <circle
                  key={`${method}-${p.query_id}-${p.turn_index}`}
                  cx={xForTurn(p.turn_index)}
                  cy={yForTokens(p.input_tokens ?? 0)}
                  r="3.5"
                  fill={stroke}
                />
              ))}
            </g>
          );
        })}
      </svg>
      <div className="flex flex-wrap gap-3 text-[11px]">
        {methods.map((method) => (
          <div key={method} className="flex items-center gap-1.5 text-slate-300">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: PRIMARY_COLORS[method].stroke }} />
            <span>{method}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
