"use client";

import React from "react";
import { Activity, Database, User } from "lucide-react";
import { CacheStatsResponse } from "@/lib/api";
import { HealthStatus } from "@/types/ingestion";

interface NavbarProps {
  backendHealth: HealthStatus | null;
  healthError: boolean;
  userId: string;
  onChangeUserId: (userId: string) => void;
  cacheStats?: CacheStatsResponse | null;
}

const PRESET_USERS = ["default_user", "researcher_a", "researcher_b"];

export const Navbar: React.FC<NavbarProps> = ({
  backendHealth,
  healthError,
  userId,
  onChangeUserId,
  cacheStats,
}) => {
  const hitRatePct = cacheStats
    ? `${(cacheStats.combined.hit_rate * 100).toFixed(0)}%`
    : "0%";

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800 bg-slate-900/90 px-4 py-3 backdrop-blur-md sm:px-6">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-sm font-semibold tracking-tight text-white sm:text-base">
            Context Degradation Mitigation Studio
          </h1>
          <p className="text-[11px] text-slate-400">
            Hybrid Retrieval · Cross-Encoder Rerank · External Memory
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-300">
            <User className="h-3.5 w-3.5 text-indigo-400" />
            <span className="text-slate-400">User:</span>
            <select
              aria-label="Workspace user isolation"
              value={PRESET_USERS.includes(userId) ? userId : "default_user"}
              onChange={(event) => onChangeUserId(event.target.value)}
              className="bg-transparent text-xs font-medium text-slate-100 focus:outline-none"
            >
              {PRESET_USERS.map((preset) => (
                <option key={preset} value={preset} className="bg-slate-900 text-slate-100">
                  {preset}
                </option>
              ))}
            </select>
          </div>

          {cacheStats && (
            <div
              title={`Cache hits: ${cacheStats.combined.hits}, misses: ${cacheStats.combined.misses}, invalidations: ${cacheStats.combined.invalidations}`}
              className="flex items-center gap-1.5 rounded-full border border-cyan-500/30 bg-cyan-950/30 px-3 py-1 text-xs font-medium text-cyan-300"
            >
              <Database className="h-3.5 w-3.5" />
              Cache Hit: {hitRatePct}
            </div>
          )}

          {backendHealth ? (
            <div className="flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-950/40 px-3 py-1 text-xs font-medium text-emerald-400">
              <span className="h-2 w-2 animate-ping rounded-full bg-emerald-400" />
              Connected
            </div>
          ) : healthError ? (
            <div className="flex items-center gap-2 rounded-full border border-rose-500/30 bg-rose-950/40 px-3 py-1 text-xs font-medium text-rose-400">
              <span className="h-2 w-2 rounded-full bg-rose-400" />
              Backend unavailable
            </div>
          ) : (
            <div className="flex items-center gap-2 rounded-full bg-slate-800 px-3 py-1 text-xs font-medium text-slate-400">
              <Activity className="h-3.5 w-3.5 animate-spin text-slate-400" />
              Connecting...
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
