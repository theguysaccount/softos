import { useEffect, useState } from "react";
import {
  ArrowRight,
  CalendarClock,
  Check,
  CheckSquare,
  Cpu,
  Database,
  FileClock,
  FolderGit2,
  FolderPlus,
  GitBranch,
  Layers,
  Loader2,
  Moon,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Vault,
  X,
  Zap,
} from "lucide-react";
import {
  apiGet,
  apiPost,
  formatRelativeTime,
  isClusterNodeHealthy,
  type HomePayload,
  type MorningBriefing,
  type MorningBriefingDoc,
  type MorningBriefingRepo,
  type MorningBriefingTodo,
  type NormalizedClusterInfo,
  type ProactiveCard,
  type StatusPayload,
  type SuggestedSource,
} from "../api";

interface Props {
  status: StatusPayload;
  clusterInfo: NormalizedClusterInfo;
  onJumpConvo: (prompt?: string) => void;
  onJumpTab: (tab: "home" | "convo" | "map" | "dream" | "rings" | "drive") => void;
  onOpenAppliance: () => void;
  onStatusRefresh: () => void;
}

function normalizeBriefing(b: MorningBriefing | null | undefined) {
  if (!b) return null;
  const recentDocs: MorningBriefingDoc[] =
    b.recent_docs || b.modified_files || b.recent_files || [];
  const rawTodos: MorningBriefingTodo[] = [
    ...(b.upcoming_due_dates || []),
    ...(b.open_todos || b.todos || b.due_dates || []),
  ];
  const seenTodo = new Set<string>();
  const openTodos: MorningBriefingTodo[] = [];
  for (const t of rawTodos) {
    const key = `${t.text || t.title || ""}|${t.due || t.due_date || ""}|${t.path || ""}`;
    if (!seenTodo.has(key)) {
      seenTodo.add(key);
      openTodos.push(t);
    }
  }
  const dirtyRepos: MorningBriefingRepo[] =
    b.dirty_repos || b.dirty_git_repos || [];
  const latestDream = b.latest_dream || b.dream_delta || null;
  const pendingMemories =
    typeof b.pending_dream_count === "number"
      ? b.pending_dream_count
      : typeof b.pending_memories === "number"
      ? b.pending_memories
      : typeof b.undreamed_turns === "number"
      ? b.undreamed_turns
      : 0;

  const hasContent =
    recentDocs.length > 0 ||
    openTodos.length > 0 ||
    dirtyRepos.length > 0 ||
    Boolean(latestDream) ||
    pendingMemories > 0;

  return {
    recentDocs,
    openTodos,
    dirtyRepos,
    latestDream,
    pendingMemories,
    activeAdapterName: b.active_adapter_name || null,
    hasContent,
    generatedAt: b.generated_at,
  };
}

function kindBadgeLabel(kind: string): string {
  const k = (kind || "").toLowerCase();
  if (k.includes("obsidian")) return "OBSIDIAN";
  if (k.includes("git")) return "GIT REPO";
  if (k.includes("note")) return "NOTES";
  return "LOCAL DIR";
}

export function HomeView({
  status,
  clusterInfo,
  onJumpConvo,
  onJumpTab,
  onOpenAppliance,
  onStatusRefresh,
}: Props) {
  const [cards, setCards] = useState<ProactiveCard[]>([]);
  const [briefing, setBriefing] = useState<MorningBriefing | null>(null);
  const [suggestedSources, setSuggestedSources] = useState<SuggestedSource[]>([]);
  const [attachingPath, setAttachingPath] = useState<string | null>(null);
  const [attachedPaths, setAttachedPaths] = useState<Record<string, boolean>>({});
  const [attachErr, setAttachErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [quickPrompt, setQuickPrompt] = useState("");

  async function loadHome() {
    setLoading(true);
    try {
      const data = await apiGet<HomePayload>("/api/home");
      setCards(data.cards || []);
      setBriefing(data.briefing ?? status.morning_briefing ?? null);
      if (Array.isArray(data.suggested_sources)) {
        setSuggestedSources(data.suggested_sources);
      } else {
        apiGet<{ suggestions?: SuggestedSource[]; sources?: SuggestedSource[] } | SuggestedSource[]>(
          "/api/sources/suggestions"
        )
          .then((res) => {
            if (Array.isArray(res)) setSuggestedSources(res);
            else setSuggestedSources(res.suggestions || res.sources || []);
          })
          .catch(() => {});
      }
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHome();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function dismiss(id: string) {
    await apiPost(`/api/home/cards/${id}/dismiss`);
    setCards((prev) => prev.filter((c) => c.id !== id));
  }

  async function attachSuggested(src: SuggestedSource) {
    if (attachingPath) return;
    setAttachErr(null);
    setAttachingPath(src.path);
    try {
      await apiPost("/api/sources", { path: src.path, name: src.name });
      setAttachedPaths((prev) => ({ ...prev, [src.path]: true }));
      await loadHome();
      onStatusRefresh();
    } catch (e: any) {
      setAttachErr(e.message || `Failed to attach ${src.name}`);
    } finally {
      setAttachingPath(null);
    }
  }

  const hw = status.hardware;
  const eng = status.engine;
  const counts = status.counts;
  const airGapped = Boolean(status.settings.air_gapped);

  const ramUsedPct = Math.min(
    100,
    Math.max(
      0,
      typeof hw.memory_percent === "number" && hw.memory_percent > 0
        ? hw.memory_percent
        : hw.total_ram_gb > 0
        ? ((hw.total_ram_gb - hw.available_ram_gb) / hw.total_ram_gb) * 100
        : 0
    )
  );
  const cpuPct = Math.min(100, Math.max(0, Number(hw.cpu_percent || 0)));
  const ramBarColor =
    ramUsedPct >= 88 ? "bg-[#FF5E5B]" : ramUsedPct >= 72 ? "bg-[#FFC857]" : "bg-[#45F3FF]";
  const cpuBarColor =
    cpuPct >= 85 ? "bg-[#FF5E5B]" : cpuPct >= 60 ? "bg-[#FFC857]" : "bg-emerald-400";

  const normBriefing = normalizeBriefing(briefing);

  const visibleSuggestions = suggestedSources.filter(
    (s) => !s.already_watched && !s.watched
  );

  return (
    <div className="mx-auto max-w-6xl space-y-5 px-4 py-6 sm:px-6">
      {/* Hero Appliance Header + Quick Launcher */}
      <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-5 sm:p-6">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div className="min-w-0">
            <div className="mb-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] uppercase tracking-widest text-[#45F3FF]">
              <span className="inline-block h-1.5 w-1.5 bg-[#45F3FF]" />
              <span>24/7 Local Intelligence · {hw.hostname}</span>
              {clusterInfo.isMultiNode ? (
                <button
                  type="button"
                  onClick={onOpenAppliance}
                  className="inline-flex items-center gap-1.5 rounded-[2px] border border-[#45F3FF]/60 bg-[#45F3FF]/10 px-2 py-0.5 font-mono text-[10px] font-medium tracking-wider text-[#45F3FF] tabular-nums transition hover:bg-[#45F3FF]/20"
                >
                  <Layers className="h-3 w-3" />
                  CLUSTER: {clusterInfo.activeNodeCount} NODES · {clusterInfo.pooledMemoryGb} GB POOLED · {clusterInfo.unlockedModelClass} TIER
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onOpenAppliance}
                  className="inline-flex items-center gap-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-0.5 font-mono text-[10px] tracking-wider text-zinc-400 tabular-nums transition hover:border-[#45F3FF]/50 hover:text-[#45F3FF]"
                >
                  SINGLE NODE · {hw.total_ram_gb} GB · {clusterInfo.unlockedModelClass} TIER
                </button>
              )}
            </div>
            <h1 className="font-display text-2xl font-semibold text-zinc-50 sm:text-3xl">
              Shaped by you, on hardware you already own.
            </h1>
            <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-zinc-400">
              <span className="truncate">
                {hw.accelerator_name} · {hw.total_ram_gb} GB{" "}
                {hw.unified_memory ? "Unified Memory" : "RAM"} ·{" "}
                <span className="font-mono text-zinc-300">{eng.active_model_name}</span>
              </span>
              {eng.active_adapter ? (
                <span className="inline-flex whitespace-nowrap rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1.5 py-0.5 font-mono text-[11px] text-[#FFC857]">
                  LoRA {eng.active_adapter.name}
                </span>
              ) : (
                <span className="inline-flex whitespace-nowrap rounded-[2px] border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[11px] text-zinc-400">
                  Frozen Base Weights
                </span>
              )}
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <button
              onClick={loadHome}
              className="flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-1.5 font-mono text-xs text-zinc-300 transition hover:border-zinc-600 hover:text-white"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
            <button
              onClick={onOpenAppliance}
              className="flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-1.5 font-mono text-xs text-[#45F3FF] transition hover:border-[#45F3FF]/60"
            >
              {clusterInfo.isMultiNode ? (
                <Layers className="h-3.5 w-3.5" />
              ) : (
                <Cpu className="h-3.5 w-3.5" />
              )}
              {clusterInfo.isMultiNode
                ? `Silicon Mesh (${clusterInfo.activeNodeCount})`
                : "Silicon Mesh & Pairing"}
            </button>
          </div>
        </div>

        {/* Direct Ask Bar */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (quickPrompt.trim()) {
              onJumpConvo(quickPrompt.trim());
              setQuickPrompt("");
            }
          }}
          className="mt-5 flex flex-col gap-2 sm:flex-row"
        >
          <input
            type="text"
            value={quickPrompt}
            onChange={(e) => setQuickPrompt(e.target.value)}
            placeholder="Ask your local machine anything, search your files, or teach it a new preference..."
            className="min-w-0 flex-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 outline-none focus:border-[#45F3FF]"
          />
          <button
            type="submit"
            className="flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-5 py-2.5 font-mono text-xs font-medium uppercase tracking-wider text-[#45F3FF] transition hover:bg-[#45F3FF]/20"
          >
            Enter Convo
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </form>
      </div>

      {/* Live Measured Hardware & Silicon Telemetry Strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {/* Silicon Headroom + Live RAM & CPU Bars */}
        <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
          <div className="flex items-center justify-between gap-2 font-mono text-[11px] uppercase text-zinc-500">
            <span className="truncate">
              {clusterInfo.isMultiNode ? "Pooled Silicon Mesh" : "Silicon Utilization"}
            </span>
            {clusterInfo.isMultiNode ? (
              <Layers className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
            ) : (
              <Cpu className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
            )}
          </div>
          {clusterInfo.isMultiNode ? (
            <div className="mt-2 flex items-baseline justify-between gap-2 font-mono tabular-nums">
              <span className="whitespace-nowrap text-lg font-semibold text-[#45F3FF]">
                {clusterInfo.pooledMemoryGb} GB Pooled
              </span>
              <span className="whitespace-nowrap text-[11px] text-zinc-400">
                {clusterInfo.activeNodeCount} nodes · {clusterInfo.unlockedModelClass}
              </span>
            </div>
          ) : (
            <div className="mt-2 flex items-baseline justify-between gap-2 font-mono tabular-nums">
              <span className="whitespace-nowrap text-lg font-semibold text-zinc-100">
                {hw.available_ram_gb} / {hw.total_ram_gb} GB
              </span>
              <span className="whitespace-nowrap text-[11px] text-zinc-400">
                free
              </span>
            </div>
          )}

          <div className="mt-2.5 space-y-1.5">
            <div>
              <div className="mb-0.5 flex items-center justify-between font-mono text-[10px] tabular-nums text-zinc-400">
                <span className="whitespace-nowrap">RAM Pressure</span>
                <span className="whitespace-nowrap text-zinc-200">{ramUsedPct.toFixed(0)}%</span>
              </div>
              <div className="h-1 w-full bg-zinc-900">
                <div
                  className={`h-full transition-all duration-300 ${ramBarColor}`}
                  style={{ width: `${ramUsedPct}%` }}
                />
              </div>
            </div>
            <div>
              <div className="mb-0.5 flex items-center justify-between font-mono text-[10px] tabular-nums text-zinc-400">
                <span className="whitespace-nowrap">CPU Load · {hw.preferred_backend}</span>
                <span className="whitespace-nowrap text-zinc-200">{cpuPct.toFixed(0)}%</span>
              </div>
              <div className="h-1 w-full bg-zinc-900">
                <div
                  className={`h-full transition-all duration-300 ${cpuBarColor}`}
                  style={{ width: `${cpuPct}%` }}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Local Decode Speed */}
        <div className="flex flex-col justify-between rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
          <div>
            <div className="flex items-center justify-between gap-2 font-mono text-[11px] uppercase text-zinc-500">
              <span className="truncate">Local Decode Speed</span>
              <Zap className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
            </div>
            <div className="mt-2 whitespace-nowrap font-mono text-xl font-semibold text-zinc-100 tabular-nums">
              {eng.last_metrics?.decode_tps ? `${eng.last_metrics.decode_tps} tok/s` : "Ready"}
            </div>
          </div>
          <div className="mt-2 space-y-1 font-mono text-[11px] text-zinc-400 tabular-nums">
            <div className="truncate">
              {eng.last_metrics?.prefill_tps
                ? `Prefill ${eng.last_metrics.prefill_tps} tok/s · ${eng.last_metrics.peak_memory_gb} GB`
                : "Run first prompt to measure"}
            </div>
            <div className="truncate text-[10px] text-zinc-500">
              {clusterInfo.isMultiNode
                ? `Mesh Tier: ${clusterInfo.unlockedModelClass} (${clusterInfo.activeNodeCount} shards)`
                : `Tier: ${hw.tier.label}`}
            </div>
          </div>
        </div>

        {/* World Map & Dream */}
        <div className="flex flex-col justify-between rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
          <div>
            <div className="flex items-center justify-between gap-2 font-mono text-[11px] uppercase text-zinc-500">
              <span className="truncate">World Map &amp; Dream</span>
              <Moon className="h-3.5 w-3.5 shrink-0 text-[#FFC857]" />
            </div>
            <div className="mt-2 whitespace-nowrap font-mono text-xl font-semibold text-zinc-100 tabular-nums">
              {counts.documents || 0} docs · {counts.adapters || 0} LoRA
            </div>
          </div>
          <div className="mt-2 space-y-1 font-mono text-[11px] text-zinc-400 tabular-nums">
            <div className="truncate">
              {counts.entities || 0} nodes · {counts.dream_examples || 0} queued
            </div>
            <div className="truncate text-[10px] text-zinc-500">
              {counts.sources || 0} watched folder{counts.sources === 1 ? "" : "s"}
            </div>
          </div>
        </div>

        {/* Privacy & Power */}
        <div className="flex flex-col justify-between rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
          <div>
            <div className="flex items-center justify-between gap-2 font-mono text-[11px] uppercase text-zinc-500">
              <span className="truncate">Privacy &amp; Power</span>
              {airGapped ? (
                <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
              ) : (
                <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-[#FFC857]" />
              )}
            </div>
            <div className="mt-2 whitespace-nowrap font-mono text-xl font-semibold tabular-nums">
              <span className={airGapped ? "text-emerald-400" : "text-[#FFC857]"}>
                {airGapped ? "AIR-GAPPED" : "HYBRID"}
              </span>
            </div>
          </div>
          <div className="mt-2 space-y-1 font-mono text-[11px] text-zinc-400 tabular-nums">
            <div className="truncate">
              {hw.on_ac_power ? "AC Power (Dream OK)" : `Battery ${hw.battery_percent ?? "?"}%`}
            </div>
            <div className="truncate text-[10px] text-zinc-500">
              {counts.network_blocked || 0} egress blocked · {hw.disk_free_gb} GB disk free
            </div>
          </div>
        </div>
      </div>

      {/* Live Multi-Node Mycelium Layer-Shard Strip (visible whenever 2+ silicon nodes are pooled) */}
      {clusterInfo.isMultiNode && (
        <div className="rounded-[2px] border border-[#45F3FF]/40 bg-[#0B0C10] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#45F3FF]">
              <Layers className="h-3.5 w-3.5" />
              Mycelium Layer-Sliced Silicon Mesh · {clusterInfo.activeNodeCount} Active Shards ·{" "}
              {clusterInfo.pooledMemoryGb} GB Pooled (Unlocks {clusterInfo.unlockedModelClass})
            </div>
            <button
              type="button"
              onClick={onOpenAppliance}
              className="font-mono text-[11px] text-[#45F3FF] transition hover:underline"
            >
              Manage Shards &amp; Rebalance →
            </button>
          </div>
          <div className="mt-2.5 flex h-7 w-full overflow-hidden rounded-[2px] border border-zinc-800 bg-[#050505]">
            {clusterInfo.shardPlan.map((node, idx) => {
              const healthy = isClusterNodeHealthy(node);
              const totalMem = clusterInfo.shardPlan.reduce(
                (s, n) => s + Number(n.effective_memory_gb ?? n.total_ram_gb ?? 1),
                0
              );
              const nodeMem = Number(node.effective_memory_gb ?? node.total_ram_gb ?? 1);
              const hasLayers =
                typeof node.layer_start === "number" &&
                typeof node.layer_end === "number" &&
                node.layer_end > node.layer_start;
              const pct =
                typeof node.share_pct === "number" && node.share_pct > 0
                  ? node.share_pct
                  : hasLayers && clusterInfo.totalLayers > 0
                  ? ((node.layer_end! - node.layer_start!) / clusterInfo.totalLayers) * 100
                  : totalMem > 0
                  ? (nodeMem / totalMem) * 100
                  : 100 / Math.max(1, clusterInfo.shardPlan.length);
              const palette =
                idx % 2 === 0
                  ? "bg-[#45F3FF]/18 text-[#45F3FF]"
                  : "bg-emerald-500/15 text-emerald-300";
              return (
                <div
                  key={node.node_id || idx}
                  style={{ width: `${Math.max(12, pct)}%` }}
                  className={`flex items-center justify-between gap-1.5 border-r border-zinc-800 px-2.5 font-mono text-[10px] tabular-nums last:border-r-0 ${
                    healthy ? palette : "bg-[#FF5E5B]/10 text-[#FF5E5B]"
                  }`}
                >
                  <span className="truncate font-medium">
                    N{idx + 1} {node.name || node.hostname || node.node_id}
                  </span>
                  <span className="shrink-0">
                    {hasLayers
                      ? `L${node.layer_start}–${node.layer_end! - 1} [${Math.round(pct)}%]`
                      : `${Math.round(pct)}%`}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* One-Click Detected Local Folders / Obsidian Vaults Strip */}
      {visibleSuggestions.length > 0 && (
        <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-zinc-300">
              <Vault className="h-3.5 w-3.5 text-[#45F3FF]" />
              Detected Local Folders &amp; Vaults ({visibleSuggestions.length})
            </div>
            <span className="font-mono text-[10px] text-zinc-500">
              Click once to attach &amp; index locally — zero cloud sync
            </span>
          </div>
          {attachErr && (
            <div className="mt-2 rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-2.5 py-1.5 font-mono text-[11px] text-[#FF5E5B]">
              {attachErr}
            </div>
          )}
          <div className="mt-3 flex flex-wrap gap-2">
            {visibleSuggestions.slice(0, 8).map((src) => {
              const isAttaching = attachingPath === src.path;
              const isDone = Boolean(attachedPaths[src.path]);
              const isObsidian = (src.kind || "").toLowerCase().includes("obsidian");
              const isGit = (src.kind || "").toLowerCase().includes("git");
              return (
                <button
                  key={src.path}
                  type="button"
                  disabled={isAttaching || isDone}
                  onClick={() => attachSuggested(src)}
                  title={src.path}
                  className={`group flex items-center gap-2 rounded-[2px] border px-3 py-1.5 text-left transition ${
                    isDone
                      ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-400"
                      : "border-zinc-800 bg-[#050505] text-zinc-200 hover:border-[#45F3FF]/60 hover:bg-[#45F3FF]/[0.06]"
                  }`}
                >
                  {isAttaching ? (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#45F3FF]" />
                  ) : isDone ? (
                    <Check className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  ) : isGit ? (
                    <FolderGit2 className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
                  ) : (
                    <FolderPlus className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
                  )}
                  <span className="font-mono text-xs font-medium">{src.name}</span>
                  <span
                    className={`rounded-[2px] border px-1 py-0.2 font-mono text-[9px] uppercase ${
                      isObsidian
                        ? "border-[#FFC857]/40 bg-[#FFC857]/10 text-[#FFC857]"
                        : "border-zinc-800 bg-zinc-900 text-zinc-400"
                    }`}
                  >
                    {kindBadgeLabel(src.kind)}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Grounded Local Daily Briefing Panel (shown cleanly when real data exists) */}
      {normBriefing && normBriefing.hasContent && (
        <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
            <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-200">
              <CalendarClock className="h-3.5 w-3.5 text-[#45F3FF]" />
              Local Daily Briefing
            </div>
            <div className="flex items-center gap-3 font-mono text-[10px] text-zinc-500 tabular-nums">
              <span>{normBriefing.recentDocs.length} modified (24h)</span>
              <span>{normBriefing.openTodos.length} open TODOs</span>
              <span>{normBriefing.dirtyRepos.length} dirty repos</span>
              {normBriefing.pendingMemories > 0 && (
                <span className="text-[#FFC857]">
                  {normBriefing.pendingMemories} pending memories
                </span>
              )}
            </div>
          </div>

          <div className="grid divide-y divide-zinc-800 md:grid-cols-2 md:divide-x md:divide-y-0 lg:grid-cols-4">
            {/* Modified Files (24h) */}
            <div className="p-3.5">
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                <FileClock className="h-3 w-3 text-[#45F3FF]" />
                Modified Last 24h
              </div>
              {normBriefing.recentDocs.length === 0 ? (
                <div className="mt-2 font-mono text-[11px] text-zinc-600">
                  No watched files changed in 24h.
                </div>
              ) : (
                <ul className="mt-2 space-y-1.5">
                  {normBriefing.recentDocs.slice(0, 4).map((d, i) => {
                    const label = d.title || d.name || d.path.split("/").pop() || d.path;
                    const ts = d.modified_at || d.mtime;
                    return (
                      <li key={i}>
                        <button
                          type="button"
                          onClick={() =>
                            onJumpConvo(`Summarize my recent changes in ${label} (${d.path}).`)
                          }
                          className="flex w-full items-center justify-between gap-2 text-left text-xs text-zinc-300 transition hover:text-[#45F3FF]"
                        >
                          <span className="truncate">{label}</span>
                          {ts && (
                            <span className="shrink-0 font-mono text-[10px] text-zinc-500">
                              {formatRelativeTime(ts)}
                            </span>
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {/* Open TODOs & Due Dates */}
            <div className="p-3.5">
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                <CheckSquare className="h-3 w-3 text-[#FFC857]" />
                Open TODOs &amp; Due
              </div>
              {normBriefing.openTodos.length === 0 ? (
                <div className="mt-2 font-mono text-[11px] text-zinc-600">
                  No open TODOs extracted yet.
                </div>
              ) : (
                <ul className="mt-2 space-y-1.5">
                  {normBriefing.openTodos.slice(0, 4).map((t, i) => {
                    const text = t.text || t.title || "Untitled TODO";
                    const due = t.due || t.due_date;
                    return (
                      <li key={i}>
                        <button
                          type="button"
                          onClick={() =>
                            onJumpConvo(`Help me complete this TODO: "${text}"${t.path ? ` (from ${t.path})` : ""}`)
                          }
                          className="flex w-full items-start justify-between gap-2 text-left text-xs text-zinc-300 transition hover:text-[#45F3FF]"
                        >
                          <span className="line-clamp-1">{text}</span>
                          {due && (
                            <span className="shrink-0 whitespace-nowrap rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1 py-0.2 font-mono text-[9px] text-[#FFC857]">
                              {due}
                            </span>
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {/* Dirty Git Repos */}
            <div className="p-3.5">
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                <GitBranch className="h-3 w-3 text-emerald-400" />
                Dirty Git Repos
              </div>
              {normBriefing.dirtyRepos.length === 0 ? (
                <div className="mt-2 font-mono text-[11px] text-zinc-600">
                  All watched repos clean.
                </div>
              ) : (
                <ul className="mt-2 space-y-1.5">
                  {normBriefing.dirtyRepos.slice(0, 4).map((r, i) => {
                    const name = r.name || r.path.split("/").pop() || r.path;
                    const count = r.dirty_count ?? r.changes;
                    return (
                      <li key={i}>
                        <button
                          type="button"
                          onClick={() =>
                            onJumpConvo(`Inspect uncommitted git changes in ${name} (${r.path}).`)
                          }
                          className="flex w-full items-center justify-between gap-2 text-left font-mono text-[11px] text-zinc-300 transition hover:text-[#45F3FF]"
                        >
                          <span className="truncate">
                            {name}
                            {r.branch ? ` (${r.branch})` : ""}
                          </span>
                          <span className="shrink-0 text-[#FFC857]">
                            {typeof count === "number" ? `${count} chg` : r.status || "dirty"}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {/* Latest Dream Delta */}
            <div className="p-3.5">
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                <Moon className="h-3 w-3 text-[#FFC857]" />
                Latest Dream Delta
              </div>
              {normBriefing.latestDream ? (
                <button
                  type="button"
                  onClick={() => onJumpTab("dream")}
                  className="mt-2 block w-full text-left transition hover:opacity-90"
                >
                  <div className="truncate font-mono text-xs text-[#FFC857]">
                    {normBriefing.latestDream.adapter_name ||
                      eng.active_adapter?.name ||
                      normBriefing.latestDream.id ||
                      "Latest LoRA"}
                  </div>
                  {normBriefing.latestDream.initial_val_loss != null &&
                  normBriefing.latestDream.final_val_loss != null ? (
                    <div className="mt-0.5 font-mono text-[11px] text-zinc-300 tabular-nums">
                      val {Number(normBriefing.latestDream.initial_val_loss).toFixed(3)} →{" "}
                      <span className="text-emerald-400">
                        {Number(normBriefing.latestDream.final_val_loss).toFixed(3)}
                      </span>
                    </div>
                  ) : (
                    normBriefing.latestDream.verdict && (
                      <div className="mt-0.5 line-clamp-2 text-[11px] text-zinc-400">
                        {normBriefing.latestDream.verdict}
                      </div>
                    )
                  )}
                  {normBriefing.pendingMemories > 0 && (
                    <div className="mt-1 font-mono text-[10px] text-zinc-500">
                      +{normBriefing.pendingMemories} ready for next Dream
                    </div>
                  )}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => onJumpTab("dream")}
                  className="mt-2 block text-left font-mono text-[11px] text-zinc-500 hover:text-[#FFC857]"
                >
                  {normBriefing.pendingMemories > 0
                    ? `${normBriefing.pendingMemories} memories waiting to Dream →`
                    : "No LoRA Dream cycle completed yet."}
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Proactive Feed */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-mono text-xs font-medium uppercase tracking-widest text-zinc-400">
            Proactive Intelligence Feed ({cards.length})
          </h2>
          <span className="font-mono text-[11px] text-zinc-500">
            Grounded exclusively in watched local files, git repos, and Dream cycles
          </span>
        </div>

        {cards.length === 0 ? (
          <div className="grid gap-3 md:grid-cols-3">
            <button
              onClick={() => onJumpTab("map")}
              className="group rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-5 text-left transition hover:border-[#45F3FF]/60"
            >
              <FolderPlus className="h-5 w-5 text-[#45F3FF]" />
              <div className="mt-3 font-display text-base font-medium text-zinc-100">
                1. Attach a local folder
              </div>
              <p className="mt-1 text-xs leading-relaxed text-zinc-400">
                Point Morel at your notes, Obsidian vault, or code repository to populate your searchable World Map and proactive TODO radar.
              </p>
            </button>

            <button
              onClick={() => onJumpConvo()}
              className="group rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-5 text-left transition hover:border-[#45F3FF]/60"
            >
              <Sparkles className="h-5 w-5 text-[#45F3FF]" />
              <div className="mt-3 font-display text-base font-medium text-zinc-100">
                2. Start a continuous Convo
              </div>
              <p className="mt-1 text-xs leading-relaxed text-zinc-400">
                Stream directly from local Metal/GPU silicon with automatic modular App &amp; MCP routing and inline file citations.
              </p>
            </button>

            <button
              onClick={() => onJumpTab("dream")}
              className="group rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-5 text-left transition hover:border-[#FFC857]/60"
            >
              <Moon className="h-5 w-5 text-[#FFC857]" />
              <div className="mt-3 font-display text-base font-medium text-zinc-100">
                3. Run your first LoRA Dream
              </div>
              <p className="mt-1 text-xs leading-relaxed text-zinc-400">
                Bake your real preferences and workspace knowledge into a private on-device LoRA adapter while your base weights stay frozen.
              </p>
            </button>
          </div>
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {cards.map((card) => {
              const isDream = card.kind === "dream";
              const isGit = card.kind === "workspace";
              return (
                <div
                  key={card.id}
                  className="flex flex-col justify-between rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4 transition hover:border-zinc-700"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider">
                        {isDream ? (
                          <Moon className="h-3.5 w-3.5 text-[#FFC857]" />
                        ) : isGit ? (
                          <GitBranch className="h-3.5 w-3.5 text-[#45F3FF]" />
                        ) : (
                          <Database className="h-3.5 w-3.5 text-emerald-400" />
                        )}
                        <span className={isDream ? "text-[#FFC857]" : "text-[#45F3FF]"}>
                          {card.kind}
                        </span>
                        <span className="text-zinc-600">·</span>
                        <span className="text-zinc-500">{formatRelativeTime(card.created_at)}</span>
                      </div>
                      <button
                        onClick={() => dismiss(card.id)}
                        title="Dismiss"
                        className="p-0.5 text-zinc-500 transition hover:text-zinc-200"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <h3 className="mt-2 font-display text-base font-medium text-zinc-100">
                      {card.title}
                    </h3>
                    <p className="mt-1 text-xs leading-relaxed text-zinc-400">{card.body}</p>
                    {card.source_ref && (
                      <div className="mt-2 truncate font-mono text-[11px] text-zinc-500">
                        {card.source_ref}
                      </div>
                    )}
                  </div>
                  <div className="mt-4 flex items-center justify-end border-t border-zinc-800/80 pt-3">
                    <button
                      onClick={() => {
                        if (isDream && !card.action_prompt) {
                          onJumpTab("dream");
                        } else {
                          onJumpConvo(card.action_prompt || card.title);
                        }
                      }}
                      className={`flex items-center gap-1.5 font-mono text-xs transition ${
                        isDream
                          ? "text-[#FFC857] hover:text-[#FFD87A]"
                          : "text-[#45F3FF] hover:text-cyan-200"
                      }`}
                    >
                      {card.action_label || "Open"}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
