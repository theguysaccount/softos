import { useEffect, useState } from "react";
import {
  ArrowRight,
  Check,
  Copy,
  Download,
  HardDrive,
  Layers,
  Loader2,
  Lock,
  Plus,
  QrCode,
  RefreshCw,
  Scale,
  ScanLine,
  ShieldAlert,
  ShieldCheck,
  Smartphone,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import {
  apiDelete,
  apiGet,
  apiPost,
  formatRelativeTime,
  isClusterNodeHealthy,
  streamPost,
  withAuthQuery,
  type CatalogModel,
  type ClusterPayload,
  type ExchangeLedgerSummary,
  type NetworkAuditEvent,
  type NormalizedClusterInfo,
  type SpotCheckResult,
  type StatusPayload,
} from "../api";

interface Props {
  open: boolean;
  onClose: () => void;
  status: StatusPayload;
  cluster: ClusterPayload | null;
  clusterInfo: NormalizedClusterInfo;
  onStatusRefresh: () => void;
  onClusterRefresh: (probe?: boolean) => Promise<void> | void;
}

type QrTarget = "lan" | "tailscale" | "local";
type SnippetTab = "curl" | "cursor" | "raycast";

export function ApplianceDrawer({
  open,
  onClose,
  status,
  clusterInfo,
  onStatusRefresh,
  onClusterRefresh,
}: Props) {
  const [audit, setAudit] = useState<NetworkAuditEvent[]>([]);
  const [catalog, setCatalog] = useState<CatalogModel[]>(status.recommended_models || []);
  const [customModel, setCustomModel] = useState("");
  const [copied, setCopied] = useState<string | null>(null);
  const [qrTarget, setQrTarget] = useState<QrTarget>(() =>
    status.remote.lan_url ? "lan" : status.remote.tailscale_url ? "tailscale" : "local"
  );
  const [qrError, setQrError] = useState(false);
  const [snippetTab, setSnippetTab] = useState<SnippetTab>("curl");

  // Mycelium Silicon Mesh state
  const [peerUrlInput, setPeerUrlInput] = useState("");
  const [peerTokenInput, setPeerTokenInput] = useState("");
  const [addingPeer, setAddingPeer] = useState(false);
  const [rebalancing, setRebalancing] = useState(false);
  const [switchingTopology, setSwitchingTopology] = useState(false);
  const [removingNodeId, setRemovingNodeId] = useState<string | null>(null);
  const [clusterNotice, setClusterNotice] = useState<string | null>(null);
  const [clusterError, setClusterError] = useState<string | null>(null);

  // Reciprocal Compute Credit & Spot-Check Ledger state
  const [ledger, setLedger] = useState<ExchangeLedgerSummary | null>(null);
  const [spotChecking, setSpotChecking] = useState(false);
  const [spotCheckResult, setSpotCheckResult] = useState<SpotCheckResult | null>(null);
  const [exchangeError, setExchangeError] = useState<string | null>(null);

  // Model puller state
  const [pullingRepo, setPullingRepo] = useState<string | null>(null);
  const [pullProgress, setPullProgress] = useState<{
    repo_id: string;
    percent?: number;
    message?: string;
    file?: string;
  } | null>(null);
  const [pullError, setPullError] = useState<string | null>(null);
  const [pullSuccess, setPullSuccess] = useState<string | null>(null);

  async function refreshLedger() {
    apiGet<ExchangeLedgerSummary>("/api/exchange/ledger")
      .then((r) => {
        setLedger(r);
        setExchangeError(null);
      })
      .catch(() => {});
  }

  async function refreshAuditAndCatalog() {
    apiGet<{ events: NetworkAuditEvent[] }>("/api/network-audit")
      .then((r) => setAudit(r.events || []))
      .catch(() => {});

    apiGet<{ catalog?: CatalogModel[] }>("/api/models/catalog")
      .then((r) => {
        if (Array.isArray(r.catalog)) setCatalog(r.catalog);
      })
      .catch(() => {
        if (status.recommended_models) setCatalog(status.recommended_models);
      });
  }

  useEffect(() => {
    if (open) {
      setQrError(false);
      setClusterError(null);
      setExchangeError(null);
      refreshAuditAndCatalog();
      refreshLedger();
      onClusterRefresh(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const hw = status.hardware;
  const airGapped = Boolean(status.settings.air_gapped);
  const openaiBase = status.openai_endpoint || `${status.remote.local_url}/v1`;
  const activeModelId = status.engine.active_model_name || "morel-local";
  const activeTopology: "linear" | "sandwich" =
    clusterInfo.topology === "sandwich" || status.settings.cluster_topology === "sandwich"
      ? "sandwich"
      : "linear";
  const isSandwich = activeTopology === "sandwich";
  const sandwichHead =
    clusterInfo.sandwichPrivacy?.head_layers ??
    (typeof status.settings.sandwich_head_layers === "number"
      ? status.settings.sandwich_head_layers
      : 2);
  const sandwichTail =
    clusterInfo.sandwichPrivacy?.tail_layers ??
    (typeof status.settings.sandwich_tail_layers === "number"
      ? status.settings.sandwich_tail_layers
      : 2);
  const hasExplicitLayers = clusterInfo.totalLayers > sandwichHead + sandwichTail;
  const bracketHeadLabel = `embed + L0..${Math.max(0, sandwichHead - 1)}`;
  const bracketMidLabel = hasExplicitLayers
    ? `L${sandwichHead}..${clusterInfo.totalLayers - sandwichTail - 1}`
    : `L${sandwichHead}..N-${sandwichTail + 1}`;
  const bracketTailLabel = hasExplicitLayers
    ? `L${clusterInfo.totalLayers - sandwichTail}..${clusterInfo.totalLayers - 1}`
    : `LN-${sandwichTail}..N-1`;
  const offloadedPct =
    typeof clusterInfo.sandwichPrivacy?.offloaded_layer_pct === "number" &&
    clusterInfo.sandwichPrivacy.offloaded_layer_pct > 0
      ? clusterInfo.sandwichPrivacy.offloaded_layer_pct
      : hasExplicitLayers
      ? Math.round(
          ((clusterInfo.totalLayers - sandwichHead - sandwichTail) / clusterInfo.totalLayers) * 1000
        ) / 10
      : null;

  const quarantinedCount = (() => {
    const fromLedger = ledger?.quarantined_peers;
    if (typeof fromLedger === "number") return fromLedger;
    if (Array.isArray(fromLedger)) return fromLedger.length;
    if (typeof clusterInfo.spotCheck?.quarantined_count === "number") {
      return clusterInfo.spotCheck.quarantined_count;
    }
    const fromCluster = clusterInfo.spotCheck?.quarantined_peers;
    if (typeof fromCluster === "number") return fromCluster;
    if (Array.isArray(fromCluster)) return fromCluster.length;
    return ledger?.peers?.filter((p) => p.quarantined).length ?? 0;
  })();

  const spotTotal = ledger?.spot_checks_total ?? clusterInfo.spotCheck?.total_run ?? 0;
  const spotPassed = ledger?.spot_checks_passed ?? clusterInfo.spotCheck?.total_passed ?? 0;
  const spotPassRate =
    typeof ledger?.spot_check_pass_rate === "number"
      ? ledger.spot_check_pass_rate
      : spotTotal > 0
      ? (spotPassed / spotTotal) * 100
      : null;

  async function handleSetTopology(nextTopology: "linear" | "sandwich") {
    if (switchingTopology || nextTopology === activeTopology) return;
    setSwitchingTopology(true);
    setClusterError(null);
    setClusterNotice(null);
    try {
      await apiPost("/api/cluster/topology", {
        topology: nextTopology,
        head_layers: sandwichHead,
        tail_layers: sandwichTail,
        spot_check_rate: clusterInfo.spotCheck?.rate ?? 0.02,
      });
      setClusterNotice(
        nextTopology === "sandwich"
          ? "Switched topology to Sandwich Zero-Trust: Head + Tail + Personal LoRA pinned locally; remote peers receive blind middle activations only."
          : "Switched topology to Linear LAN contiguous layer slicing."
      );
      await onClusterRefresh(true);
      onStatusRefresh();
      refreshLedger();
    } catch (err: any) {
      setClusterError(err.message || `Failed to switch topology to ${nextTopology}`);
    } finally {
      setSwitchingTopology(false);
    }
  }

  async function handleRunSpotCheck(peerId?: string) {
    if (spotChecking) return;
    setSpotChecking(true);
    setExchangeError(null);
    setSpotCheckResult(null);
    try {
      const res = await apiPost<{
        ok?: boolean;
        result?: SpotCheckResult;
        ledger?: ExchangeLedgerSummary;
      }>("/api/exchange/spot-check", peerId ? { peer_id: peerId } : {});
      if (res.result) setSpotCheckResult(res.result);
      if (res.ledger) setLedger(res.ledger);
      else refreshLedger();
      await onClusterRefresh(true);
    } catch (err: any) {
      setExchangeError(err.message || "Spot-check execution failed");
    } finally {
      setSpotChecking(false);
    }
  }

  async function selectModel(path: string) {
    await apiPost("/api/settings", { updates: { active_model_path: path } });
    onStatusRefresh();
    onClusterRefresh();
  }

  async function handleAddPeer(e: React.FormEvent) {
    e.preventDefault();
    const cleanUrl = peerUrlInput.trim();
    if (!cleanUrl || addingPeer) return;
    setAddingPeer(true);
    setClusterError(null);
    setClusterNotice(null);
    try {
      const res = await apiPost<{ ok?: boolean; error?: string | null }>("/api/cluster/peers", {
        base_url: cleanUrl,
        token: peerTokenInput.trim() || undefined,
      });
      if (res && (res.ok === false || res.error)) {
        setClusterError(res.error || `Peer shard at ${cleanUrl} rejected connection.`);
        await onClusterRefresh(true);
      } else {
        setPeerUrlInput("");
        setPeerTokenInput("");
        setClusterNotice(`Fused peer shard ${cleanUrl} into Mycelium Silicon Mesh.`);
        await onClusterRefresh(true);
        onStatusRefresh();
      }
    } catch (err: any) {
      setClusterError(err.message || `Failed to connect peer shard at ${cleanUrl}`);
    } finally {
      setAddingPeer(false);
    }
  }

  async function handleRemovePeer(nodeId: string) {
    if (removingNodeId) return;
    setRemovingNodeId(nodeId);
    setClusterError(null);
    setClusterNotice(null);
    try {
      await apiDelete(`/api/cluster/peers/${encodeURIComponent(nodeId)}`);
      setClusterNotice(`Removed peer shard ${nodeId} and reverted layer topology.`);
      await onClusterRefresh();
      onStatusRefresh();
    } catch (err: any) {
      setClusterError(err.message || `Failed to remove peer ${nodeId}`);
    } finally {
      setRemovingNodeId(null);
    }
  }

  async function handleRebalance() {
    if (rebalancing) return;
    setRebalancing(true);
    setClusterError(null);
    setClusterNotice(null);
    try {
      await apiPost("/api/cluster/rebalance", {});
      setClusterNotice("Rebalanced contiguous transformer layer slices across active silicon shards.");
      await onClusterRefresh();
      onStatusRefresh();
    } catch (err: any) {
      setClusterError(err.message || "Failed to rebalance layer shards");
    } finally {
      setRebalancing(false);
    }
  }

  async function toggleSetting(key: string, val: boolean) {
    await apiPost("/api/settings", { updates: { [key]: val } });
    onStatusRefresh();
    refreshAuditAndCatalog();
  }

  async function pullModel(repoId: string) {
    setPullError(null);
    setPullSuccess(null);
    setPullingRepo(repoId);
    setPullProgress({ repo_id: repoId, percent: 0, message: "Starting HuggingFace download..." });
    try {
      await streamPost("/api/models/pull", { repo_id: repoId, stream: true }, (ev) => {
        if (ev.type === "progress" || ev.stage) {
          setPullProgress({
            repo_id: repoId,
            percent: typeof ev.percent === "number" ? ev.percent : undefined,
            message: ev.message || ev.stage,
            file: ev.file,
          });
        } else if (ev.type === "error") {
          setPullError(ev.error || "Download failed");
        } else if (ev.type === "done" || ev.type === "json") {
          if (ev.error) {
            setPullError(ev.error);
          } else {
            setPullSuccess(`Downloaded ${repoId} into local cache.`);
          }
        }
      });
      await refreshAuditAndCatalog();
      onStatusRefresh();
    } catch (e: any) {
      setPullError(e.message || `Failed to pull ${repoId}`);
      await refreshAuditAndCatalog();
    } finally {
      setPullingRepo(null);
      setPullProgress(null);
    }
  }

  function copyText(text: string, label: string) {
    navigator.clipboard.writeText(text).catch(() => {});
    setCopied(label);
    setTimeout(() => setCopied(null), 1600);
  }

  const qrUrl = withAuthQuery(`/api/pairing/qr.svg?target=${qrTarget}`);
  const selectedPairUrl =
    qrTarget === "lan"
      ? status.remote.lan_url
      : qrTarget === "tailscale"
      ? status.remote.tailscale_url
      : status.remote.local_url;

  const snippets: Record<SnippetTab, { label: string; code: string }> = {
    curl: {
      label: "cURL",
      code: `curl -s ${openaiBase}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${activeModelId}",
    "messages": [{"role": "user", "content": "Summarize my local projects"}]
  }'`,
    },
    cursor: {
      label: "Cursor / OpenAI SDK",
      code: `Base URL: ${openaiBase}
API Key:  morel-local (or pairing token over LAN)
Model:    ${activeModelId}`,
    },
    raycast: {
      label: "Raycast / Obsidian / Siri",
      code: `Endpoint: ${openaiBase}/chat/completions
Models:   ${openaiBase}/models
Header:   Authorization: Bearer <pairing_token_if_lan>`,
    },
  };

  return (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      className="fixed inset-0 z-50 flex justify-end bg-black/75 backdrop-blur-[1px]"
    >
      <div className="flex h-full w-full max-w-xl flex-col border-l border-zinc-800 bg-[#050505]">
        <div className="flex items-center justify-between border-b border-zinc-800 bg-[#0B0C10] px-5 py-4">
          <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-widest text-[#45F3FF]">
            <Layers className="h-4 w-4" />
            Mycelium Silicon Mesh &amp; Appliance
          </div>
          <button type="button" onClick={onClose} className="p-1 text-zinc-400 hover:text-white">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto p-5">
          {/* Flagship Mycelium Silicon Mesh (Multi-Device Pooling & Layer Slicing) */}
          <section className="space-y-3.5 rounded-[2px] border border-[#45F3FF]/45 bg-[#0B0C10] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-[#45F3FF]">
                  <Layers className="h-3.5 w-3.5" />
                  Mycelium Silicon Mesh (Multi-Device Pooling)
                </h3>
                <p className="mt-0.5 text-[11px] text-zinc-400">
                  Fuse spare Macs &amp; PCs on Wi-Fi or Tailscale into one layer-sliced MLX virtual accelerator.
                </p>
              </div>
              <div className="flex items-center gap-1.5">
                <span
                  className={`rounded-[2px] border px-2 py-0.5 font-mono text-[10px] uppercase tabular-nums ${
                    clusterInfo.isMultiNode
                      ? "border-[#45F3FF]/60 bg-[#45F3FF]/15 text-[#45F3FF]"
                      : "border-zinc-700 bg-[#050505] text-zinc-300"
                  }`}
                >
                  {clusterInfo.isMultiNode
                    ? `${clusterInfo.activeNodeCount} NODES POOLED`
                    : "1 NODE (LOCAL)"}
                </span>
                <button
                  type="button"
                  disabled={rebalancing}
                  onClick={handleRebalance}
                  title="Re-probe peers and slice contiguous transformer layers proportionally by RAM"
                  className="flex items-center gap-1 rounded-[2px] border border-zinc-700 bg-[#050505] px-2 py-0.5 font-mono text-[10px] uppercase text-zinc-300 transition hover:border-[#45F3FF]/60 hover:text-[#45F3FF] disabled:opacity-40"
                >
                  <RefreshCw className={`h-3 w-3 ${rebalancing ? "animate-spin text-[#45F3FF]" : ""}`} />
                  Rebalance
                </button>
              </div>
            </div>

            {/* Topology Mode Switcher: Linear LAN ↔ Sandwich Zero-Trust */}
            <div className="space-y-2.5 rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  Sharding Topology Mode
                </span>
                <span
                  className={`font-mono text-[9px] uppercase tracking-wider ${
                    isSandwich ? "text-emerald-400" : "text-[#45F3FF]"
                  }`}
                >
                  {isSandwich ? "ZERO-TRUST BRACKET ACTIVE" : "TRUSTED LAN PIPELINE"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={switchingTopology}
                  onClick={() => handleSetTopology("linear")}
                  className={`flex items-center justify-center gap-1.5 rounded-[2px] border px-2.5 py-2 font-mono text-[11px] uppercase tracking-wider transition disabled:opacity-50 ${
                    !isSandwich
                      ? "border-[#45F3FF]/70 bg-[#45F3FF]/15 text-[#45F3FF]"
                      : "border-zinc-800 bg-[#0B0C10] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5 shrink-0" />
                  <span>Linear LAN</span>
                </button>
                <button
                  type="button"
                  disabled={switchingTopology}
                  onClick={() => handleSetTopology("sandwich")}
                  className={`flex items-center justify-center gap-1.5 rounded-[2px] border px-2.5 py-2 font-mono text-[11px] uppercase tracking-wider transition disabled:opacity-50 ${
                    isSandwich
                      ? "border-emerald-400/70 bg-emerald-500/15 text-emerald-300"
                      : "border-zinc-800 bg-[#0B0C10] text-zinc-400 hover:border-emerald-500/40 hover:text-emerald-300"
                  }`}
                >
                  {switchingTopology ? (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                  ) : (
                    <Lock className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span>Sandwich Zero-Trust</span>
                </button>
              </div>

              {/* Zero-Trust Sandwich Bracket Diagram when Sandwich mode is active */}
              {isSandwich && (
                <div className="space-y-2 border-t border-zinc-800/90 pt-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="inline-flex items-center gap-1.5 rounded-[2px] border border-emerald-500/50 bg-emerald-500/10 px-2 py-0.5 font-mono text-[9.5px] font-semibold uppercase tracking-wider text-emerald-300">
                      <ShieldCheck className="h-3 w-3 shrink-0 text-emerald-400" />
                      0 PLAINTEXT EXPOSED · PERSONAL LoRA LOCAL ONLY
                    </span>
                    {offloadedPct !== null && (
                      <span className="font-mono text-[10px] text-zinc-400 tabular-nums">
                        {offloadedPct}% middle offloaded
                      </span>
                    )}
                  </div>

                  {/* Architectural 3-Stage Bracket Visual */}
                  <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-[1fr_auto_1.25fr_auto_1.15fr] sm:items-center">
                    <div className="rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/[0.07] px-2 py-1.5 font-mono">
                      <div className="text-[9px] font-semibold uppercase tracking-wider text-[#45F3FF]">
                        LOCAL HEAD
                      </div>
                      <div className="mt-0.5 text-[10px] text-zinc-200 tabular-nums">
                        {bracketHeadLabel}
                      </div>
                    </div>

                    <div className="hidden items-center justify-center text-[#45F3FF]/70 sm:flex">
                      <ArrowRight className="h-3.5 w-3.5" />
                    </div>

                    <div className="rounded-[2px] border border-dashed border-emerald-500/45 bg-[#0B0C10] px-2 py-1.5 font-mono">
                      <div className="text-[9px] font-semibold uppercase tracking-wider text-emerald-400">
                        REMOTE BLIND MIDDLE
                      </div>
                      <div className="mt-0.5 text-[10px] text-zinc-300 tabular-nums">
                        {bracketMidLabel} · 0 plaintext
                      </div>
                    </div>

                    <div className="hidden items-center justify-center text-[#FFC857]/75 sm:flex">
                      <ArrowRight className="h-3.5 w-3.5" />
                    </div>

                    <div className="rounded-[2px] border border-[#FFC857]/55 bg-[#FFC857]/[0.07] px-2 py-1.5 font-mono">
                      <div className="text-[9px] font-semibold uppercase tracking-wider text-[#FFC857]">
                        LOCAL TAIL
                      </div>
                      <div className="mt-0.5 text-[10px] text-zinc-200 tabular-nums">
                        {bracketTailLabel} + Personal LoRA + lm_head
                      </div>
                    </div>
                  </div>

                  <div className="overflow-x-auto rounded-[2px] border border-zinc-800/80 bg-black px-2.5 py-1.5 font-mono text-[10px] text-zinc-400 tabular-nums">
                    <span className="text-[#45F3FF]">[LOCAL: {bracketHeadLabel}]</span>
                    <span className="mx-1.5 text-zinc-600">──►</span>
                    <span className="text-emerald-400">
                      [REMOTE BLIND MIDDLE: {bracketMidLabel} · 0 plaintext]
                    </span>
                    <span className="mx-1.5 text-zinc-600">──►</span>
                    <span className="text-[#FFC857]">
                      [LOCAL: {bracketTailLabel} + Personal LoRA + lm_head]
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Total Pooled Unified Memory / VRAM + Unlocked Frontier Model Tier */}
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
                <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  Total Pooled Memory
                </div>
                <div className="mt-1 flex items-baseline gap-1.5 font-mono tabular-nums">
                  <span className="text-xl font-semibold text-[#45F3FF]">
                    {clusterInfo.pooledMemoryGb} GB
                  </span>
                  {clusterInfo.memoryMultiplier > 1.05 && (
                    <span className="rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-1 py-0.2 text-[10px] text-emerald-400">
                      {clusterInfo.memoryMultiplier}x
                    </span>
                  )}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-zinc-500 tabular-nums">
                  {clusterInfo.totalRamGb} GB physical across {clusterInfo.activeNodeCount} active device
                  {clusterInfo.activeNodeCount === 1 ? "" : "s"}
                </div>
              </div>

              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
                <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  Unlocked Frontier Tier
                </div>
                <div className="mt-1 font-mono text-xl font-semibold text-[#FFC857] tabular-nums">
                  {clusterInfo.unlockedModelClass} Class
                </div>
                <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-500">
                  {clusterInfo.recommendedClusterModel
                    ? clusterInfo.recommendedClusterModel
                    : clusterInfo.isMultiNode
                    ? "Pipeline-parallel lazy layer shards"
                    : "Pool a 2nd node to unlock larger models"}
                </div>
              </div>
            </div>

            {/* Single-Node Actionable Callout vs Multi-Node Active Pipeline Readout */}
            <div className="rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-[11px] leading-relaxed text-zinc-300">
              {clusterInfo.isMultiNode ? (
                <span>
                  <span className="text-[#45F3FF]">ACTIVE PIPELINE:</span>{" "}
                  {clusterInfo.activeNodeCount} silicon shards fused ({clusterInfo.pooledMemoryGb} GB
                  pooled)
                  {clusterInfo.totalLayers > 0
                    ? ` · ${clusterInfo.totalLayers} transformer blocks sliced across devices.`
                    : " · ready to slice transformer layers on next inference or rebalance."}
                </span>
              ) : (
                <span>
                  <span className="text-zinc-100">{hw.total_ram_gb} GB Single Node</span> → Add a spare
                  laptop via <code className="text-[#45F3FF]">{clusterInfo.joinCommand}</code> to fuse
                  memory &amp; shard transformer layers.
                </span>
              )}
            </div>

            {/* Visual Transformer Layer Shard Bar */}
            <div className="space-y-2">
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                <span>Transformer Layer Shard Bar</span>
                <span className="tabular-nums text-zinc-500">
                  {clusterInfo.totalLayers > 0
                    ? `${clusterInfo.totalLayers} total layers`
                    : `${clusterInfo.shardPlan.length} shard${
                        clusterInfo.shardPlan.length === 1 ? "" : "s"
                      }`}
                </span>
              </div>

              <div className="flex h-8 w-full overflow-hidden rounded-[2px] border border-zinc-800 bg-[#050505]">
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
                  const segColor = !healthy
                    ? "bg-[#FF5E5B]/15 text-[#FF5E5B]"
                    : idx === 0
                    ? "bg-[#45F3FF]/20 text-[#45F3FF]"
                    : idx % 2 === 1
                    ? "bg-emerald-500/18 text-emerald-300"
                    : "bg-[#FFC857]/18 text-[#FFC857]";
                  return (
                    <div
                      key={node.node_id || idx}
                      style={{ width: `${Math.max(15, pct)}%` }}
                      title={`Node ${idx + 1} (${node.name || node.hostname || node.node_id})`}
                      className={`flex items-center justify-between gap-1 border-r border-zinc-800 px-2.5 font-mono text-[10px] tabular-nums last:border-r-0 ${segColor}`}
                    >
                      <span className="truncate font-semibold">Node {idx + 1}</span>
                      <span className="shrink-0">
                        {hasLayers
                          ? `Layers ${node.layer_start}–${node.layer_end! - 1} [${Math.round(pct)}%]`
                          : `[${Math.round(pct)}%]`}
                      </span>
                    </div>
                  );
                })}
              </div>

              {/* Per-Shard Node Telemetry Cards */}
              <div className="space-y-1.5">
                {clusterInfo.nodes.map((node, idx) => {
                  const healthy = isClusterNodeHealthy(node);
                  const hasLayers =
                    typeof node.layer_start === "number" &&
                    typeof node.layer_end === "number" &&
                    node.layer_end > node.layer_start;
                  const totalMem = clusterInfo.nodes.reduce(
                    (s, n) => s + Number(n.effective_memory_gb ?? n.total_ram_gb ?? 1),
                    0
                  );
                  const nodeMem = Number(node.effective_memory_gb ?? node.total_ram_gb ?? 1);
                  const pct =
                    typeof node.share_pct === "number" && node.share_pct > 0
                      ? node.share_pct
                      : hasLayers && clusterInfo.totalLayers > 0
                      ? ((node.layer_end! - node.layer_start!) / clusterInfo.totalLayers) * 100
                      : totalMem > 0
                      ? (nodeMem / totalMem) * 100
                      : 100 / Math.max(1, clusterInfo.nodes.length);
                  const ramGb = node.total_ram_gb ?? node.effective_memory_gb;
                  const latencyLabel = node.is_local
                    ? "0.0 ms"
                    : typeof node.latency_ms === "number"
                    ? `${node.latency_ms.toFixed(1)} ms`
                    : healthy
                    ? "online"
                    : node.status || "offline";

                  return (
                    <div
                      key={node.node_id || idx}
                      className="flex items-center justify-between gap-2 rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-[11px]"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`inline-block h-2 w-2 shrink-0 ${
                              healthy ? "bg-emerald-400" : "bg-[#FF5E5B]"
                            }`}
                          />
                          <span className="truncate font-medium text-zinc-100">
                            Node {idx + 1}: {node.name || node.hostname || node.node_id}
                          </span>
                          <span
                            className={`shrink-0 rounded-[2px] border px-1 py-0.2 text-[9px] uppercase ${
                              node.status === "quarantined" || node.quarantined
                                ? "border-[#FF5E5B]/60 bg-[#FF5E5B]/15 text-[#FF5E5B]"
                                : node.is_local
                                ? "border-[#45F3FF]/40 bg-[#45F3FF]/10 text-[#45F3FF]"
                                : "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                            }`}
                          >
                            {node.status === "quarantined" || node.quarantined
                              ? "Quarantined"
                              : node.is_local
                              ? isSandwich
                                ? "Sandwich Host"
                                : "Coordinator"
                              : isSandwich
                              ? "Blind Middle"
                              : "Peer Shard"}
                          </span>
                        </div>
                        <div className="mt-0.5 truncate text-[10px] text-zinc-400 tabular-nums">
                          {hasLayers
                            ? `Layers ${node.layer_start}–${node.layer_end! - 1} [${Math.round(
                                pct
                              )}%] (${node.layer_end! - node.layer_start!} blocks)`
                            : `${Math.round(pct)}% memory share`}
                          {node.base_url && !node.is_local ? ` · ${node.base_url}` : ""}
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-2.5 tabular-nums">
                        <div className="text-right text-[10px]">
                          <div className="text-zinc-200">
                            {typeof ramGb === "number" ? `${ramGb} GB` : "—"}
                          </div>
                          <div className={healthy ? "text-emerald-400" : "text-[#FF5E5B]"}>
                            {latencyLabel}
                          </div>
                        </div>
                        {!node.is_local && (
                          <button
                            type="button"
                            disabled={removingNodeId === node.node_id}
                            onClick={() => handleRemovePeer(node.node_id)}
                            title={`Remove peer shard ${node.node_id}`}
                            className="rounded-[2px] border border-zinc-800 p-1 text-zinc-500 transition hover:border-[#FF5E5B]/50 hover:text-[#FF5E5B] disabled:opacity-40"
                          >
                            {removingNodeId === node.node_id ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <Trash2 className="h-3.5 w-3.5" />
                            )}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Copyable `morel shard --port 7476` Command + One-Click Add Peer Shard Input */}
            <div className="space-y-2 border-t border-zinc-800 pt-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  1. Run on spare Mac / PC
                </span>
                <button
                  type="button"
                  onClick={() => copyText(clusterInfo.joinCommand, "shard-cmd")}
                  className="flex items-center gap-1 font-mono text-[10px] uppercase text-[#45F3FF] hover:text-white"
                >
                  {copied === "shard-cmd" ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-400" />
                      <span className="text-emerald-400">Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      Copy Command
                    </>
                  )}
                </button>
              </div>
              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-xs text-[#45F3FF]">
                $ {clusterInfo.joinCommand}
              </div>

              <div className="pt-1 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                2. Fuse Peer Shard into Cluster
              </div>
              <form onSubmit={handleAddPeer} className="space-y-1.5">
                <div className="flex gap-1.5">
                  <input
                    type="text"
                    value={peerUrlInput}
                    onChange={(e) => setPeerUrlInput(e.target.value)}
                    placeholder="http://192.168.x.x:7476"
                    className="min-w-0 flex-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                  />
                  <input
                    type="password"
                    value={peerTokenInput}
                    onChange={(e) => setPeerTokenInput(e.target.value)}
                    placeholder="Token (opt)"
                    className="w-28 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                  />
                  <button
                    type="submit"
                    disabled={addingPeer || !peerUrlInput.trim()}
                    className="flex shrink-0 items-center gap-1 rounded-[2px] border border-[#45F3FF]/60 bg-[#45F3FF]/15 px-3 py-1.5 font-mono text-xs uppercase text-[#45F3FF] transition hover:bg-[#45F3FF]/25 disabled:opacity-40"
                  >
                    {addingPeer ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Plus className="h-3.5 w-3.5" />
                    )}
                    Add Shard
                  </button>
                </div>
              </form>

              {clusterNotice && (
                <div className="rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1.5 font-mono text-[11px] text-emerald-400">
                  {clusterNotice}
                </div>
              )}
              {clusterError && (
                <div className="rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-2.5 py-1.5 font-mono text-[11px] text-[#FF5E5B]">
                  {clusterError}
                </div>
              )}
            </div>
          </section>

          {/* Reciprocal Compute Credit & Spot-Check Ledger */}
          <section className="space-y-3 rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
                  <Scale className="h-3.5 w-3.5 text-[#FFC857]" />
                  Reciprocal Compute Credit &amp; Spot-Check Ledger
                </h3>
                <p className="mt-0.5 text-[11px] text-zinc-400">
                  Hash-chained BitTorrent Tit-for-Tat layer-token accounting &amp; randomized activation verification.
                </p>
              </div>
              <div className="flex items-center gap-1.5">
                <span
                  className={`inline-flex items-center gap-1 rounded-[2px] border px-2 py-0.5 font-mono text-[9.5px] uppercase tracking-wider ${
                    ledger?.chain_valid === false
                      ? "border-[#FF5E5B]/60 bg-[#FF5E5B]/15 text-[#FF5E5B]"
                      : "border-emerald-500/50 bg-emerald-500/10 text-emerald-400"
                  }`}
                >
                  {ledger?.chain_valid === false ? (
                    <ShieldAlert className="h-3 w-3" />
                  ) : (
                    <ShieldCheck className="h-3 w-3" />
                  )}
                  {ledger?.chain_valid === false ? "CHAIN TAMPERED" : "VERIFIED"}
                </span>
                <button
                  type="button"
                  disabled={spotChecking}
                  onClick={() => handleRunSpotCheck()}
                  title="Run a live cosine-similarity activation spot-check against an active middle shard"
                  className="flex items-center gap-1 rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-2.5 py-0.5 font-mono text-[10px] uppercase text-[#45F3FF] transition hover:bg-[#45F3FF]/20 disabled:opacity-40"
                >
                  {spotChecking ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <ScanLine className="h-3 w-3" />
                  )}
                  Spot-Check
                </button>
              </div>
            </div>

            {/* 4-Cell Honest Telemetry Grid */}
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 font-mono tabular-nums">
                <div className="text-[9.5px] uppercase tracking-wider text-zinc-500">
                  Earned / Spent Layer-Tokens
                </div>
                <div className="mt-1 flex items-baseline gap-1.5 text-sm font-semibold">
                  <span className="text-emerald-400">
                    {(ledger?.earned_layer_tokens ?? 0).toLocaleString()}
                  </span>
                  <span className="text-zinc-600">/</span>
                  <span className="text-[#45F3FF]">
                    {(ledger?.spent_layer_tokens ?? 0).toLocaleString()}
                  </span>
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-500">
                  Net {(ledger?.net_credits ?? 0).toFixed(2)} cr
                  {(ledger?.slashed_credits ?? 0) > 0
                    ? ` · -${ledger!.slashed_credits.toFixed(2)} slashed`
                    : ""}
                </div>
              </div>

              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 font-mono tabular-nums">
                <div className="text-[9.5px] uppercase tracking-wider text-zinc-500">
                  Tit-for-Tat Ratio
                </div>
                <div className="mt-1 text-sm font-semibold text-[#FFC857]">
                  {typeof ledger?.tit_for_tat_ratio === "number"
                    ? `${ledger.tit_for_tat_ratio.toFixed(2)}×`
                    : "0.00×"}
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-500">
                  {ledger && (ledger.earned_layer_tokens > 0 || ledger.spent_layer_tokens > 0)
                    ? `${ledger.earned_credits.toFixed(2)} earned / ${ledger.spent_credits.toFixed(2)} spent`
                    : "0 credits exchanged yet"}
                </div>
              </div>

              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 font-mono tabular-nums">
                <div className="text-[9.5px] uppercase tracking-wider text-zinc-500">
                  Spot-Check Pass Rate
                </div>
                <div className="mt-1 text-sm font-semibold text-zinc-100">
                  {spotTotal > 0 && spotPassRate !== null
                    ? `${spotPassRate <= 1 ? (spotPassRate * 100).toFixed(1) : spotPassRate.toFixed(1)}%`
                    : "0 / 0"}
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-500">
                  {spotTotal > 0
                    ? `${spotPassed} passed · ${Math.max(0, spotTotal - spotPassed)} failed`
                    : `${Math.round((clusterInfo.spotCheck?.rate ?? 0.02) * 100)}% randomized audit rate`}
                </div>
              </div>

              <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 font-mono tabular-nums">
                <div className="text-[9.5px] uppercase tracking-wider text-zinc-500">
                  Quarantined Peers
                </div>
                <div
                  className={`mt-1 text-sm font-semibold ${
                    quarantinedCount > 0 ? "text-[#FF5E5B]" : "text-emerald-400"
                  }`}
                >
                  {quarantinedCount}
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-500">
                  {quarantinedCount > 0
                    ? "Auto-excluded from routing"
                    : "0 cheating peers flagged"}
                </div>
              </div>
            </div>

            {/* Spot-Check Execution Result Banner */}
            {spotCheckResult && (
              <div
                className={`rounded-[2px] border px-2.5 py-2 font-mono text-[11px] tabular-nums ${
                  spotCheckResult.passed === true
                    ? "border-emerald-500/45 bg-emerald-500/10 text-emerald-300"
                    : spotCheckResult.passed === false
                    ? "border-[#FF5E5B]/55 bg-[#FF5E5B]/10 text-[#FF5E5B]"
                    : "border-zinc-700 bg-[#050505] text-zinc-300"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold uppercase">
                    {spotCheckResult.passed === true
                      ? "SPOT-CHECK PASSED"
                      : spotCheckResult.passed === false
                      ? "SPOT-CHECK FAILED · PEER QUARANTINED"
                      : "SPOT-CHECK SKIPPED"}
                  </span>
                  {typeof spotCheckResult.cos_sim === "number" && (
                    <span>
                      cos_sim {spotCheckResult.cos_sim.toFixed(5)}
                      {typeof spotCheckResult.max_abs_err === "number"
                        ? ` · max_err ${spotCheckResult.max_abs_err.toFixed(4)}`
                        : ""}
                    </span>
                  )}
                </div>
                {spotCheckResult.reason && (
                  <div className="mt-0.5 text-[10px] opacity-85">{spotCheckResult.reason}</div>
                )}
              </div>
            )}

            {exchangeError && (
              <div className="rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-2.5 py-1.5 font-mono text-[11px] text-[#FF5E5B]">
                {exchangeError}
              </div>
            )}

            {/* Recent Hash-Chained Ledger Entries or Honest Empty State */}
            {ledger?.recent_entries && ledger.recent_entries.length > 0 ? (
              <div className="space-y-1">
                {ledger.recent_entries.slice(0, 4).map((entry) => (
                  <div
                    key={entry.id}
                    className="flex items-center justify-between gap-2 rounded-[2px] border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-[10px] tabular-nums"
                  >
                    <div className="min-w-0 truncate">
                      <span
                        className={`mr-1.5 uppercase ${
                          entry.direction === "earned"
                            ? "text-emerald-400"
                            : entry.direction === "slashed"
                            ? "text-[#FF5E5B]"
                            : "text-[#45F3FF]"
                        }`}
                      >
                        {entry.direction}
                      </span>
                      <span className="text-zinc-300">{entry.peer_name || entry.peer_id}</span>
                      {entry.reason ? <span className="text-zinc-500"> · {entry.reason}</span> : null}
                    </div>
                    <span className="shrink-0 text-zinc-400">
                      {entry.layer_tokens.toLocaleString()} L-tok ·{" "}
                      {formatRelativeTime(entry.created_at)}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="rounded-[2px] border border-dashed border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-[10.5px] text-zinc-500">
                0 ledger entries recorded yet · hash chain integrity verified ({ledger?.entries_count ?? 0}{" "}
                entries).
                {ledger?.x402_overflow
                  ? ` Optional x402 ${ledger.x402_overflow.currency} (${ledger.x402_overflow.network}): ${
                      ledger.x402_overflow.enabled
                        ? `$${ledger.x402_overflow.rate_usdc_per_1m_layer_tokens}/1M L-tok`
                        : "OFF"
                    }.`
                  : ""}
              </div>
            )}
          </section>

          {/* Phone / Remote Companion Pairing + Real Scannable QR Code */}
          <section className="space-y-3 rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-200">
                <Smartphone className="h-3.5 w-3.5 text-[#FFC857]" />
                Mobile PWA Pairing (QR)
              </h3>
              <button
                type="button"
                onClick={() => toggleSetting("remote_access_enabled", !status.remote.enabled)}
                className={`rounded-[2px] border px-2.5 py-0.5 font-mono text-[10px] uppercase ${
                  status.remote.enabled
                    ? "border-[#FFC857]/60 bg-[#FFC857]/15 text-[#FFC857]"
                    : "border-zinc-700 text-zinc-400"
                }`}
              >
                {status.remote.enabled ? "LAN AUTH ON" : "LOCALHOST ONLY"}
              </button>
            </div>

            <div className="flex flex-col gap-4 sm:flex-row sm:items-start">
              {/* Crisp White-Framed Scannable QR SVG */}
              <div className="flex shrink-0 flex-col items-center gap-1.5">
                <div className="flex h-[132px] w-[132px] items-center justify-center rounded-[2px] border border-zinc-700 bg-white p-2">
                  {qrError ? (
                    <div className="flex flex-col items-center justify-center text-center font-mono text-[10px] text-zinc-700">
                      <QrCode className="mb-1 h-6 w-6 text-zinc-500" />
                      QR unavailable
                    </div>
                  ) : (
                    <img
                      key={qrUrl}
                      src={qrUrl}
                      alt={`Morel ${qrTarget} pairing QR code`}
                      onError={() => setQrError(true)}
                      className="h-full w-full object-contain"
                    />
                  )}
                </div>
                <span className="font-mono text-[9px] uppercase tracking-wider text-zinc-500">
                  Scan on iPhone / Android
                </span>
              </div>

              <div className="min-w-0 flex-1 space-y-2.5">
                {/* LAN / Tailscale Switcher */}
                <div className="inline-flex rounded-[2px] border border-zinc-800 bg-[#050505] p-0.5 font-mono text-[10px]">
                  <button
                    type="button"
                    disabled={!status.remote.lan_url}
                    onClick={() => {
                      setQrError(false);
                      setQrTarget("lan");
                    }}
                    className={`rounded-[1px] px-2.5 py-1 uppercase transition disabled:opacity-35 ${
                      qrTarget === "lan"
                        ? "bg-[#45F3FF]/15 text-[#45F3FF]"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    LAN Wi-Fi
                  </button>
                  <button
                    type="button"
                    disabled={!status.remote.tailscale_url}
                    onClick={() => {
                      setQrError(false);
                      setQrTarget("tailscale");
                    }}
                    className={`rounded-[1px] px-2.5 py-1 uppercase transition disabled:opacity-35 ${
                      qrTarget === "tailscale"
                        ? "bg-emerald-500/15 text-emerald-400"
                        : "text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    Tailscale
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setQrError(false);
                      setQrTarget("local");
                    }}
                    className={`rounded-[1px] px-2.5 py-1 uppercase transition ${
                      qrTarget === "local"
                        ? "bg-zinc-800 text-zinc-100"
                        : "text-zinc-500 hover:text-zinc-200"
                    }`}
                  >
                    Local
                  </button>
                </div>

                <p className="text-xs leading-relaxed text-zinc-400">
                  Run <code className="text-zinc-200">morel up --lan</code> and scan with your phone
                  camera to open and install Morel as a private home-screen PWA.
                </p>

                {selectedPairUrl && (
                  <div className="flex items-center justify-between gap-2 rounded-[2px] border border-zinc-800 bg-[#050505] px-2.5 py-2 font-mono text-[11px]">
                    <span
                      className={`truncate ${
                        qrTarget === "tailscale" ? "text-emerald-400" : "text-zinc-300"
                      }`}
                    >
                      {selectedPairUrl}
                    </span>
                    <button
                      type="button"
                      onClick={() => copyText(selectedPairUrl, "pair-url")}
                      className="shrink-0 text-[#45F3FF] hover:text-white"
                      title="Copy pairing URL"
                    >
                      {copied === "pair-url" ? (
                        <Check className="h-3.5 w-3.5 text-emerald-400" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* OpenAI-Compatible Local API Endpoint Card */}
          <section className="space-y-2.5 rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-200">
                <Terminal className="h-3.5 w-3.5 text-[#45F3FF]" />
                OpenAI-Compatible Local Endpoint
              </h3>
              <span className="rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[9px] uppercase text-emerald-400">
                /v1 LIVE
              </span>
            </div>
            <p className="text-xs text-zinc-400">
              Point Cursor, Raycast, Obsidian, or Siri Shortcuts directly at your LoRA-adapted local
              brain.
            </p>
            <div className="flex items-center justify-between gap-2 rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-xs">
              <span className="truncate text-[#45F3FF]">{openaiBase}</span>
              <button
                type="button"
                onClick={() => copyText(openaiBase, "openai-url")}
                className="flex shrink-0 items-center gap-1 font-mono text-[10px] uppercase text-zinc-400 hover:text-white"
              >
                {copied === "openai-url" ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                    <span className="text-emerald-400">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy URL
                  </>
                )}
              </button>
            </div>

            <div className="flex items-center justify-between gap-2 pt-1">
              <div className="inline-flex rounded-[2px] border border-zinc-800 bg-[#050505] p-0.5 font-mono text-[10px]">
                {(["curl", "cursor", "raycast"] as SnippetTab[]).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => setSnippetTab(k)}
                    className={`rounded-[1px] px-2 py-0.5 transition ${
                      snippetTab === k
                        ? "bg-[#45F3FF]/15 text-[#45F3FF]"
                        : "text-zinc-500 hover:text-zinc-200"
                    }`}
                  >
                    {snippets[k].label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => copyText(snippets[snippetTab].code, `snippet-${snippetTab}`)}
                className="flex items-center gap-1 font-mono text-[10px] uppercase text-zinc-400 hover:text-[#45F3FF]"
              >
                {copied === `snippet-${snippetTab}` ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-400" />
                    <span className="text-emerald-400">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    Copy Snippet
                  </>
                )}
              </button>
            </div>
            <pre className="overflow-x-auto rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 font-mono text-[11px] leading-relaxed text-zinc-300">
              {snippets[snippetTab].code}
            </pre>
          </section>

          {/* Local Model Switcher */}
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-300">
                <HardDrive className="h-3.5 w-3.5 text-[#45F3FF]" />
                Discovered Local Models ({status.models.length})
              </h3>
              <span className="font-mono text-[10px] text-zinc-500">Zero-download local cache</span>
            </div>
            <div className="space-y-1.5">
              {status.models.map((m) => {
                const active = status.engine.active_model_path === m.path;
                return (
                  <button
                    key={m.path}
                    type="button"
                    onClick={() => selectModel(m.path)}
                    className={`flex w-full items-center justify-between rounded-[2px] border p-3 text-left transition ${
                      active
                        ? "border-[#45F3FF]/60 bg-[#45F3FF]/10"
                        : "border-zinc-800 bg-[#0B0C10] hover:border-zinc-700"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs text-zinc-100">{m.name}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-zinc-500 tabular-nums">
                        {m.backend} · {m.quantization} · {m.size_gb} GB ·{" "}
                        {m.lora_supported ? "LoRA Dream Ready" : "Infer Only"}
                      </div>
                    </div>
                    <span
                      className={`shrink-0 font-mono text-[10px] ${
                        active ? "text-[#45F3FF]" : "text-zinc-600"
                      }`}
                    >
                      {active ? "ACTIVE" : "USE"}
                    </span>
                  </button>
                );
              })}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (customModel.trim()) {
                  selectModel(customModel.trim());
                  setCustomModel("");
                }
              }}
              className="flex gap-1.5"
            >
              <input
                type="text"
                value={customModel}
                onChange={(e) => setCustomModel(e.target.value)}
                placeholder="Custom local path or ollama://qwen2.5:7b"
                className="flex-1 rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
              />
              <button
                type="submit"
                className="rounded-[2px] border border-zinc-700 bg-[#0B0C10] px-3 py-1.5 font-mono text-xs text-zinc-200 hover:border-[#45F3FF]"
              >
                Load
              </button>
            </form>
          </section>

          {/* One-Click Model Catalog & Puller */}
          <section className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-300">
                <Download className="h-3.5 w-3.5 text-[#FFC857]" />
                Curated Open-Weights Catalog
              </h3>
              {airGapped ? (
                <span className="flex items-center gap-1 rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-mono text-[9px] uppercase text-emerald-400">
                  <Lock className="h-2.5 w-2.5" />
                  Air-Gap Locked
                </span>
              ) : (
                <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
                  {hw.total_ram_gb} GB {hw.unified_memory ? "Unified" : "RAM"} · {hw.tier.label}
                </span>
              )}
            </div>

            {pullProgress && (
              <div className="rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 p-3 font-mono text-[11px] text-[#45F3FF]">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 truncate">
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                    Pulling {pullProgress.repo_id}
                  </span>
                  {typeof pullProgress.percent === "number" && (
                    <span className="tabular-nums">{pullProgress.percent.toFixed(0)}%</span>
                  )}
                </div>
                {pullProgress.message && (
                  <div className="mt-1 truncate text-[10px] text-zinc-300">
                    {pullProgress.message}
                  </div>
                )}
                {typeof pullProgress.percent === "number" && (
                  <div className="mt-2 h-1 w-full bg-zinc-900">
                    <div
                      className="h-full bg-[#45F3FF] transition-all"
                      style={{ width: `${Math.min(100, Math.max(0, pullProgress.percent))}%` }}
                    />
                  </div>
                )}
              </div>
            )}

            {pullSuccess && (
              <div className="rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 font-mono text-[11px] text-emerald-400">
                {pullSuccess}
              </div>
            )}
            {pullError && (
              <div className="rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-3 py-2 font-mono text-[11px] text-[#FF5E5B]">
                {pullError}
              </div>
            )}

            {catalog.length === 0 ? (
              <div className="rounded-[2px] border border-dashed border-zinc-800 p-3 font-mono text-[11px] text-zinc-500">
                No catalog entries returned by daemon.
              </div>
            ) : (
              <div className="space-y-1.5">
                {catalog.map((m) => {
                  const isPulling = pullingRepo === m.repo_id;
                  return (
                    <div
                      key={m.repo_id}
                      className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-3"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono text-xs font-medium text-zinc-100">
                              {m.name}
                            </span>
                            {m.fits_this_machine ? (
                              <span className="rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-1 py-0.2 font-mono text-[9px] uppercase text-emerald-400">
                                Fits RAM
                              </span>
                            ) : (
                              <span className="rounded-[2px] border border-[#FF5E5B]/40 bg-[#FF5E5B]/10 px-1 py-0.2 font-mono text-[9px] uppercase text-[#FF5E5B]">
                                Heavy
                              </span>
                            )}
                            {m.lora_supported && (
                              <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1 py-0.2 font-mono text-[9px] uppercase text-[#FFC857]">
                                LoRA
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-500 tabular-nums">
                            {m.repo_id} · ~{m.est_size_gb} GB · {m.quantization}
                          </div>
                          {m.notes && (
                            <div className="mt-1 text-[11px] text-zinc-400">{m.notes}</div>
                          )}
                        </div>

                        {m.installed ? (
                          <span className="flex shrink-0 items-center gap-1 rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-2 py-1 font-mono text-[10px] uppercase text-emerald-400">
                            <Check className="h-3 w-3" />
                            Cached
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={Boolean(pullingRepo)}
                            onClick={() => pullModel(m.repo_id)}
                            title={
                              airGapped
                                ? "Air-Gap Mode is ON — click to verify egress lock or disable Air-Gap to download"
                                : `Download ${m.repo_id} to local HuggingFace cache`
                            }
                            className={`flex shrink-0 items-center gap-1 rounded-[2px] border px-2.5 py-1 font-mono text-[10px] uppercase transition disabled:opacity-40 ${
                              airGapped
                                ? "border-zinc-800 bg-[#050505] text-zinc-500 hover:border-[#FF5E5B]/60 hover:text-[#FF5E5B]"
                                : "border-[#45F3FF]/50 bg-[#45F3FF]/10 text-[#45F3FF] hover:bg-[#45F3FF]/20"
                            }`}
                          >
                            {isPulling ? (
                              <Loader2 className="h-3 w-3 animate-spin" />
                            ) : airGapped ? (
                              <Lock className="h-3 w-3" />
                            ) : (
                              <Download className="h-3 w-3" />
                            )}
                            {airGapped ? "Locked" : "Pull"}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Existing-Hardware Sizing Matrix */}
          <section className="space-y-2">
            <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
              BYO Hardware Sizing Matrix
            </h3>
            <div className="space-y-1.5">
              {status.hardware_tiers.map((t) => {
                const isMine = t.tier_id === hw.tier.tier_id;
                return (
                  <div
                    key={t.tier_id}
                    className={`rounded-[2px] border p-2.5 font-mono text-[11px] ${
                      isMine
                        ? "border-[#45F3FF]/60 bg-[#45F3FF]/10"
                        : "border-zinc-800 bg-[#0B0C10]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className={isMine ? "font-semibold text-[#45F3FF]" : "text-zinc-200"}>
                        {t.label} {isMine ? "← THIS MACHINE" : ""}
                      </span>
                      <span className="shrink-0 text-zinc-500 tabular-nums">
                        LoRA r={t.lora_rank} · {t.lora_layers}L
                      </span>
                    </div>
                    <div className="mt-0.5 text-[10px] text-zinc-400">{t.notes}</div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Verifiable Air-Gap Ledger */}
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-300">
                {airGapped ? (
                  <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <ShieldAlert className="h-3.5 w-3.5 text-[#FFC857]" />
                )}
                Verifiable Air-Gap Egress Ledger
              </h3>
              <button
                type="button"
                onClick={() => toggleSetting("air_gapped", !airGapped)}
                className={`rounded-[2px] border px-2 py-0.5 font-mono text-[10px] uppercase ${
                  airGapped
                    ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-400"
                    : "border-[#FFC857]/50 bg-[#FFC857]/10 text-[#FFC857]"
                }`}
              >
                {airGapped ? "LOCKED" : "OPEN"}
              </button>
            </div>
            {audit.length === 0 ? (
              <div className="rounded-[2px] border border-dashed border-zinc-800 p-3 font-mono text-[11px] text-zinc-500">
                Zero external network calls recorded. All inference, indexing, and LoRA training ran
                100% locally.
              </div>
            ) : (
              <div className="space-y-1">
                {audit.slice(0, 12).map((ev) => (
                  <div
                    key={ev.id}
                    className="flex items-center justify-between gap-2 rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-[10px]"
                  >
                    <span className="truncate text-zinc-300">
                      [{ev.app_id}] {ev.target}
                    </span>
                    <span
                      className={`shrink-0 tabular-nums ${
                        ev.allowed ? "text-[#FFC857]" : "text-emerald-400"
                      }`}
                    >
                      {ev.allowed ? "ALLOWED" : "BLOCKED"} · {formatRelativeTime(ev.created_at)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
