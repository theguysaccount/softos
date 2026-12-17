import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Cpu,
  HardDrive,
  Home,
  Layers,
  Map as MapIcon,
  MessageSquare,
  Moon,
  Shield,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import {
  apiGet,
  apiPost,
  normalizeCluster,
  type ClusterPayload,
  type StatusPayload,
} from "./api";
import { HomeView } from "./views/HomeView";
import { ConvoView } from "./views/ConvoView";
import { MapView } from "./views/MapView";
import { DreamView } from "./views/DreamView";
import { RingsView } from "./views/RingsView";
import { FlashdriveView } from "./views/FlashdriveView";
import { ApplianceDrawer } from "./views/ApplianceDrawer";

type Tab = "home" | "convo" | "map" | "dream" | "rings" | "drive";

export function App() {
  const [tab, setTab] = useState<Tab>("home");
  const [status, setStatus] = useState<StatusPayload | null>(null);
  const [cluster, setCluster] = useState<ClusterPayload | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [pendingPrompt, setPendingPrompt] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refreshCluster = useCallback(async (probe = false) => {
    try {
      const c = await apiGet<ClusterPayload>(probe ? "/api/cluster?probe=true" : "/api/cluster");
      setCluster(c);
    } catch {
      // Cluster endpoint optional on older daemons; gracefully retain single-node readout
    }
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const data = await apiGet<StatusPayload>("/api/status");
      setStatus(data);
      if (data.cluster) setCluster(data.cluster);
      setLoadError(null);
    } catch (e: any) {
      setLoadError(e.message || "Cannot reach Morel daemon");
    }
    refreshCluster();
  }, [refreshCluster]);

  useEffect(() => {
    refreshStatus();
    const timer = setInterval(refreshStatus, 8000);
    return () => clearInterval(timer);
  }, [refreshStatus]);

  // Keyboard shortcuts 1-5 for Home / Convo / Map / Dream / Rings when not typing
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "1") setTab("home");
      if (e.key === "2") setTab("convo");
      if (e.key === "3") setTab("map");
      if (e.key === "4") setTab("dream");
      if (e.key === "5") setTab("rings");
      if (e.key === "6") setTab("drive");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  async function toggleAirGap() {
    if (!status) return;
    await apiPost("/api/settings", { updates: { air_gapped: !status.settings.air_gapped } });
    refreshStatus();
  }

  function jumpToConvo(prompt?: string) {
    if (prompt) setPendingPrompt(prompt);
    setTab("convo");
  }

  const clusterInfo = useMemo(
    () => (status ? normalizeCluster(cluster ?? status.cluster, status.hardware) : null),
    [cluster, status]
  );

  if (!status || !clusterInfo) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-[#050505] p-6 font-mono text-xs text-zinc-400">
        {loadError ? (
          <div className="border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-4 py-3 text-[#FF5E5B]">
            {loadError} — start the local daemon with <code>softos up</code>
          </div>
        ) : (
          <div>Connecting to local SoftOS silicon daemon...</div>
        )}
      </div>
    );
  }

  const airGapped = Boolean(status.settings.air_gapped);
  const navItems: { id: Tab; label: string; icon: typeof Home }[] = [
    { id: "home", label: "Home", icon: Home },
    { id: "convo", label: "Convo", icon: MessageSquare },
    { id: "map", label: "Map", icon: MapIcon },
    { id: "dream", label: "Dream", icon: Moon },
    { id: "rings", label: "Rings", icon: Shield },
    { id: "drive", label: "Drive", icon: HardDrive },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-[#050505] text-zinc-100">
      {/* Top Architectural Bar */}
      <header className="sticky top-0 z-30 flex h-[52px] items-center justify-between border-b border-zinc-800 bg-[#050505]/95 px-4 backdrop-blur">
        <div className="flex items-center gap-3">
          <button onClick={() => setTab("home")} className="flex items-center gap-2.5">
            <span className="relative flex h-5 w-5 items-center justify-center rounded-[3px] border border-[#45F3FF]/60 bg-[#0B0C10]">
              <span className="h-2 w-2 rounded-[1px] bg-[#0EA5E9]" />
              <span className="absolute -right-[2px] -bottom-[2px] h-1.5 w-1.5 rounded-[1px] bg-[#F59E0B]" />
            </span>
            <span className="font-display text-sm font-bold tracking-[0.16em] text-zinc-100">
              SOFT OS
            </span>
          </button>
          {clusterInfo.isMultiNode ? (
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              title="Open Mycelium Distributed Silicon Mesh"
              className="hidden items-center gap-1.5 rounded-[2px] border border-[#45F3FF]/60 bg-[#45F3FF]/10 px-2.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[#45F3FF] tabular-nums transition hover:bg-[#45F3FF]/20 sm:inline-flex"
            >
              <span className="h-1.5 w-1.5 animate-pulse bg-[#45F3FF]" />
              CLUSTER: {clusterInfo.activeNodeCount} NODES · {clusterInfo.pooledMemoryGb} GB POOLED
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              title="Single-node silicon — click to pool spare Macs/PCs into Mycelium Mesh"
              className="hidden border-l border-zinc-800 pl-3 font-mono text-[11px] text-zinc-500 tabular-nums transition hover:text-zinc-300 md:inline"
            >
              {status.hardware.cpu_brand} · {status.hardware.total_ram_gb} GB
            </button>
          )}
          {status.dream_running && (
            <span className="flex items-center gap-1.5 border border-[#FFC857]/60 bg-[#FFC857]/15 px-2 py-0.5 font-mono text-[10px] text-[#FFC857]">
              <span className="h-1.5 w-1.5 animate-pulse bg-[#FFC857]" />
              DREAMING
            </span>
          )}
        </div>

        {/* Center 4-Pillar Navigation (Truffle's Home / Convo / Map / Dream) */}
        <nav className="hidden items-center gap-1 sm:flex">
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            const isDream = id === "dream";
            return (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`flex items-center gap-1.5 border px-3.5 py-1.5 font-mono text-xs uppercase tracking-wider transition ${
                  active
                    ? isDream
                      ? "border-[#FFC857]/60 bg-[#FFC857]/10 text-[#FFC857]"
                      : "border-[#45F3FF]/60 bg-[#45F3FF]/10 text-[#45F3FF]"
                    : "border-transparent text-zinc-400 hover:border-zinc-800 hover:text-zinc-100"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            );
          })}
        </nav>

        {/* Right Privacy & Hardware Controls */}
        <div className="flex items-center gap-2">
          <button
            onClick={toggleAirGap}
            title="Toggle Verifiable Air-Gap Mode"
            className={`flex items-center gap-1.5 border px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider transition ${
              airGapped
                ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-400 hover:bg-emerald-500/20"
                : "border-[#FFC857]/50 bg-[#FFC857]/10 text-[#FFC857] hover:bg-[#FFC857]/20"
            }`}
          >
            {airGapped ? <ShieldCheck className="h-3.5 w-3.5" /> : <ShieldAlert className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">{airGapped ? "Air-Gap ON" : "Network ON"}</span>
          </button>

          <button
            onClick={() => setDrawerOpen(true)}
            title="Open Mycelium Silicon Mesh & Hardware Appliance"
            className={`flex items-center gap-1.5 border px-2.5 py-1 font-mono text-[10px] uppercase tabular-nums transition ${
              clusterInfo.isMultiNode
                ? "border-[#45F3FF]/60 bg-[#45F3FF]/10 text-[#45F3FF] hover:bg-[#45F3FF]/20"
                : "border-zinc-800 bg-[#0B0C10] text-zinc-300 hover:border-[#45F3FF]/60 hover:text-[#45F3FF]"
            }`}
          >
            {clusterInfo.isMultiNode ? (
              <Layers className="h-3.5 w-3.5" />
            ) : (
              <Cpu className="h-3.5 w-3.5" />
            )}
            <span className="hidden md:inline">
              {clusterInfo.isMultiNode ? `Mesh (${clusterInfo.activeNodeCount})` : "Node"}
            </span>
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 pb-16 sm:pb-0">
        {tab === "home" && (
          <HomeView
            status={status}
            clusterInfo={clusterInfo}
            onJumpConvo={jumpToConvo}
            onJumpTab={setTab}
            onOpenAppliance={() => setDrawerOpen(true)}
            onStatusRefresh={refreshStatus}
          />
        )}
        {tab === "convo" && (
          <ConvoView
            status={status}
            pendingPrompt={pendingPrompt}
            onConsumePendingPrompt={() => setPendingPrompt(null)}
            onStatusRefresh={refreshStatus}
          />
        )}
        {tab === "map" && (
          <MapView onAskAbout={jumpToConvo} onStatusRefresh={refreshStatus} />
        )}
        {tab === "dream" && (
          <DreamView status={status} onStatusRefresh={refreshStatus} />
        )}
        {tab === "rings" && (
          <RingsView
            status={status}
            clusterInfo={clusterInfo}
            onClusterRefresh={refreshCluster}
          />
        )}
        {tab === "drive" && <FlashdriveView />}
      </main>

      {/* Mobile Bottom PWA Nav */}
      <nav className="fixed bottom-0 left-0 right-0 z-30 grid grid-cols-6 border-t border-zinc-800 bg-[#050505]/95 backdrop-blur sm:hidden">
        {navItems.map(({ id, label, icon: Icon }) => {
          const active = tab === id;
          return (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`flex flex-col items-center justify-center gap-1 py-2.5 font-mono text-[10px] uppercase ${
                active ? (id === "dream" ? "text-[#FFC857]" : "text-[#45F3FF]") : "text-zinc-500"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          );
        })}
      </nav>

      <ApplianceDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        status={status}
        cluster={cluster ?? status.cluster ?? null}
        clusterInfo={clusterInfo}
        onStatusRefresh={refreshStatus}
        onClusterRefresh={refreshCluster}
      />
    </div>
  );
}
