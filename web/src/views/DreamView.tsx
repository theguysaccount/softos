import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BatteryCharging,
  Check,
  CheckCircle2,
  Download,
  FlaskConical,
  GitCommitHorizontal,
  GitCompareArrows,
  Layers,
  Loader2,
  Moon,
  Package,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  apiDelete,
  apiDownload,
  apiGet,
  apiPost,
  apiPut,
  apiUpload,
  formatRelativeTime,
  withAuthQuery,
  type CartridgeBenchmarks,
  type CartridgeManifest,
  type CartridgeRecord,
  type ConsolidationMetrics,
  type DreamExample,
  type DreamRun,
  type DreamStatusPayload,
  type LossPoint,
  type PreferencePair,
  type ProbeResult,
  type StatusPayload,
} from "../api";

interface Props {
  status: StatusPayload;
  onStatusRefresh: () => void;
}

const DREAM_STAGES = [
  { id: "distill", label: "Distill", keys: ["distilling"] },
  { id: "scrub", label: "Scrub PII", keys: ["scrubbing"] },
  {
    id: "probe_base",
    label: "Teacher KL",
    keys: ["probing_before", "releasing_memory", "capturing_teacher", "teacher_capture", "kl_capture"],
  },
  { id: "train", label: "KL + ORPO", keys: ["training", "consolidating", "orpo"] },
  { id: "validate", label: "Verify NLL", keys: ["validating", "probing_after", "evaluating_nll"] },
  { id: "hotswap", label: "Hot-Swap", keys: ["completed"] },
] as const;

function stageIndexForKey(stageKey: string | null): number {
  if (!stageKey) return -1;
  const k = stageKey.toLowerCase();
  for (let i = 0; i < DREAM_STAGES.length; i++) {
    if ((DREAM_STAGES[i].keys as readonly string[]).includes(k)) return i;
  }
  return -1;
}

function LossChart({ points }: { points: LossPoint[] }) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const sortedPoints = useMemo(
    () => [...points].sort((a, b) => a.step - b.step),
    [points]
  );
  const trainPts = useMemo(
    () => sortedPoints.filter((p) => p.train_loss !== null && p.train_loss !== undefined),
    [sortedPoints]
  );
  const valPts = useMemo(
    () => sortedPoints.filter((p) => p.val_loss !== null && p.val_loss !== undefined),
    [sortedPoints]
  );
  const klPts = useMemo(
    () => sortedPoints.filter((p) => p.kl_loss !== null && p.kl_loss !== undefined),
    [sortedPoints]
  );
  const orpoPts = useMemo(
    () => sortedPoints.filter((p) => p.orpo_loss !== null && p.orpo_loss !== undefined),
    [sortedPoints]
  );

  const { minY, maxY, maxStep } = useMemo(() => {
    const vals: number[] = [];
    let ms = 1;
    for (const p of sortedPoints) {
      if (p.train_loss !== null && p.train_loss !== undefined) vals.push(p.train_loss);
      if (p.val_loss !== null && p.val_loss !== undefined) vals.push(p.val_loss);
      if (p.kl_loss !== null && p.kl_loss !== undefined) vals.push(p.kl_loss);
      if (p.orpo_loss !== null && p.orpo_loss !== undefined) vals.push(p.orpo_loss);
      if (p.step > ms) ms = p.step;
    }
    if (vals.length === 0) return { minY: 0, maxY: 4, maxStep: 10 };
    const lo = Math.max(0, Math.min(...vals) * 0.85);
    const hi = Math.max(...vals) * 1.1;
    return { minY: lo, maxY: hi <= lo ? lo + 1 : hi, maxStep: Math.max(ms, 2) };
  }, [sortedPoints]);

  if (sortedPoints.length === 0) {
    return (
      <div className="flex h-52 items-center justify-center rounded-[2px] border border-dashed border-zinc-800 bg-[#050505] font-mono text-xs text-zinc-500">
        No LoRA training curve recorded yet. Queue 2+ memories and run your first Dream pass.
      </div>
    );
  }

  const W = 640;
  const H = 200;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const iw = W - padL - padR;
  const ih = H - padT - padB;

  const sx = (step: number) => padL + (step / maxStep) * iw;
  const sy = (val: number) => padT + (1 - (val - minY) / (maxY - minY)) * ih;

  const toPath = (list: { x: number; y: number }[]) =>
    list.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  const trainCoords = trainPts.map((p) => ({ x: sx(p.step), y: sy(p.train_loss!), pt: p }));
  const valCoords = valPts.map((p) => ({ x: sx(p.step), y: sy(p.val_loss!), pt: p }));
  const klCoords = klPts.map((p) => ({ x: sx(p.step), y: sy(p.kl_loss!), pt: p }));
  const orpoCoords = orpoPts.map((p) => ({ x: sx(p.step), y: sy(p.orpo_loss!), pt: p }));

  const hoveredPoint = hoveredIdx !== null ? sortedPoints[hoveredIdx] ?? null : null;
  const hoveredX = hoveredPoint ? sx(hoveredPoint.step) : null;

  function handleMouseMove(e: React.MouseEvent<SVGSVGElement>) {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * W;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < sortedPoints.length; i++) {
      const d = Math.abs(sx(sortedPoints[i].step) - svgX);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    setHoveredIdx(bestIdx);
  }

  const tooltipOnLeft = hoveredX !== null && hoveredX > W * 0.62;

  return (
    <div className="relative rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px]">
        <span className="uppercase tracking-wider text-zinc-400">
          KL Distillation + ORPO Loss Curve{" "}
          <span className="text-zinc-600">· hover to inspect step telemetry</span>
        </span>
        <div className="flex flex-wrap items-center gap-3.5">
          <span className="flex items-center gap-1.5 text-[#45F3FF]">
            <span className="inline-block h-1.5 w-3 bg-[#45F3FF]" />
            Total Loss
          </span>
          {klCoords.length > 0 && (
            <span className="flex items-center gap-1.5 text-[#FFC857]">
              <span className="inline-block h-1.5 w-3 bg-[#FFC857]" />
              Sparse KL
            </span>
          )}
          {orpoCoords.length > 0 && (
            <span className="flex items-center gap-1.5 text-[#FF5E5B]">
              <span className="inline-block h-1.5 w-3 bg-[#FF5E5B]" />
              ORPO
            </span>
          )}
          <span className="flex items-center gap-1.5 text-emerald-400">
            <span className="inline-block h-1.5 w-3 bg-emerald-400" />
            Val Loss
          </span>
        </div>
      </div>

      <div className="relative">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoveredIdx(null)}
          className="h-48 w-full cursor-crosshair"
        >
          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const y = padT + frac * ih;
            const label = maxY - frac * (maxY - minY);
            return (
              <g key={frac}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#18181B" strokeWidth={1} />
                <text
                  x={padL - 6}
                  y={y + 3}
                  textAnchor="end"
                  fill="#71717A"
                  fontSize="9"
                  fontFamily="JetBrains Mono"
                >
                  {label.toFixed(2)}
                </text>
              </g>
            );
          })}

          {hoveredX !== null && (
            <line
              x1={hoveredX}
              y1={padT}
              x2={hoveredX}
              y2={H - padB}
              stroke="#45F3FF"
              strokeOpacity={0.45}
              strokeWidth={1}
              strokeDasharray="3 2"
            />
          )}

          {klCoords.length > 1 && (
            <path
              d={toPath(klCoords)}
              fill="none"
              stroke="#FFC857"
              strokeOpacity={0.85}
              strokeWidth={1.4}
              strokeDasharray="2 2"
            />
          )}
          {orpoCoords.length > 1 && (
            <path
              d={toPath(orpoCoords)}
              fill="none"
              stroke="#FF5E5B"
              strokeOpacity={0.85}
              strokeWidth={1.4}
              strokeDasharray="3 3"
            />
          )}
          {trainCoords.length > 1 && (
            <path d={toPath(trainCoords)} fill="none" stroke="#45F3FF" strokeWidth={1.8} />
          )}
          {trainCoords.map((c, i) => {
            const active = hoveredPoint?.step === c.pt.step;
            return (
              <circle
                key={`t-${i}`}
                cx={c.x}
                cy={c.y}
                r={active ? 4.5 : 2.5}
                fill="#45F3FF"
                stroke={active ? "#FFFFFF" : "none"}
                strokeWidth={active ? 1.2 : 0}
              />
            );
          })}
          {valCoords.length > 1 && (
            <path
              d={toPath(valCoords)}
              fill="none"
              stroke="#34D399"
              strokeWidth={2}
              strokeDasharray="4 2"
            />
          )}
          {valCoords.map((c, i) => {
            const active = hoveredPoint?.step === c.pt.step;
            return (
              <circle
                key={`v-${i}`}
                cx={c.x}
                cy={c.y}
                r={active ? 5 : 3.5}
                fill="#34D399"
                stroke={active ? "#FFFFFF" : "none"}
                strokeWidth={active ? 1.2 : 0}
              />
            );
          })}

          <text x={padL} y={H - 6} fill="#71717A" fontSize="9" fontFamily="JetBrains Mono">
            Step 0
          </text>
          <text
            x={W - padR}
            y={H - 6}
            textAnchor="end"
            fill="#71717A"
            fontSize="9"
            fontFamily="JetBrains Mono"
          >
            Step {maxStep}
          </text>
        </svg>

        {/* Interactive Hover Telemetry HUD */}
        {hoveredPoint && hoveredX !== null && (
          <div
            style={{
              left: tooltipOnLeft
                ? undefined
                : `${Math.min(72, Math.max(8, (hoveredX / W) * 100 + 2))}%`,
              right: tooltipOnLeft
                ? `${Math.min(72, Math.max(8, ((W - hoveredX) / W) * 100 + 2))}%`
                : undefined,
            }}
            className="pointer-events-none absolute top-2 z-10 min-w-[170px] rounded-[2px] border border-zinc-700 bg-[#0B0C10]/95 p-2.5 font-mono text-[10px] shadow-none tabular-nums"
          >
            <div className="mb-1 border-b border-zinc-800 pb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-200">
              Step {hoveredPoint.step}
            </div>
            <div className="space-y-0.5">
              {hoveredPoint.train_loss !== null && hoveredPoint.train_loss !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-[#45F3FF]">train_loss</span>
                  <span className="text-zinc-100">{hoveredPoint.train_loss.toFixed(4)}</span>
                </div>
              )}
              {hoveredPoint.ce_loss !== null && hoveredPoint.ce_loss !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-zinc-400">ce_loss</span>
                  <span className="text-zinc-200">{hoveredPoint.ce_loss.toFixed(4)}</span>
                </div>
              )}
              {hoveredPoint.kl_loss !== null && hoveredPoint.kl_loss !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-[#FFC857]">kl_loss</span>
                  <span className="text-[#FFC857]">{hoveredPoint.kl_loss.toFixed(4)}</span>
                </div>
              )}
              {hoveredPoint.orpo_loss !== null && hoveredPoint.orpo_loss !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-[#FF5E5B]">orpo_loss</span>
                  <span className="text-[#FF5E5B]">{hoveredPoint.orpo_loss.toFixed(4)}</span>
                </div>
              )}
              {hoveredPoint.val_loss !== null && hoveredPoint.val_loss !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-emerald-400">val_loss</span>
                  <span className="text-zinc-100">{hoveredPoint.val_loss.toFixed(4)}</span>
                </div>
              )}
              {hoveredPoint.tok_sec !== null && hoveredPoint.tok_sec !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-zinc-400">tok/s</span>
                  <span className="text-zinc-200">{hoveredPoint.tok_sec.toFixed(1)}</span>
                </div>
              )}
              {hoveredPoint.it_sec !== null && hoveredPoint.it_sec !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-zinc-400">it/s</span>
                  <span className="text-zinc-200">{hoveredPoint.it_sec.toFixed(2)}</span>
                </div>
              )}
              {hoveredPoint.peak_mem_gb !== null && hoveredPoint.peak_mem_gb !== undefined && (
                <div className="flex justify-between gap-3">
                  <span className="text-zinc-400">peak_mem</span>
                  <span className="text-emerald-400">{hoveredPoint.peak_mem_gb.toFixed(2)} GB</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export function DreamView({ status, onStatusRefresh }: Props) {
  const [dream, setDream] = useState<DreamStatusPayload | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [iters, setIters] = useState<number>(12);
  const itersInitializedRef = useRef(false);
  const [livePoints, setLivePoints] = useState<LossPoint[]>([]);
  const [liveLogs, setLiveLogs] = useState<string[]>([]);
  const [liveStage, setLiveStage] = useState<string | null>(null);
  const [livePiiRedacted, setLivePiiRedacted] = useState<number | null>(null);
  const [liveConsolidation, setLiveConsolidation] = useState<ConsolidationMetrics | null>(null);
  const [distillUseLlm, setDistillUseLlm] = useState(false);
  const [distillNotice, setDistillNotice] = useState<string | null>(null);

  // Manual add & inline edit states (with optional Teacher Context for KL distillation)
  const [newPrompt, setNewPrompt] = useState("");
  const [newResp, setNewResp] = useState("");
  const [newContext, setNewContext] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editPrompt, setEditPrompt] = useState("");
  const [editResp, setEditResp] = useState("");
  const [editContext, setEditContext] = useState("");
  const [savingEdit, setSavingEdit] = useState(false);

  // Contrastive ORPO preference pair states
  const [prefPrompt, setPrefPrompt] = useState("");
  const [prefChosen, setPrefChosen] = useState("");
  const [prefRejected, setPrefRejected] = useState("");
  const [prefContext, setPrefContext] = useState("");
  const [addingPref, setAddingPref] = useState(false);

  // Signed Hive Cartridges state
  const [cartridges, setCartridges] = useState<CartridgeRecord[]>([]);
  const [packName, setPackName] = useState("");
  const [packDomain, setPackDomain] = useState("");
  const [packingCartridge, setPackingCartridge] = useState(false);
  const [installingCartridge, setInstallingCartridge] = useState(false);
  const [stackWithPersonal, setStackWithPersonal] = useState(true);
  const [deletingCartridgeId, setDeletingCartridgeId] = useState<string | null>(null);
  const [cartridgeNotice, setCartridgeNotice] = useState<string | null>(null);
  const [cartridgeError, setCartridgeError] = useState<string | null>(null);
  const cartridgeInputRef = useRef<HTMLInputElement | null>(null);

  // Rebase & Backup states
  const [rebaseModel, setRebaseModel] = useState("");
  const [exporting, setExporting] = useState(false);
  const [importing, setImporting] = useState(false);
  const [backupNotice, setBackupNotice] = useState<string | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function loadCartridges() {
    try {
      const res = await apiGet<{ cartridges?: CartridgeRecord[] }>("/api/cartridges");
      if (Array.isArray(res.cartridges)) {
        setCartridges(res.cartridges);
      }
    } catch {
      // Cartridges endpoint optional on older daemons
    }
  }

  async function loadDream() {
    const data = await apiGet<DreamStatusPayload>("/api/dream/status");
    setDream(data);
    if (!itersInitializedRef.current) {
      itersInitializedRef.current = true;
      setIters(data.schedule.iters || 12);
    }
    if (!selectedRunId && data.runs.length > 0) {
      setSelectedRunId(data.runs[0].id);
    }
  }

  useEffect(() => {
    loadDream();
    loadCartridges();
    const timer = setInterval(() => {
      if (dream?.running) loadDream();
    }, 2500);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dream?.running]);

  async function triggerDream(rebase = false) {
    setErr(null);
    setBusy(true);
    setLivePoints([]);
    setLiveStage("distilling");
    setLivePiiRedacted(null);
    setLiveConsolidation(null);
    setLiveLogs(["Initializing on-device KL Sleep Consolidation + ORPO pipeline..."]);
    try {
      const res = await apiPost<{ run: DreamRun }>("/api/dream/run", {
        iters,
        rebase,
        target_model_path: rebase && rebaseModel ? rebaseModel : undefined,
      });
      setSelectedRunId(res.run.id);
      await loadDream();
      onStatusRefresh();

      // Attach live SSE telemetry stream for this Dream run (with LAN pairing token when set)
      const es = new EventSource(withAuthQuery("/api/dream/stream"));
      es.onmessage = (msg) => {
        try {
          const ev = JSON.parse(msg.data);
          if (ev.stage) setLiveStage(String(ev.stage));
          if (ev.type === "stage" && ev.stage) {
            setLiveStage(String(ev.stage));
            if (ev.message) setLiveLogs((prev) => [...prev.slice(-40), ev.message]);
          }
          if (typeof ev.pii_redacted === "number") {
            setLivePiiRedacted(ev.pii_redacted);
          } else if (typeof ev.pii_redacted_count === "number") {
            setLivePiiRedacted(ev.pii_redacted_count);
          }
          if (ev.consolidation_metrics && typeof ev.consolidation_metrics === "object") {
            setLiveConsolidation(ev.consolidation_metrics);
          }
          if (ev.type === "metric" && ev.point) {
            setLiveStage("training");
            setLivePoints((prev) => [...prev, ev.point]);
            if (ev.line) setLiveLogs((prev) => [...prev.slice(-40), ev.line]);
          } else if (ev.type === "log" && ev.line) {
            setLiveLogs((prev) => [...prev.slice(-40), ev.line]);
          } else if (ev.type === "status" && ev.message) {
            setLiveLogs((prev) => [...prev.slice(-40), ev.message]);
          } else if (ev.type === "completed") {
            setLiveStage("completed");
            es.close();
            loadDream();
            onStatusRefresh();
          } else if (ev.type === "failed") {
            setLiveStage("failed");
            es.close();
            loadDream();
            onStatusRefresh();
          }
        } catch {
          // ignore
        }
      };
      es.onerror = () => {
        es.close();
        loadDream();
        onStatusRefresh();
      };
    } catch (e: any) {
      setErr(e.message || "Failed to start Dream");
      setLiveStage(null);
    } finally {
      setBusy(false);
    }
  }

  async function distillNow() {
    setBusy(true);
    setErr(null);
    setDistillNotice(null);
    try {
      const res = await apiPost<{ added?: number; use_llm?: boolean }>("/api/dream/distill", {
        use_llm: distillUseLlm,
      });
      const added = typeof res.added === "number" ? res.added : 0;
      setDistillNotice(
        `Distilled +${added} memory example${added === 1 ? "" : "s"} (${
          res.use_llm ? "Local LLM synthesis" : "deterministic extractor"
        }).`
      );
      await loadDream();
      onStatusRefresh();
    } catch (e: any) {
      setErr(e.message || "Distillation failed");
    } finally {
      setBusy(false);
    }
  }

  async function addExample(e: React.FormEvent) {
    e.preventDefault();
    if (!newPrompt.trim() || !newResp.trim()) return;
    await apiPost("/api/dream/examples", {
      user_prompt: newPrompt.trim(),
      assistant_response: newResp.trim(),
      context_text: newContext.trim() || undefined,
      source: "manual",
    });
    setNewPrompt("");
    setNewResp("");
    setNewContext("");
    await loadDream();
    onStatusRefresh();
  }

  function startEditExample(ex: DreamExample) {
    setEditingId(ex.id);
    setEditPrompt(ex.user_prompt);
    setEditResp(ex.assistant_response);
    setEditContext(ex.context_text || "");
  }

  async function saveEditExample(id: string) {
    if (!editPrompt.trim() || !editResp.trim()) return;
    setSavingEdit(true);
    setErr(null);
    try {
      await apiPut(`/api/dream/examples/${encodeURIComponent(id)}`, {
        user_prompt: editPrompt.trim(),
        assistant_response: editResp.trim(),
        context_text: editContext.trim(),
      });
      setEditingId(null);
      await loadDream();
    } catch (e: any) {
      setErr(e.message || "Failed to save memory edit");
    } finally {
      setSavingEdit(false);
    }
  }

  async function addPreferencePair(e: React.FormEvent) {
    e.preventDefault();
    if (!prefPrompt.trim() || !prefChosen.trim() || !prefRejected.trim() || addingPref) return;
    setAddingPref(true);
    setErr(null);
    try {
      await apiPost("/api/dream/preferences", {
        prompt: prefPrompt.trim(),
        chosen: prefChosen.trim(),
        rejected: prefRejected.trim(),
        context_text: prefContext.trim() || undefined,
        source: "manual",
      });
      setPrefPrompt("");
      setPrefChosen("");
      setPrefRejected("");
      setPrefContext("");
      await loadDream();
      onStatusRefresh();
    } catch (ex: any) {
      setErr(ex.message || "Failed to add Contrastive ORPO pair");
    } finally {
      setAddingPref(false);
    }
  }

  async function togglePreferencePair(id: string, included: boolean) {
    setErr(null);
    try {
      await apiPost(`/api/dream/preferences/${encodeURIComponent(id)}/toggle`, { included });
      await loadDream();
    } catch (ex: any) {
      setErr(ex.message || "Failed to toggle preference pair");
    }
  }

  async function deletePreferencePair(id: string) {
    setErr(null);
    try {
      await apiDelete(`/api/dream/preferences/${encodeURIComponent(id)}`);
      await loadDream();
      onStatusRefresh();
    } catch (ex: any) {
      setErr(ex.message || "Failed to delete preference pair");
    }
  }

  async function deleteExample(id: string) {
    await apiDelete(`/api/dream/examples/${id}`);
    if (editingId === id) setEditingId(null);
    await loadDream();
    onStatusRefresh();
  }

  async function toggleExample(id: string, included: boolean) {
    await apiPost(`/api/dream/examples/${id}/toggle`, { included });
    await loadDream();
  }

  async function activateAdapter(id: string) {
    await apiPost(`/api/dream/adapters/${id}/activate`);
    await loadDream();
    onStatusRefresh();
  }

  async function updateSchedule(patch: Record<string, any>) {
    await apiPost("/api/settings", { updates: patch });
    await loadDream();
    onStatusRefresh();
  }

  async function handlePackCartridge(e: React.FormEvent) {
    e.preventDefault();
    const cleanName = packName.trim();
    const cleanDomain = packDomain.trim();
    if (!cleanName || !cleanDomain || packingCartridge) return;
    setPackingCartridge(true);
    setCartridgeError(null);
    setCartridgeNotice(null);
    try {
      const res = await apiPost<{
        ok?: boolean;
        cartridge: CartridgeRecord;
        download_url?: string;
      }>("/api/cartridges/pack", {
        adapter_id: dream?.active_adapter?.id,
        name: cleanName,
        domain: cleanDomain,
      });
      const slug = cleanName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "hive";
      const dlUrl = res.download_url || res.cartridge.download_url || `/api/cartridges/${encodeURIComponent(res.cartridge.id)}/download`;
      await apiDownload(dlUrl, `${slug}.morel-cartridge.zip`);
      setPackName("");
      setPackDomain("");
      setCartridgeNotice(
        `Packed & downloaded signed cartridge "${res.cartridge.name}" (SHA-256 ${res.cartridge.sha256.slice(0, 12)}…).`
      );
      await loadCartridges();
    } catch (ex: any) {
      setCartridgeError(ex.message || "Failed to pack active adapter into signed cartridge");
    } finally {
      setPackingCartridge(false);
    }
  }

  async function handleInstallCartridge(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || installingCartridge) return;
    setInstallingCartridge(true);
    setCartridgeError(null);
    setCartridgeNotice(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("stack_with_personal", stackWithPersonal ? "true" : "false");
      const res = await apiUpload<{
        ok?: boolean;
        cartridge: CartridgeRecord;
        stacked_adapter?: { id?: string; name?: string } | null;
        svd_metrics?: Record<string, any> | null;
      }>("/api/cartridges/install", fd);
      const svdErr =
        typeof res.svd_metrics?.frobenius_error === "number"
          ? ` · SVD err ${res.svd_metrics.frobenius_error.toFixed(6)}`
          : typeof res.svd_metrics?.max_relative_error === "number"
          ? ` · SVD err ${res.svd_metrics.max_relative_error.toFixed(6)}`
          : "";
      setCartridgeNotice(
        res.stacked_adapter?.name
          ? `Verified & installed "${res.cartridge.name}" — auto-stacked onto Personal LoRA as ${res.stacked_adapter.name}${svdErr}.`
          : `Verified & installed signed cartridge "${res.cartridge.name}" (SHA-256 ${res.cartridge.sha256.slice(0, 12)}…).`
      );
      await loadCartridges();
      await loadDream();
      onStatusRefresh();
    } catch (ex: any) {
      setCartridgeError(ex.message || "Cartridge verification or install failed");
    } finally {
      setInstallingCartridge(false);
    }
  }

  async function handleDeleteCartridge(id: string) {
    if (deletingCartridgeId) return;
    setDeletingCartridgeId(id);
    setCartridgeError(null);
    setCartridgeNotice(null);
    try {
      const res = await apiDelete<{ ok?: boolean; cartridges?: CartridgeRecord[] }>(
        `/api/cartridges/${encodeURIComponent(id)}`
      );
      if (Array.isArray(res.cartridges)) {
        setCartridges(res.cartridges);
      } else {
        await loadCartridges();
      }
      setCartridgeNotice(`Removed cartridge ${id}.`);
      await loadDream();
      onStatusRefresh();
    } catch (ex: any) {
      setCartridgeError(ex.message || `Failed to delete cartridge ${id}`);
    } finally {
      setDeletingCartridgeId(null);
    }
  }

  function parseCartridgeManifest(c: CartridgeRecord): CartridgeManifest | null {
    if (c.manifest && typeof c.manifest === "object") return c.manifest;
    if (c.manifest_json) {
      try {
        return JSON.parse(c.manifest_json) as CartridgeManifest;
      } catch {
        return null;
      }
    }
    return null;
  }

  function formatCartridgeBenchmark(c: CartridgeRecord): string | null {
    const manifest = parseCartridgeManifest(c);
    const bm: CartridgeBenchmarks | null = (c.benchmarks || manifest?.benchmarks || null) as CartridgeBenchmarks | null;
    if (!bm || typeof bm !== "object") return null;
    const before = bm.zero_ctx_nll_before ?? bm.nll_before;
    const after = bm.zero_ctx_nll_after ?? bm.nll_after;
    const pct = bm.nll_reduction_pct;
    if (typeof before === "number" && typeof after === "number") {
      const pctTxt =
        typeof pct === "number"
          ? ` (${pct >= 0 ? `-${pct.toFixed(1)}%` : `+${Math.abs(pct).toFixed(1)}%`})`
          : "";
      return `NLL ${before.toFixed(2)} → ${after.toFixed(2)}${pctTxt}`;
    }
    if (typeof pct === "number") {
      return `NLL ${pct >= 0 ? `-${pct.toFixed(1)}%` : `+${Math.abs(pct).toFixed(1)}%`}`;
    }
    if (typeof bm.val_loss === "number") {
      return `val_loss ${bm.val_loss.toFixed(3)}`;
    }
    return null;
  }

  async function handleExportBrain() {
    setExporting(true);
    setErr(null);
    setBackupNotice(null);
    try {
      await apiDownload("/api/dream/export", "morel-brain-backup.zip");
      setBackupNotice("Exported portable brain archive (.zip) with LoRA weights & memories.");
    } catch (e: any) {
      setErr(e.message || "Brain export failed");
    } finally {
      setExporting(false);
    }
  }

  async function handleImportBrain(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setImporting(true);
    setErr(null);
    setBackupNotice(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiUpload<{
        ok?: boolean;
        examples_imported?: number;
        examples_skipped?: number;
        adapter?: { name?: string } | null;
      }>("/api/dream/import", fd);
      setBackupNotice(
        `Imported ${res.examples_imported ?? 0} memories${
          res.examples_skipped ? ` (${res.examples_skipped} skipped)` : ""
        }${res.adapter?.name ? ` · restored adapter ${res.adapter.name}` : ""}.`
      );
      await loadDream();
      onStatusRefresh();
    } catch (ex: any) {
      setErr(ex.message || "Brain import failed");
    } finally {
      setImporting(false);
    }
  }

  if (!dream) {
    return <div className="p-8 font-mono text-xs text-zinc-500">Loading Dream engine...</div>;
  }

  const activeRun = dream.runs.find((r) => r.id === selectedRunId) || dream.runs[0] || null;
  const chartPoints =
    dream.running && livePoints.length > 0 ? livePoints : activeRun?.loss_history || [];
  const logText =
    dream.running && liveLogs.length > 0
      ? liveLogs.join("\n")
      : activeRun?.log_tail || "Dream logs will appear here when a LoRA training pass runs.";

  const includedCount = dream.examples.filter((e) => e.included).length;
  const preferences: PreferencePair[] = Array.isArray(dream.preferences) ? dream.preferences : [];
  const activePrefsCount = preferences.filter((p) => Boolean(p.included)).length;

  const cm: ConsolidationMetrics | null =
    (activeRun?.consolidation_metrics &&
    Object.keys(activeRun.consolidation_metrics).length > 0
      ? activeRun.consolidation_metrics
      : liveConsolidation) || null;

  const hasZeroCtxNll =
    cm &&
    typeof cm.zero_ctx_nll_before === "number" &&
    typeof cm.zero_ctx_nll_after === "number";
  const nllDropPct =
    hasZeroCtxNll && cm!.zero_ctx_nll_before! > 0
      ? typeof cm!.nll_reduction_pct === "number"
        ? cm!.nll_reduction_pct
        : ((cm!.zero_ctx_nll_before! - cm!.zero_ctx_nll_after!) / cm!.zero_ctx_nll_before!) * 100
      : null;

  const hasOrpoMargin =
    cm &&
    typeof cm.orpo_margin_before === "number" &&
    typeof cm.orpo_margin_after === "number";
  const orpoGain =
    hasOrpoMargin
      ? typeof cm!.orpo_margin_gain === "number"
        ? cm!.orpo_margin_gain
        : cm!.orpo_margin_after! - cm!.orpo_margin_before!
      : null;

  // Determine stepper progression
  const isRunning = dream.running;
  const currentStageIdx = isRunning
    ? Math.max(0, stageIndexForKey(liveStage))
    : activeRun?.status === "completed"
    ? DREAM_STAGES.length
    : activeRun?.status === "failed"
    ? Math.max(0, stageIndexForKey(liveStage))
    : -1;

  const piiCount =
    isRunning && livePiiRedacted !== null
      ? livePiiRedacted
      : activeRun?.pii_redacted ?? activeRun?.pii_redacted_count ?? null;

  const probeResults: ProbeResult[] = Array.isArray(activeRun?.probe_results)
    ? activeRun.probe_results
    : [];

  return (
    <div className="mx-auto max-w-7xl space-y-5 px-4 py-6 sm:px-6">
      {/* Dream Hero Control Deck */}
      <div className="rounded-[2px] border border-[#FFC857]/35 bg-[#0B0C10] p-5">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] uppercase tracking-widest text-[#FFC857]">
              <Moon className={`h-3.5 w-3.5 ${dream.running ? "animate-pulse" : ""}`} />
              <span>
                Context-to-Weights KL Sleep Consolidation + Contrastive ORPO · {dream.backend}
              </span>
              <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1.5 py-0.2 text-[9px] text-[#FFC857]">
                {(dream.consolidation_mode || cm?.mode || "kl-orpo").toUpperCase()}
              </span>
            </div>
            <h1 className="mt-1 font-display text-2xl font-semibold text-zinc-50">
              Compile daytime RAG context into zero-prompt weights. Suppress mistakes via ORPO.
            </h1>
            <p className="mt-1 text-xs text-zinc-400">
              Active Base: <code className="text-zinc-200">{status.engine.active_model_name}</code>{" "}
              · Active Adapter:{" "}
              <span className="font-mono text-[#FFC857]">
                {dream.active_adapter ? dream.active_adapter.name : "None (Frozen Base)"}
              </span>{" "}
              · Power:{" "}
              <span
                className={
                  dream.on_ac_power ? "font-mono text-emerald-400" : "font-mono text-zinc-400"
                }
              >
                {dream.on_ac_power ? "AC Power Attached" : `Battery (${dream.battery_percent ?? "?"}%)`}
              </span>
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap items-center gap-2">
            <select
              value={iters}
              onChange={(e) => setIters(Number(e.target.value))}
              disabled={dream.running}
              className="rounded-[2px] border border-zinc-800 bg-[#050505] px-2.5 py-2 font-mono text-xs text-zinc-200 outline-none focus:border-[#FFC857]"
            >
              <option value={6}>6 steps (quick)</option>
              <option value={12}>12 steps (standard)</option>
              <option value={24}>24 steps (deep)</option>
              <option value={48}>48 steps (overnight)</option>
            </select>

            <button
              type="button"
              onClick={() => setDistillUseLlm((v) => !v)}
              title="Toggle local LLM synthesis pass during distillation"
              className={`flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border px-2.5 py-2 font-mono text-[11px] transition ${
                distillUseLlm
                  ? "border-[#45F3FF]/60 bg-[#45F3FF]/15 text-[#45F3FF]"
                  : "border-zinc-800 bg-[#050505] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
              }`}
            >
              <span
                className={`inline-block h-1.5 w-1.5 ${
                  distillUseLlm ? "bg-[#45F3FF]" : "bg-zinc-600"
                }`}
              />
              LLM Synthesis
            </button>

            <button
              type="button"
              onClick={distillNow}
              disabled={busy || dream.running}
              className="flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-xs text-zinc-300 hover:border-zinc-600 disabled:opacity-40"
            >
              <Sparkles className="h-3.5 w-3.5 text-[#45F3FF]" />
              Distill ({dream.undreamed_turns})
            </button>

            <button
              type="button"
              onClick={() => triggerDream(false)}
              disabled={busy || dream.running}
              className="flex items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#FFC857]/70 bg-[#FFC857]/15 px-4 py-2 font-mono text-xs font-medium uppercase tracking-wider text-[#FFC857] transition hover:bg-[#FFC857]/25 disabled:opacity-40"
            >
              {dream.running ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  Dreaming...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  Dream Now
                </>
              )}
            </button>
          </div>
        </div>

        {/* Mathematical Sleep Consolidation & Contrastive ORPO Telemetry Proof Cards */}
        <div className="mt-4 grid gap-2.5 border-t border-zinc-800 pt-3.5 md:grid-cols-3">
          {/* Card 1: Zero-Context Student NLL */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
            <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <span>Zero-Context Recall NLL</span>
              {hasZeroCtxNll && nllDropPct !== null && (
                <span
                  className={`rounded-[2px] border px-1.5 py-0.2 tabular-nums ${
                    cm!.zero_ctx_nll_after! < cm!.zero_ctx_nll_before!
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                      : "border-zinc-700 text-zinc-400"
                  }`}
                >
                  {nllDropPct >= 0 ? `-${nllDropPct.toFixed(1)}% NLL` : `+${Math.abs(nllDropPct).toFixed(1)}%`}
                </span>
              )}
            </div>
            <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-zinc-100">
              {hasZeroCtxNll ? (
                <span>
                  <span className="text-zinc-400">{cm!.zero_ctx_nll_before!.toFixed(3)}</span>
                  <span className="mx-1.5 text-zinc-600">→</span>
                  <span className="text-emerald-400">{cm!.zero_ctx_nll_after!.toFixed(3)}</span>
                </span>
              ) : (
                <span className="text-sm font-normal text-zinc-500">Awaiting KL Dream run</span>
              )}
            </div>
            <div className="mt-1 font-mono text-[10px] text-zinc-500">
              Student evaluated on bare question Q with 0 RAG prompt tokens
            </div>
          </div>

          {/* Card 2: Context Tokens Compressed into Weights */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
            <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <span>Context Tokens Compressed</span>
              {typeof cm?.kl_distill_items === "number" && cm.kl_distill_items > 0 && (
                <span className="rounded-[2px] border border-[#45F3FF]/40 bg-[#45F3FF]/10 px-1.5 py-0.2 text-[#45F3FF] tabular-nums">
                  {cm.kl_distill_items} KL {cm.kl_distill_items === 1 ? "item" : "items"}
                </span>
              )}
            </div>
            <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-[#45F3FF]">
              {typeof cm?.context_tokens_compressed === "number" ? (
                <span>{cm.context_tokens_compressed.toLocaleString()} tok → LoRA</span>
              ) : (
                <span className="text-sm font-normal text-zinc-500">0 tok compiled yet</span>
              )}
            </div>
            <div className="mt-1 font-mono text-[10px] text-zinc-500 tabular-nums">
              {cm?.top_k
                ? `Sparse Top-K=${cm.top_k} Teacher logits (T=${cm.temperature ?? 1.5})`
                : "Top-16 frozen Teacher logits distilled into Student weights"}
            </div>
          </div>

          {/* Card 3: ORPO Preference Win Margin */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
            <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <span>ORPO Preference Win Margin</span>
              {hasOrpoMargin && orpoGain !== null ? (
                <span
                  className={`rounded-[2px] border px-1.5 py-0.2 tabular-nums ${
                    orpoGain > 0
                      ? "border-[#FFC857]/40 bg-[#FFC857]/10 text-[#FFC857]"
                      : "border-zinc-700 text-zinc-400"
                  }`}
                >
                  {orpoGain >= 0 ? `+${orpoGain.toFixed(3)}` : orpoGain.toFixed(3)} log-odds
                </span>
              ) : (
                <span className="rounded-[2px] border border-zinc-800 px-1.5 py-0.2 text-zinc-500 tabular-nums">
                  {activePrefsCount} queued
                </span>
              )}
            </div>
            <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-zinc-100">
              {hasOrpoMargin ? (
                <span>
                  <span className="text-zinc-400">{cm!.orpo_margin_before!.toFixed(3)}</span>
                  <span className="mx-1.5 text-zinc-600">→</span>
                  <span className="text-[#FFC857]">{cm!.orpo_margin_after!.toFixed(3)}</span>
                </span>
              ) : (
                <span className="text-sm font-normal text-zinc-500">
                  {activePrefsCount > 0
                    ? `${activePrefsCount} Chosen ≻ Rejected ready`
                    : "No ORPO pairs evaluated"}
                </span>
              )}
            </div>
            <div className="mt-1 font-mono text-[10px] text-zinc-500">
              Monolithic Chosen ≻ Rejected odds ratio · 0 extra ref-model RAM
            </div>
          </div>
        </div>

        {/* Live Dream Pipeline Stage Stepper + PII Scrubber Badge */}
        <div className="mt-4 border-t border-zinc-800 pt-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="grid flex-1 grid-cols-2 gap-1.5 sm:grid-cols-6">
              {DREAM_STAGES.map((stage, idx) => {
                const isDone =
                  (!isRunning && activeRun?.status === "completed") ||
                  (currentStageIdx > idx && currentStageIdx >= 0);
                const isActive = isRunning && currentStageIdx === idx;
                const isFailed =
                  !isRunning && activeRun?.status === "failed" && currentStageIdx === idx;
                return (
                  <div
                    key={stage.id}
                    className={`flex items-center gap-1.5 rounded-[2px] border px-2.5 py-1.5 font-mono text-[10px] uppercase tracking-wider transition ${
                      isFailed
                        ? "border-[#FF5E5B]/60 bg-[#FF5E5B]/15 text-[#FF5E5B]"
                        : isActive
                        ? "border-[#FFC857]/70 bg-[#FFC857]/15 text-[#FFC857]"
                        : isDone
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                        : "border-zinc-800 bg-[#050505] text-zinc-500"
                    }`}
                  >
                    {isActive ? (
                      <Loader2 className="h-3 w-3 shrink-0 animate-spin" />
                    ) : isDone ? (
                      <Check className="h-3 w-3 shrink-0" />
                    ) : (
                      <span className="inline-block h-1.5 w-1.5 shrink-0 bg-current opacity-60" />
                    )}
                    <span className="truncate">{stage.label}</span>
                  </div>
                );
              })}
            </div>

            {/* PII Scrubber Verification Badge */}
            {piiCount !== null && (
              <div className="flex shrink-0 items-center gap-1.5 rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1.5 font-mono text-[10px] text-emerald-400 tabular-nums">
                <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                {piiCount > 0
                  ? `${piiCount} secret${piiCount === 1 ? "" : "s"} scrubbed before weight training`
                  : "0 secrets leaked · PII scrubber verified"}
              </div>
            )}
          </div>
        </div>

        {/* Overnight Hardware Guard Schedule */}
        <div className="mt-3.5 flex flex-wrap items-center gap-4 border-t border-zinc-800 pt-3 font-mono text-[11px] text-zinc-400">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={dream.schedule.enabled}
              onChange={(e) => updateSchedule({ dream_enabled: e.target.checked })}
              className="accent-[#FFC857]"
            />
            Auto-Dream nightly at
            <select
              value={dream.schedule.hour_local}
              onChange={(e) => updateSchedule({ dream_hour_local: Number(e.target.value) })}
              className="rounded-[2px] border border-zinc-800 bg-[#050505] px-1.5 py-0.5 text-zinc-200"
            >
              {[0, 1, 2, 3, 4, 5, 22, 23].map((h) => (
                <option key={h} value={h}>
                  {String(h).padStart(2, "0")}:00
                </option>
              ))}
            </select>
          </label>
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={dream.schedule.require_ac_power}
              onChange={(e) => updateSchedule({ dream_require_ac_power: e.target.checked })}
              className="accent-[#FFC857]"
            />
            <BatteryCharging className="h-3.5 w-3.5 text-emerald-400" />
            Require AC power &amp; idle laptop
          </label>
          <span className="text-zinc-500">
            · Inference weights auto-unload during Dream to prevent OOM on 8–16 GB machines
          </span>
        </div>

        {distillNotice && (
          <div className="mt-3 rounded-[2px] border border-[#45F3FF]/40 bg-[#45F3FF]/10 px-3 py-2 font-mono text-xs text-[#45F3FF]">
            {distillNotice}
          </div>
        )}
        {backupNotice && (
          <div className="mt-3 rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 font-mono text-xs text-emerald-400">
            {backupNotice}
          </div>
        )}
        {err && (
          <div className="mt-3 rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-3 py-2 font-mono text-xs text-[#FF5E5B]">
            {err}
          </div>
        )}
      </div>

      {/* Live Loss Curve + Recall Proof + Telemetry Log */}
      <div className="grid gap-5 lg:grid-cols-3">
        <div className="min-w-0 space-y-4 lg:col-span-2">
          <LossChart points={chartPoints} />

          {/* Before vs. After Dream Recall Proof Card */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-200">
                <FlaskConical className="h-3.5 w-3.5 text-[#FFC857]" />
                Before vs. After Dream Recall Proof
              </div>
              <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
                {probeResults.length > 0
                  ? `${probeResults.length} held-out probe${probeResults.length === 1 ? "" : "s"} evaluated`
                  : "Held-out memory verification"}
              </span>
            </div>

            {probeResults.length === 0 ? (
              <div className="p-4 font-mono text-[11px] text-zinc-500">
                {activeRun
                  ? "No before/after recall probes were captured on this run. Run Dream with a loaded local model and 2+ curated memories to record side-by-side recall proof."
                  : "Complete your first LoRA Dream run to compare Frozen Base answers against your Newly Dreamed adapter side-by-side."}
              </div>
            ) : (
              <div className="divide-y divide-zinc-800">
                {probeResults.map((pr, idx) => (
                  <div key={idx} className="p-4 space-y-2.5">
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <div className="text-xs font-medium text-zinc-100">
                        <span className="mr-1.5 font-mono text-[10px] uppercase text-[#45F3FF]">
                          PROBE #{idx + 1}
                        </span>
                        {pr.prompt}
                      </div>
                      {pr.expected && (
                        <span
                          title={pr.expected}
                          className="max-w-xs truncate font-mono text-[10px] text-zinc-500"
                        >
                          target: {pr.expected}
                        </span>
                      )}
                    </div>
                    <div className="grid gap-2.5 md:grid-cols-2">
                      <div className="min-w-0 rounded-[2px] border border-zinc-800 bg-[#050505] p-3">
                        <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                          Before (Frozen Base)
                        </div>
                        <div className="whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-xs leading-relaxed text-zinc-400">
                          {pr.before_answer || "(no baseline output)"}
                        </div>
                      </div>
                      <div className="min-w-0 rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/[0.04] p-3">
                        <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-[#FFC857]">
                          After (Newly Dreamed LoRA)
                        </div>
                        <div className="whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-xs leading-relaxed text-zinc-100">
                          {pr.after_answer || "(no adapted output)"}
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Selected Run Summary & Log Tail */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
              <div className="flex items-center gap-2 font-mono text-xs text-zinc-200">
                <Activity className="h-3.5 w-3.5 text-[#45F3FF]" />
                {activeRun ? `Run ${activeRun.id} (${activeRun.status.toUpperCase()})` : "Live Telemetry Log"}
              </div>
              {activeRun && (
                <div className="flex flex-wrap gap-3 font-mono text-[11px] text-zinc-400 tabular-nums">
                  {activeRun.initial_val_loss !== null && activeRun.final_val_loss !== null && (
                    <span className="text-[#FFC857]">
                      val {activeRun.initial_val_loss.toFixed(3)} →{" "}
                      {activeRun.final_val_loss.toFixed(3)}
                    </span>
                  )}
                  {activeRun.peak_memory_gb !== null && <span>{activeRun.peak_memory_gb} GB peak</span>}
                  <span>
                    {activeRun.iters_completed}/{activeRun.iters_target} steps
                  </span>
                </div>
              )}
            </div>
            {activeRun?.verdict && (
              <div className="border-b border-zinc-800 bg-[#050505] px-4 py-2 font-mono text-[11px] text-emerald-400">
                {activeRun.verdict}
              </div>
            )}
            <pre className="max-h-44 overflow-auto bg-[#050505] p-3 font-mono text-[11px] leading-relaxed text-zinc-400">
              {logText}
            </pre>
          </div>
        </div>

        {/* Right Rail: Adapter Lineage, Portable Brain Backup & Model Upgrade Rebase */}
        <div className="min-w-0 space-y-4">
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-300">
                <Layers className="h-3.5 w-3.5 text-[#FFC857]" />
                Adapter Lineage &amp; Rollback
              </h3>
              <span className="font-mono text-[10px] text-zinc-500">{dream.adapters.length} saved</span>
            </div>

            <div className="mt-3 space-y-2">
              {/* Frozen Base Option */}
              <div
                className={`flex items-center justify-between rounded-[2px] border p-2.5 ${
                  !dream.active_adapter
                    ? "border-[#45F3FF]/50 bg-[#45F3FF]/10"
                    : "border-zinc-800 bg-[#050505]"
                }`}
              >
                <div>
                  <div className="font-mono text-xs text-zinc-100">Frozen Base Weights</div>
                  <div className="font-mono text-[10px] text-zinc-500">
                    Zero personal LoRA overlay
                  </div>
                </div>
                {dream.active_adapter ? (
                  <button
                    type="button"
                    onClick={() => activateAdapter("base")}
                    className="flex items-center gap-1 rounded-[2px] border border-zinc-700 px-2 py-1 font-mono text-[10px] text-zinc-300 hover:border-zinc-500"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Revert
                  </button>
                ) : (
                  <span className="font-mono text-[10px] text-[#45F3FF]">ACTIVE</span>
                )}
              </div>

              {dream.adapters.map((adp) => (
                <div
                  key={adp.id}
                  className={`rounded-[2px] border p-2.5 ${
                    adp.active
                      ? "border-[#FFC857]/60 bg-[#FFC857]/10"
                      : "border-zinc-800 bg-[#050505]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <GitCommitHorizontal className="h-3.5 w-3.5 shrink-0 text-[#FFC857]" />
                      <span className="truncate font-mono text-xs font-medium text-zinc-100">
                        {adp.name}
                      </span>
                    </div>
                    {adp.active ? (
                      <span className="flex shrink-0 items-center gap-1 font-mono text-[10px] text-[#FFC857]">
                        <CheckCircle2 className="h-3 w-3" />
                        ACTIVE
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => activateAdapter(adp.id)}
                        className="shrink-0 rounded-[2px] border border-zinc-700 px-2 py-0.5 font-mono text-[10px] text-zinc-300 hover:border-[#FFC857]"
                      >
                        Activate
                      </button>
                    )}
                  </div>
                  <div className="mt-1 flex flex-wrap gap-2 font-mono text-[10px] text-zinc-500 tabular-nums">
                    <span>{adp.example_count} memories</span>
                    {adp.val_loss !== null && <span>val_loss {adp.val_loss.toFixed(3)}</span>}
                    <span>{formatRelativeTime(adp.created_at)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Portable Brain Backup / Restore (.zip) */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
              Portable Brain Archive
            </h3>
            <p className="mt-1 text-[11px] text-zinc-400">
              Export your active LoRA adapter safetensors and curated memory corpus as a single
              portable <code>.zip</code>, or restore on any new machine.
            </p>
            <input
              ref={importInputRef}
              type="file"
              accept=".zip"
              onChange={handleImportBrain}
              className="hidden"
            />
            <div className="mt-3 grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={exporting}
                onClick={handleExportBrain}
                className="flex items-center justify-center gap-1.5 rounded-[2px] border border-[#FFC857]/50 bg-[#FFC857]/10 px-3 py-2 font-mono text-[11px] text-[#FFC857] transition hover:bg-[#FFC857]/20 disabled:opacity-40"
              >
                {exporting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Download className="h-3.5 w-3.5" />
                )}
                Export Brain (.zip)
              </button>
              <button
                type="button"
                disabled={importing}
                onClick={() => importInputRef.current?.click()}
                className="flex items-center justify-center gap-1.5 rounded-[2px] border border-zinc-700 bg-[#050505] px-3 py-2 font-mono text-[11px] text-zinc-200 transition hover:border-[#45F3FF]/60 hover:text-[#45F3FF] disabled:opacity-40"
              >
                {importing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Upload className="h-3.5 w-3.5" />
                )}
                Import Brain (.zip)
              </button>
            </div>
          </div>

          {/* Model Upgrade Rebase */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
              Model Upgrade Rebase
            </h3>
            <p className="mt-1 text-[11px] text-zinc-400">
              Upgrading to a newer or larger local model? Re-dream your entire curated memory corpus
              cleanly onto the new weights in one click.
            </p>
            <div className="mt-3 space-y-2">
              <select
                value={rebaseModel}
                onChange={(e) => setRebaseModel(e.target.value)}
                className="w-full rounded-[2px] border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-200 outline-none focus:border-[#45F3FF]"
              >
                <option value="">Select target local base model...</option>
                {status.models
                  .filter((m) => m.lora_supported)
                  .map((m) => (
                    <option key={m.path} value={m.path}>
                      {m.name} ({m.size_gb} GB · {m.quantization})
                    </option>
                  ))}
              </select>
              <button
                type="button"
                onClick={() => triggerDream(true)}
                disabled={!rebaseModel || dream.running || busy}
                className="w-full rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 py-1.5 font-mono text-xs text-[#45F3FF] transition hover:bg-[#45F3FF]/20 disabled:opacity-40"
              >
                Rebase Personal Adapter →
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Signed Hive Cartridges Shelf (Pack, Verify SHA-256, Install & Auto-SVD Stack) */}
      <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
              <Package className="h-3.5 w-3.5 text-[#45F3FF]" />
              Signed Hive Cartridges Shelf ({cartridges.length} installed)
            </h3>
            <p className="mt-0.5 text-xs text-zinc-400">
              Pack verified LoRA skill packs into signed{" "}
              <code className="font-mono text-zinc-200">.morel-cartridge.zip</code> archives or
              install &amp; SVD-stack external Hive Cartridges onto your Personal LoRA without
              overwriting memory.
            </p>
          </div>
          <span className="inline-flex items-center gap-1 rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] uppercase text-emerald-400">
            <ShieldCheck className="h-3 w-3" />
            SHA-256 + SVD AUTO-STACK
          </span>
        </div>

        {/* Two Action Panels: Pack Active Adapter + Install & Auto-Stack */}
        <div className="mt-4 grid gap-3 md:grid-cols-2">
          {/* Pack Active Adapter Mini-Form */}
          <form
            onSubmit={handlePackCartridge}
            className="flex min-w-0 flex-col justify-between space-y-2.5 rounded-[2px] border border-zinc-800 bg-[#050505] p-3.5"
          >
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[#FFC857]">
                  Pack Active Adapter
                </span>
                <span className="truncate font-mono text-[10px] text-zinc-500">
                  {dream.active_adapter ? dream.active_adapter.name : "No active adapter"}
                </span>
              </div>
              <div className="grid gap-2 sm:grid-cols-2">
                <input
                  type="text"
                  value={packName}
                  onChange={(e) => setPackName(e.target.value)}
                  placeholder="Cartridge name (e.g. Rust Systems)"
                  className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#FFC857]"
                />
                <input
                  type="text"
                  value={packDomain}
                  onChange={(e) => setPackDomain(e.target.value)}
                  placeholder="Domain tag (e.g. systems, legal)"
                  className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                />
              </div>
            </div>
            <button
              type="submit"
              disabled={
                packingCartridge ||
                !dream.active_adapter ||
                !packName.trim() ||
                !packDomain.trim()
              }
              title={
                !dream.active_adapter
                  ? "Run a Dream consolidation pass first to create an active LoRA adapter"
                  : "Pack active adapter into a signed .morel-cartridge.zip with SHA-256 and benchmark attestation"
              }
              className="flex items-center justify-center gap-1.5 rounded-[2px] border border-[#FFC857]/60 bg-[#FFC857]/12 px-3 py-2 font-mono text-[11px] uppercase tracking-wider text-[#FFC857] transition hover:bg-[#FFC857]/20 disabled:opacity-40"
            >
              {packingCartridge ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              Pack &amp; Download .morel-cartridge.zip
            </button>
          </form>

          {/* Install & Auto-Stack Cartridge */}
          <div className="flex min-w-0 flex-col justify-between space-y-2.5 rounded-[2px] border border-zinc-800 bg-[#050505] p-3.5">
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[#45F3FF]">
                  Install &amp; Auto-Stack Cartridge
                </span>
                <span className="font-mono text-[10px] text-zinc-500">
                  Tamper-checked before load
                </span>
              </div>
              <label className="flex cursor-pointer items-start gap-2 rounded-[2px] border border-zinc-800/90 bg-[#0B0C10] px-2.5 py-2 font-mono text-[10.5px] text-zinc-300">
                <input
                  type="checkbox"
                  checked={stackWithPersonal}
                  onChange={(e) => setStackWithPersonal(e.target.checked)}
                  className="mt-0.5 accent-[#45F3FF]"
                />
                <span>
                  SVD Stack with Personal LoRA{" "}
                  <span className="text-[#45F3FF]">(W_base + ΔW_cartridge + ΔW_personal)</span>
                </span>
              </label>
            </div>
            <input
              ref={cartridgeInputRef}
              type="file"
              accept=".zip,.morel-cartridge.zip"
              onChange={handleInstallCartridge}
              className="hidden"
            />
            <button
              type="button"
              disabled={installingCartridge}
              onClick={() => cartridgeInputRef.current?.click()}
              className="flex items-center justify-center gap-1.5 rounded-[2px] border border-[#45F3FF]/60 bg-[#45F3FF]/12 px-3 py-2 font-mono text-[11px] uppercase tracking-wider text-[#45F3FF] transition hover:bg-[#45F3FF]/20 disabled:opacity-40"
            >
              {installingCartridge ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Upload className="h-3.5 w-3.5" />
              )}
              Select &amp; Verify .morel-cartridge.zip
            </button>
          </div>
        </div>

        {cartridgeNotice && (
          <div className="mt-3 rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 font-mono text-xs text-emerald-400">
            {cartridgeNotice}
          </div>
        )}
        {cartridgeError && (
          <div className="mt-3 rounded-[2px] border border-[#FF5E5B]/55 bg-[#FF5E5B]/10 px-3 py-2 font-mono text-xs text-[#FF5E5B]">
            {cartridgeError}
          </div>
        )}

        {/* Installed Cartridges List */}
        <div className="mt-4 space-y-2">
          {cartridges.length === 0 ? (
            <div className="rounded-[2px] border border-dashed border-zinc-800 bg-[#050505] p-4 text-center font-mono text-xs text-zinc-500">
              0 Hive Cartridges installed yet. Pack your active adapter or verify &amp; install a
              signed <code>.morel-cartridge.zip</code> above.
            </div>
          ) : (
            cartridges.map((c) => {
              const isVerified = Boolean(c.verified);
              const nllAttestation = formatCartridgeBenchmark(c);
              const dlPath =
                c.download_url || `/api/cartridges/${encodeURIComponent(c.id)}/download`;
              return (
                <div
                  key={c.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-[2px] border border-zinc-800 bg-[#050505] px-3.5 py-2.5"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-zinc-100">
                        {c.name}
                      </span>
                      <span className="font-mono text-[10px] text-zinc-500">v{c.version}</span>
                      <span className="rounded-[2px] border border-[#45F3FF]/45 bg-[#45F3FF]/10 px-1.5 py-0.2 font-mono text-[9.5px] uppercase text-[#45F3FF]">
                        {c.domain}
                      </span>
                      <span
                        title={`SHA-256: ${c.sha256}`}
                        className={`inline-flex items-center gap-1 rounded-[2px] border px-1.5 py-0.2 font-mono text-[9.5px] uppercase tabular-nums ${
                          isVerified
                            ? "border-emerald-500/45 bg-emerald-500/10 text-emerald-400"
                            : "border-[#FF5E5B]/55 bg-[#FF5E5B]/10 text-[#FF5E5B]"
                        }`}
                      >
                        {isVerified ? (
                          <ShieldCheck className="h-2.5 w-2.5" />
                        ) : (
                          <ShieldAlert className="h-2.5 w-2.5" />
                        )}
                        SHA-256 {c.sha256.slice(0, 10)}
                      </span>
                      {nllAttestation && (
                        <span className="rounded-[2px] border border-[#FFC857]/45 bg-[#FFC857]/10 px-1.5 py-0.2 font-mono text-[9.5px] text-[#FFC857] tabular-nums">
                          {nllAttestation}
                        </span>
                      )}
                      {c.stacked_adapter_id && (
                        <span className="rounded-[2px] border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.2 font-mono text-[9.5px] uppercase text-emerald-300">
                          SVD Stacked
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-2.5 font-mono text-[10px] text-zinc-500 tabular-nums">
                      <span className="truncate">base: {c.base_model || "local"}</span>
                      {c.author && <span>by {c.author}</span>}
                      <span>{formatRelativeTime(c.installed_at)}</span>
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        apiDownload(
                          dlPath,
                          `${c.name.toLowerCase().replace(/[^a-z0-9]+/g, "-") || c.id}.morel-cartridge.zip`
                        ).catch((ex: any) =>
                          setCartridgeError(ex.message || "Cartridge download failed")
                        )
                      }
                      title="Download signed .morel-cartridge.zip"
                      className="rounded-[2px] border border-zinc-800 p-1.5 text-zinc-400 transition hover:border-[#45F3FF]/60 hover:text-[#45F3FF]"
                    >
                      <Download className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      disabled={deletingCartridgeId === c.id}
                      onClick={() => handleDeleteCartridge(c.id)}
                      title={`Delete cartridge ${c.name}`}
                      className="rounded-[2px] border border-zinc-800 p-1.5 text-zinc-500 transition hover:border-[#FF5E5B]/55 hover:text-[#FF5E5B] disabled:opacity-40"
                    >
                      {deletingCartridgeId === c.id ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Contrastive Corrections (Chosen ≻ Rejected ORPO Queue) */}
      <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-200">
              <GitCompareArrows className="h-3.5 w-3.5 text-[#FFC857]" />
              Contrastive Corrections · Chosen ≻ Rejected ORPO Queue ({activePrefsCount} active /{" "}
              {preferences.length} total)
            </h3>
            <p className="mt-0.5 text-xs text-zinc-500">
              Single-model monolithic ORPO suppresses flawed completions and reinforces your edited
              corrections overnight without doubling RAM for a reference model.
            </p>
          </div>
          <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-2 py-0.5 font-mono text-[10px] uppercase text-[#FFC857]">
            0 Extra Ref-Model RAM
          </span>
        </div>

        <form onSubmit={addPreferencePair} className="mt-4 space-y-2">
          <div className="grid gap-2 md:grid-cols-12">
            <input
              type="text"
              value={prefPrompt}
              onChange={(e) => setPrefPrompt(e.target.value)}
              placeholder="Prompt / trigger where Morel made a mistake..."
              className="rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#FFC857] md:col-span-4"
            />
            <input
              type="text"
              value={prefChosen}
              onChange={(e) => setPrefChosen(e.target.value)}
              placeholder="Chosen response (≻ reinforce this ideal answer)..."
              className="rounded-[2px] border border-emerald-500/30 bg-[#050505] px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-emerald-400 md:col-span-3"
            />
            <input
              type="text"
              value={prefRejected}
              onChange={(e) => setPrefRejected(e.target.value)}
              placeholder="Rejected response (≺ actively suppress this mistake)..."
              className="rounded-[2px] border border-[#FF5E5B]/30 bg-[#050505] px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#FF5E5B] md:col-span-3"
            />
            <button
              type="submit"
              disabled={addingPref || !prefPrompt.trim() || !prefChosen.trim() || !prefRejected.trim()}
              className="flex items-center justify-center gap-1 rounded-[2px] border border-[#FFC857]/60 bg-[#FFC857]/10 px-3 py-2 font-mono text-xs text-[#FFC857] transition hover:bg-[#FFC857]/20 disabled:opacity-40 md:col-span-2"
            >
              {addingPref ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Plus className="h-3.5 w-3.5" />
              )}
              Add ORPO Pair
            </button>
          </div>
          <input
            type="text"
            value={prefContext}
            onChange={(e) => setPrefContext(e.target.value)}
            placeholder="Optional Teacher Context (RAG / file / tool snippet present when answering)..."
            className="w-full rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-1.5 font-mono text-[11px] text-zinc-300 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
          />
        </form>

        <div className="mt-4 space-y-2">
          {preferences.length === 0 ? (
            <div className="rounded-[2px] border border-dashed border-zinc-800 p-4 text-center font-mono text-xs text-zinc-500">
              No contrastive corrections queued yet. Edit any assistant reply via &ldquo;Teach Morel&rdquo;
              in Convo or add a Chosen ≻ Rejected pair above.
            </div>
          ) : (
            preferences.map((pref) => {
              const isInc = Boolean(pref.included);
              return (
                <div
                  key={pref.id}
                  className={`rounded-[2px] border p-3 ${
                    isInc
                      ? "border-zinc-800 bg-[#050505]"
                      : "border-zinc-900 bg-[#050505]/40 opacity-55"
                  }`}
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 flex-1 items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={isInc}
                        onChange={(e) => togglePreferencePair(pref.id, e.target.checked)}
                        className="mt-1 accent-[#FFC857]"
                      />
                      <div className="min-w-0 flex-1 space-y-2">
                        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-zinc-500">
                          <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1.5 py-0.2 uppercase text-[#FFC857]">
                            ORPO · {pref.source}
                          </span>
                          {pref.trained_in_run_id && (
                            <span className="rounded-[2px] border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.2 text-emerald-400">
                              trained in {pref.trained_in_run_id}
                            </span>
                          )}
                          <span>{formatRelativeTime(pref.created_at)}</span>
                        </div>
                        <div className="text-xs font-medium text-zinc-100">{pref.prompt}</div>
                        <div className="grid gap-2 md:grid-cols-2">
                          <div className="min-w-0 rounded-[2px] border border-emerald-500/35 bg-emerald-500/[0.04] p-2.5">
                            <div className="mb-1 font-mono text-[9px] uppercase tracking-wider text-emerald-400">
                              Chosen ≻ Reinforce
                            </div>
                            <div className="whitespace-pre-wrap break-words text-xs text-zinc-200">
                              {pref.chosen}
                            </div>
                          </div>
                          <div className="min-w-0 rounded-[2px] border border-[#FF5E5B]/35 bg-[#FF5E5B]/[0.04] p-2.5">
                            <div className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#FF5E5B]">
                              Rejected ≺ Suppress
                            </div>
                            <div className="whitespace-pre-wrap break-words text-xs text-zinc-400">
                              {pref.rejected}
                            </div>
                          </div>
                        </div>
                        {pref.context_text && (
                          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-[10px] text-zinc-400">
                            <span className="text-[#45F3FF]">TEACHER CONTEXT: </span>
                            <span className="line-clamp-2">{pref.context_text}</span>
                          </div>
                        )}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => deletePreferencePair(pref.id)}
                      title="Delete contrastive preference pair"
                      className="shrink-0 p-1 text-zinc-500 hover:text-[#FF5E5B]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Inspectable Dream Memory Corpus (Right-to-Forget + Inline Edit + KL Teacher Context) */}
      <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-200">
              Inspectable Dream Memory Queue ({includedCount} active / {dream.examples.length} total)
            </h3>
            <p className="mt-0.5 text-xs text-zinc-500">
              Every single fact baked into your LoRA weights is visible, editable, toggleable, and
              deletable here.
            </p>
          </div>
        </div>

        {/* Manual Teach Form (with Optional Teacher Context for KL Context-to-Weights Distillation) */}
        <form onSubmit={addExample} className="mt-4 space-y-2">
          <div className="grid gap-2 md:grid-cols-12">
            <input
              type="text"
              value={newPrompt}
              onChange={(e) => setNewPrompt(e.target.value)}
              placeholder="Bare Student Question Q (e.g., What port does our staging Postgres use?)"
              className="rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#FFC857] md:col-span-5"
            />
            <input
              type="text"
              value={newResp}
              onChange={(e) => setNewResp(e.target.value)}
              placeholder="Target Answer A to recall at zero-context inference..."
              className="rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#FFC857] md:col-span-5"
            />
            <button
              type="submit"
              className="flex items-center justify-center gap-1 rounded-[2px] border border-[#FFC857]/60 bg-[#FFC857]/10 px-3 py-2 font-mono text-xs text-[#FFC857] hover:bg-[#FFC857]/20 md:col-span-2"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Memory
            </button>
          </div>
          <textarea
            rows={2}
            value={newContext}
            onChange={(e) => setNewContext(e.target.value)}
            placeholder="Optional Teacher Context C (paste RAG doc / note / tool output snippet — Teacher sees [C + Q → A], Student compiles into zero-prompt weights [Q → A])..."
            className="w-full rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-[11px] text-zinc-200 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
          />
        </form>

        <div className="mt-4 space-y-2">
          {dream.examples.length === 0 ? (
            <div className="rounded-[2px] border border-dashed border-zinc-800 p-4 text-center font-mono text-xs text-zinc-500">
              No personal Dream memories queued yet. Add 2+ facts above, chat in Convo, or attach a
              local folder on Map and click Distill.
            </div>
          ) : (
            dream.examples.map((ex) => {
              const isEditing = editingId === ex.id;
              return (
                <div
                  key={ex.id}
                  className={`rounded-[2px] border p-3 ${
                    isEditing
                      ? "border-[#FFC857]/60 bg-[#050505]"
                      : ex.included
                      ? "border-zinc-800 bg-[#050505]"
                      : "border-zinc-900 bg-[#050505]/40 opacity-55"
                  }`}
                >
                  {isEditing ? (
                    <div className="space-y-2">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-[#FFC857]">
                        Editing Memory ({ex.source})
                      </div>
                      <input
                        type="text"
                        value={editPrompt}
                        onChange={(e) => setEditPrompt(e.target.value)}
                        className="w-full rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
                      />
                      <textarea
                        rows={3}
                        value={editResp}
                        onChange={(e) => setEditResp(e.target.value)}
                        className="w-full rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
                      />
                      <div>
                        <label className="font-mono text-[10px] uppercase text-[#45F3FF]">
                          Teacher Context (RAG / Doc / Tool snippet to compile into zero-prompt weights)
                        </label>
                        <textarea
                          rows={2}
                          value={editContext}
                          onChange={(e) => setEditContext(e.target.value)}
                          placeholder="Optional context_text..."
                          className="mt-1 w-full rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-[11px] text-zinc-200 outline-none focus:border-[#45F3FF]"
                        />
                      </div>
                      <div className="flex justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          className="flex items-center gap-1 rounded-[2px] border border-zinc-800 px-2.5 py-1 font-mono text-[11px] text-zinc-400 hover:text-zinc-200"
                        >
                          <X className="h-3 w-3" />
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={savingEdit}
                          onClick={() => saveEditExample(ex.id)}
                          className="flex items-center gap-1 rounded-[2px] border border-[#FFC857]/60 bg-[#FFC857]/15 px-3 py-1 font-mono text-[11px] text-[#FFC857] hover:bg-[#FFC857]/25 disabled:opacity-40"
                        >
                          <Check className="h-3 w-3" />
                          {savingEdit ? "Saving..." : "Save"}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex min-w-0 items-start gap-2.5">
                        <input
                          type="checkbox"
                          checked={Boolean(ex.included)}
                          onChange={(e) => toggleExample(ex.id, e.target.checked)}
                          className="mt-1 accent-[#FFC857]"
                        />
                        <div className="min-w-0 space-y-1">
                          <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-zinc-500">
                            <span className="rounded-[2px] border border-zinc-800 px-1.5 py-0.2 uppercase text-[#45F3FF]">
                              {ex.source}
                            </span>
                            {ex.context_text && ex.context_text.trim().length > 0 && (
                              <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1.5 py-0.2 uppercase text-[#FFC857]">
                                KL Teacher Context · {ex.context_text.trim().length} chars
                              </span>
                            )}
                            {ex.trained_in_run_id && (
                              <span className="rounded-[2px] border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.2 text-emerald-400">
                                replay anchor ({ex.trained_in_run_id})
                              </span>
                            )}
                            <span>{formatRelativeTime(ex.created_at)}</span>
                          </div>
                          <div className="text-xs font-medium text-zinc-200">{ex.user_prompt}</div>
                          <div className="text-xs text-zinc-400">{ex.assistant_response}</div>
                          {ex.context_text && ex.context_text.trim().length > 0 && (
                            <div className="mt-1 rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-[10px] text-zinc-400">
                              <span className="text-[#45F3FF]">TEACHER C → 0-PROMPT WEIGHTS: </span>
                              <span className="line-clamp-2">{ex.context_text}</span>
                            </div>
                          )}
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          onClick={() => startEditExample(ex)}
                          title="Edit memory inline"
                          className="p-1 text-zinc-500 hover:text-[#FFC857]"
                        >
                          <Pencil className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => deleteExample(ex.id)}
                          title="Forget permanently"
                          className="p-1 text-zinc-500 hover:text-[#FF5E5B]"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Historical Dream Runs Table */}
      {dream.runs.length > 0 && (
        <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10]">
          <div className="border-b border-zinc-800 px-4 py-2.5 font-mono text-xs uppercase tracking-wider text-zinc-400">
            Dream History ({dream.runs.length})
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead className="border-b border-zinc-800 text-[10px] uppercase text-zinc-500">
                <tr>
                  <th className="px-4 py-2">Run ID</th>
                  <th className="px-4 py-2">Status</th>
                  <th className="px-4 py-2">Trigger</th>
                  <th className="px-4 py-2">Steps</th>
                  <th className="px-4 py-2">Zero-Ctx NLL</th>
                  <th className="px-4 py-2">ORPO Margin</th>
                  <th className="px-4 py-2">Val Loss</th>
                  <th className="px-4 py-2">PII Scrubbed</th>
                  <th className="px-4 py-2">Peak GPU</th>
                  <th className="px-4 py-2">When</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {dream.runs.map((r) => (
                  <tr
                    key={r.id}
                    onClick={() => setSelectedRunId(r.id)}
                    className={`cursor-pointer transition hover:bg-zinc-900/60 ${
                      selectedRunId === r.id ? "bg-[#FFC857]/[0.06]" : ""
                    }`}
                  >
                    <td className="px-4 py-2 text-zinc-200">{r.id}</td>
                    <td className="px-4 py-2">
                      <span
                        className={
                          r.status === "completed"
                            ? "text-emerald-400"
                            : r.status === "running"
                            ? "text-[#FFC857]"
                            : "text-[#FF5E5B]"
                        }
                      >
                        {r.status}
                      </span>
                    </td>
                    <td className="px-4 py-2 text-zinc-400">{r.trigger_mode}</td>
                    <td className="px-4 py-2 text-zinc-300">
                      {r.iters_completed}/{r.iters_target}
                    </td>
                    <td className="px-4 py-2 text-emerald-400">
                      {typeof r.consolidation_metrics?.zero_ctx_nll_before === "number" &&
                      typeof r.consolidation_metrics?.zero_ctx_nll_after === "number"
                        ? `${r.consolidation_metrics.zero_ctx_nll_before.toFixed(2)} → ${r.consolidation_metrics.zero_ctx_nll_after.toFixed(2)}`
                        : "—"}
                    </td>
                    <td className="px-4 py-2 text-[#FFC857]">
                      {typeof r.consolidation_metrics?.orpo_margin_before === "number" &&
                      typeof r.consolidation_metrics?.orpo_margin_after === "number"
                        ? `${r.consolidation_metrics.orpo_margin_before.toFixed(2)} → ${r.consolidation_metrics.orpo_margin_after.toFixed(2)}`
                        : "—"}
                    </td>
                    <td className="px-4 py-2 text-zinc-300">
                      {r.initial_val_loss !== null && r.final_val_loss !== null
                        ? `${r.initial_val_loss.toFixed(3)} → ${r.final_val_loss.toFixed(3)}`
                        : "—"}
                    </td>
                    <td className="px-4 py-2 text-emerald-400">
                      {typeof r.pii_redacted === "number" ? r.pii_redacted : "—"}
                    </td>
                    <td className="px-4 py-2 text-zinc-400">
                      {r.peak_memory_gb !== null ? `${r.peak_memory_gb} GB` : "—"}
                    </td>
                    <td className="px-4 py-2 text-zinc-500">{formatRelativeTime(r.started_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
