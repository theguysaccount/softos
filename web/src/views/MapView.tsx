import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  FileCode2,
  FileText,
  FolderPlus,
  Loader2,
  Network,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Server,
  ShieldAlert,
  Trash2,
  Wrench,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  apiDelete,
  apiGet,
  apiPost,
  formatRelativeTime,
  type AppDescriptor,
  type MapEdge,
  type MapNode,
  type MCPServerRecord,
  type NodeNeighborhood,
  type SourceRecord,
  type SuggestedSource,
} from "../api";

interface Props {
  onAskAbout: (prompt: string) => void;
  onStatusRefresh: () => void;
}

interface SearchHit {
  kind: string;
  id: string;
  title: string;
  heading: string;
  path: string;
  snippet: string;
  score: number;
}

interface FilePreviewObj {
  path?: string;
  title?: string;
  ext?: string;
  size_bytes?: number;
  mtime?: number;
  snippet?: string;
  truncated?: boolean;
}

const NODE_COLORS: Record<string, string> = {
  project: "#45F3FF",
  file: "#38BDF8",
  topic: "#A78BFA",
  concept: "#34D399",
  person: "#FFC857",
  thought: "#F472B6",
  preference: "#FFC857",
};

const SVG_W = 760;
const SVG_H = 440;

function stableHash(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

function computeForceLayout(
  nodes: MapNode[],
  edges: MapEdge[]
): Map<string, { x: number; y: number; r: number; node: MapNode }> {
  const result = new Map<string, { x: number; y: number; r: number; node: MapNode }>();
  if (nodes.length === 0) return result;

  const cx = SVG_W / 2;
  const cy = SVG_H / 2;
  const byKind = new Map<string, MapNode[]>();
  for (const n of nodes) {
    const arr = byKind.get(n.kind) || [];
    arr.push(n);
    byKind.set(n.kind, arr);
  }
  const kinds = Array.from(byKind.keys()).sort();

  interface SimNode {
    id: string;
    x: number;
    y: number;
    vx: number;
    vy: number;
    r: number;
    node: MapNode;
  }

  const simNodes: SimNode[] = [];
  const simById = new Map<string, SimNode>();

  kinds.forEach((kind, kIdx) => {
    const list = (byKind.get(kind) || []).slice().sort((a, b) => a.id.localeCompare(b.id));
    const sectorAngle = (kIdx / Math.max(1, kinds.length)) * Math.PI * 2;
    const ringBase = kind === "project" ? 50 : kind === "file" ? 130 : 175;
    list.forEach((n, i) => {
      const jitter = (stableHash(n.id) - 0.5) * 0.25;
      const spread = (i / Math.max(1, list.length)) * ((Math.PI * 1.75) / Math.max(1, kinds.length));
      const angle = sectorAngle + spread + jitter;
      const radius = Math.min(185, ringBase + (i % 3) * 24);
      const r = Math.min(13, Math.max(4.5, 4 + Math.sqrt(Math.max(0.5, n.weight)) * 2.1));
      const sn: SimNode = {
        id: n.id,
        x: cx + Math.cos(angle) * radius * 1.48,
        y: cy + Math.sin(angle) * radius * 0.9,
        vx: 0,
        vy: 0,
        r,
        node: n,
      };
      simNodes.push(sn);
      simById.set(n.id, sn);
    });
  });

  // Deterministic force-directed relaxation (Coulomb repulsion + Hooke springs + mild center gravity)
  const iterations = Math.min(80, Math.max(35, Math.floor(3600 / Math.max(1, simNodes.length))));
  const repulsion = 1450;
  const springK = 0.022;
  const idealLen = 108;
  const gravity = 0.008;

  for (let iter = 0; iter < iterations; iter++) {
    const cooling = 1 - iter / (iterations + 8);
    // Pairwise repulsion (capped cleanly for large graphs)
    for (let i = 0; i < simNodes.length; i++) {
      const a = simNodes[i];
      for (let j = i + 1; j < simNodes.length; j++) {
        const b = simNodes[j];
        let dx = a.x - b.x;
        let dy = a.y - b.y;
        const distSq = dx * dx + dy * dy + 16;
        const dist = Math.sqrt(distSq);
        const minGap = a.r + b.r + 20;
        const force = (repulsion / distSq) * (dist < minGap ? 2.2 : 1.0);
        dx /= dist;
        dy /= dist;
        a.vx += dx * force;
        a.vy += dy * force;
        b.vx -= dx * force;
        b.vy -= dy * force;
      }
    }

    // Edge spring attraction
    for (const e of edges) {
      const s = simById.get(e.src_id);
      const d = simById.get(e.dst_id);
      if (!s || !d) continue;
      const dx = d.x - s.x;
      const dy = d.y - s.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const delta = (dist - idealLen) * springK;
      const fx = (dx / dist) * delta;
      const fy = (dy / dist) * delta;
      s.vx += fx;
      s.vy += fy;
      d.vx -= fx;
      d.vy -= fy;
    }

    // Center pull + damped integration
    for (const n of simNodes) {
      n.vx += (cx - n.x) * gravity;
      n.vy += (cy - n.y) * gravity;
      n.vx *= 0.72 * cooling;
      n.vy *= 0.72 * cooling;
      const maxStep = 14;
      n.x = Math.max(46, Math.min(SVG_W - 46, n.x + Math.max(-maxStep, Math.min(maxStep, n.vx))));
      n.y = Math.max(38, Math.min(SVG_H - 38, n.y + Math.max(-maxStep, Math.min(maxStep, n.vy))));
    }
  }

  for (const n of simNodes) {
    result.set(n.id, { x: n.x, y: n.y, r: n.r, node: n.node });
  }
  return result;
}

function parseArgsInput(raw: string): string[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];
  if (trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) return parsed.map(String);
    } catch {
      // fall through to whitespace tokenization
    }
  }
  const tokens: string[] = [];
  const regex = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(trimmed)) !== null) {
    tokens.push(m[1] ?? m[2] ?? m[3]);
  }
  return tokens;
}

export function MapView({ onAskAbout, onStatusRefresh }: Props) {
  const [nodes, setNodes] = useState<MapNode[]>([]);
  const [edges, setEdges] = useState<MapEdge[]>([]);
  const [stats, setStats] = useState({ documents: 0, chunks: 0, entities: 0, edges: 0 });
  const [sources, setSources] = useState<SourceRecord[]>([]);
  const [suggestions, setSuggestions] = useState<SuggestedSource[]>([]);
  const [apps, setApps] = useState<AppDescriptor[]>([]);
  const [pluginsDir, setPluginsDir] = useState("");
  const [mcpServers, setMcpServers] = useState<MCPServerRecord[]>([]);
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SearchHit[]>([]);
  const [selectedNode, setSelectedNode] = useState<MapNode | null>(null);
  const [neighborhood, setNeighborhood] = useState<NodeNeighborhood | null>(null);
  const [loadingNode, setLoadingNode] = useState(false);

  // Interactive graph state
  const [kindFilter, setKindFilter] = useState<string>("all");
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [nodeOverrides, setNodeOverrides] = useState<Record<string, { x: number; y: number }>>({});
  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragRef = useRef<
    | {
        mode: "pan";
        startClientX: number;
        startClientY: number;
        origPanX: number;
        origPanY: number;
      }
    | {
        mode: "node";
        nodeId: string;
        startClientX: number;
        startClientY: number;
        origX: number;
        origY: number;
        moved: boolean;
      }
    | null
  >(null);

  // Watched folders state
  const [newPath, setNewPath] = useState("");
  const [attachingSuggestion, setAttachingSuggestion] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  // MCP Manager state
  const [showAddMcp, setShowAddMcp] = useState(false);
  const [mcpName, setMcpName] = useState("");
  const [mcpCommand, setMcpCommand] = useState("");
  const [mcpArgs, setMcpArgs] = useState("");
  const [mcpRequiresNet, setMcpRequiresNet] = useState(false);
  const [mcpBusy, setMcpBusy] = useState(false);
  const [mcpErr, setMcpErr] = useState<string | null>(null);
  const [probingServer, setProbingServer] = useState<string | null>(null);
  const [probeBanner, setProbeBanner] = useState<{
    name: string;
    ok: boolean;
    message: string;
    tools?: string[];
  } | null>(null);

  async function loadMap(searchQ = "") {
    const [mapData, appData] = await Promise.all([
      apiGet<{
        graph: { nodes: MapNode[]; edges: MapEdge[]; stats: typeof stats };
        sources: SourceRecord[];
        search_results: SearchHit[];
      }>(searchQ ? `/api/map?q=${encodeURIComponent(searchQ)}` : "/api/map"),
      apiGet<{ apps: AppDescriptor[]; plugins_dir: string }>("/api/apps"),
    ]);
    setNodes(mapData.graph.nodes || []);
    setEdges(mapData.graph.edges || []);
    setStats(mapData.graph.stats || { documents: 0, chunks: 0, entities: 0, edges: 0 });
    setSources(mapData.sources || []);
    setSearchResults(mapData.search_results || []);
    setApps(appData.apps || []);
    setPluginsDir(appData.plugins_dir || "");

    // Load optional suggestions & MCP servers gracefully
    apiGet<{ suggestions?: SuggestedSource[]; sources?: SuggestedSource[] } | SuggestedSource[]>(
      "/api/sources/suggestions"
    )
      .then((res) => {
        if (Array.isArray(res)) setSuggestions(res);
        else setSuggestions(res.suggestions || res.sources || []);
      })
      .catch(() => {});

    apiGet<{ servers?: MCPServerRecord[] } | MCPServerRecord[]>("/api/mcp")
      .then((res) => {
        if (Array.isArray(res)) setMcpServers(res);
        else setMcpServers(res.servers || []);
      })
      .catch(() => {});
  }

  useEffect(() => {
    loadMap();
  }, []);

  // Load rich node neighborhood + file preview when selectedNode changes
  useEffect(() => {
    if (!selectedNode) {
      setNeighborhood(null);
      return;
    }
    let cancelled = false;
    setLoadingNode(true);
    setNeighborhood(null);
    apiGet<NodeNeighborhood>(`/api/map/node/${encodeURIComponent(selectedNode.id)}`)
      .then((data) => {
        if (!cancelled) setNeighborhood(data);
      })
      .catch(() => {
        if (!cancelled) setNeighborhood(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingNode(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedNode?.id]);

  // Attach non-passive wheel zoom listener to SVG so wheel zooms graph cleanly
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      setZoom((z) => Math.max(0.45, Math.min(3.0, Number((z * factor).toFixed(3)))));
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  }, [nodes.length]);

  const basePositions = useMemo(() => computeForceLayout(nodes, edges), [nodes, edges]);

  const positioned = useMemo(() => {
    const merged = new Map<string, { x: number; y: number; r: number; node: MapNode }>();
    for (const [id, entry] of basePositions.entries()) {
      const ov = nodeOverrides[id];
      merged.set(id, ov ? { ...entry, x: ov.x, y: ov.y } : entry);
    }
    return merged;
  }, [basePositions, nodeOverrides]);

  const kindCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const n of nodes) {
      counts[n.kind] = (counts[n.kind] || 0) + 1;
    }
    return counts;
  }, [nodes]);

  const visibleNodeIds = useMemo(() => {
    const s = new Set<string>();
    for (const n of nodes) {
      if (kindFilter === "all" || n.kind === kindFilter) s.add(n.id);
    }
    return s;
  }, [nodes, kindFilter]);

  const searchHitNodeIds = useMemo(() => {
    const hitIds = new Set<string>();
    if (searchResults.length === 0) return hitIds;
    const paths = new Set(searchResults.map((h) => h.path).filter(Boolean));
    const titles = searchResults.map((h) => h.title.toLowerCase()).filter(Boolean);
    const ids = new Set(searchResults.map((h) => h.id));
    for (const n of nodes) {
      if (
        ids.has(n.id) ||
        (n.source_ref && paths.has(n.source_ref)) ||
        titles.some((t) => t === n.name.toLowerCase() || t.includes(n.name.toLowerCase()))
      ) {
        hitIds.add(n.id);
      }
    }
    return hitIds;
  }, [nodes, searchResults]);

  // Fallback neighbor calculation if GET /api/map/node/{id} is unavailable or loading
  const inspectorNeighbors = useMemo(() => {
    if (!selectedNode) return [];
    if (neighborhood?.neighbors && neighborhood.neighbors.length > 0) {
      const edgeRelById = new Map<string, string>();
      for (const e of neighborhood.edges || []) {
        const other = e.src_id === selectedNode.id ? e.dst_id : e.src_id;
        edgeRelById.set(other, e.relation);
      }
      return neighborhood.neighbors.map((nb) => ({
        node: nb,
        relation: nb.relation || edgeRelById.get(nb.id) || "linked",
      }));
    }
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const list: { node: MapNode; relation: string }[] = [];
    const seen = new Set<string>();
    for (const e of edges) {
      if (e.src_id === selectedNode.id && byId.has(e.dst_id) && !seen.has(e.dst_id)) {
        seen.add(e.dst_id);
        list.push({ node: byId.get(e.dst_id)!, relation: e.relation });
      } else if (e.dst_id === selectedNode.id && byId.has(e.src_id) && !seen.has(e.src_id)) {
        seen.add(e.src_id);
        list.push({ node: byId.get(e.src_id)!, relation: e.relation });
      }
    }
    return list;
  }, [selectedNode, neighborhood, nodes, edges]);

  const parsedFilePreview = useMemo(() => {
    const raw = neighborhood?.file_preview ?? neighborhood?.preview;
    if (!raw) return null;
    if (typeof raw === "string") {
      return { snippet: raw, path: selectedNode?.source_ref || "", truncated: false } as FilePreviewObj;
    }
    if (typeof raw === "object" && (raw as FilePreviewObj).snippet) {
      return raw as FilePreviewObj;
    }
    return null;
  }, [neighborhood, selectedNode]);

  function clientDeltaToSvg(dx: number, dy: number) {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0 || rect.height === 0) return { x: dx, y: dy };
    return {
      x: (dx * (SVG_W / rect.width)) / zoom,
      y: (dy * (SVG_H / rect.height)) / zoom,
    };
  }

  function handleCanvasPointerDown(e: React.PointerEvent<SVGSVGElement>) {
    if ((e.target as HTMLElement).closest("[data-node-id]")) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic pointer events
    }
    dragRef.current = {
      mode: "pan",
      startClientX: e.clientX,
      startClientY: e.clientY,
      origPanX: pan.x,
      origPanY: pan.y,
    };
  }

  function handleNodePointerDown(e: React.PointerEvent<SVGGElement>, nodeId: string, x: number, y: number) {
    e.stopPropagation();
    try {
      svgRef.current?.setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic pointer events
    }
    dragRef.current = {
      mode: "node",
      nodeId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX: x,
      origY: y,
      moved: false,
    };
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag) return;
    const rawDx = e.clientX - drag.startClientX;
    const rawDy = e.clientY - drag.startClientY;
    if (drag.mode === "pan") {
      const rect = svgRef.current?.getBoundingClientRect();
      const scaleX = rect && rect.width ? SVG_W / rect.width : 1;
      const scaleY = rect && rect.height ? SVG_H / rect.height : 1;
      setPan({
        x: drag.origPanX + rawDx * scaleX,
        y: drag.origPanY + rawDy * scaleY,
      });
    } else if (drag.mode === "node") {
      if (Math.hypot(rawDx, rawDy) > 3) drag.moved = true;
      const delta = clientDeltaToSvg(rawDx, rawDy);
      setNodeOverrides((prev) => ({
        ...prev,
        [drag.nodeId]: {
          x: drag.origX + delta.x,
          y: drag.origY + delta.y,
        },
      }));
    }
  }

  function handlePointerUp(e: React.PointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;
    try {
      svgRef.current?.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    if (drag.mode === "node" && !drag.moved) {
      const clicked = positioned.get(drag.nodeId)?.node;
      if (clicked) setSelectedNode(clicked);
    }
  }

  function resetGraphView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setNodeOverrides({});
    setKindFilter("all");
  }

  async function addFolder(e: React.FormEvent) {
    e.preventDefault();
    if (!newPath.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      await apiPost("/api/sources", { path: newPath.trim() });
      setNewPath("");
      await loadMap(query);
      onStatusRefresh();
    } catch (ex: any) {
      setErr(ex.message || "Failed to watch path");
    } finally {
      setBusy(false);
    }
  }

  async function attachSuggested(src: SuggestedSource) {
    setAttachingSuggestion(src.path);
    setErr(null);
    try {
      await apiPost("/api/sources", { path: src.path, name: src.name });
      await loadMap(query);
      onStatusRefresh();
    } catch (ex: any) {
      setErr(ex.message || `Failed to watch ${src.name}`);
    } finally {
      setAttachingSuggestion(null);
    }
  }

  async function removeSource(id: string) {
    await apiDelete(`/api/sources/${id}`);
    await loadMap(query);
    onStatusRefresh();
  }

  async function rescanAll() {
    setBusy(true);
    try {
      await apiPost("/api/sources/scan");
      await loadMap(query);
      onStatusRefresh();
    } finally {
      setBusy(false);
    }
  }

  async function toggleApp(appId: string, enabled: boolean) {
    const res = await apiPost<{ apps: AppDescriptor[] }>(`/api/apps/${encodeURIComponent(appId)}/toggle`, {
      enabled,
    });
    setApps(res.apps);
  }

  async function addMcpServer(e: React.FormEvent) {
    e.preventDefault();
    if (!mcpName.trim() || !mcpCommand.trim()) return;
    setMcpBusy(true);
    setMcpErr(null);
    try {
      await apiPost("/api/mcp", {
        name: mcpName.trim(),
        command: mcpCommand.trim(),
        args: parseArgsInput(mcpArgs),
        requires_network: mcpRequiresNet,
      });
      setMcpName("");
      setMcpCommand("");
      setMcpArgs("");
      setMcpRequiresNet(false);
      setShowAddMcp(false);
      await loadMap(query);
      onStatusRefresh();
    } catch (ex: any) {
      setMcpErr(ex.message || "Failed to register MCP server");
    } finally {
      setMcpBusy(false);
    }
  }

  async function probeMcpServer(name: string) {
    setProbingServer(name);
    setMcpErr(null);
    setProbeBanner(null);
    try {
      const res = await apiPost<{
        ok?: boolean;
        status?: string;
        tool_count?: number;
        tools?: Array<{ name: string; description?: string }>;
        error?: string | null;
        blocked_by_airgap?: boolean;
      }>(`/api/mcp/${encodeURIComponent(name)}/probe`);
      const toolNames = (res.tools || []).map((t) => t.name);
      if (res.blocked_by_airgap) {
        setProbeBanner({
          name,
          ok: false,
          message: res.error || "Blocked by Air-Gap Mode (requires_network=true).",
        });
      } else if (res.ok === false || res.error) {
        setProbeBanner({
          name,
          ok: false,
          message: res.error || `Probe returned status: ${res.status || "error"}`,
        });
      } else {
        setProbeBanner({
          name,
          ok: true,
          message: `Connected · ${res.tool_count ?? toolNames.length} tool(s) discovered`,
          tools: toolNames,
        });
      }
      await loadMap(query);
    } catch (ex: any) {
      setProbeBanner({
        name,
        ok: false,
        message: ex.message || "Probe failed",
      });
    } finally {
      setProbingServer(null);
    }
  }

  async function deleteMcpServer(name: string) {
    setMcpErr(null);
    try {
      await apiDelete(`/api/mcp/${encodeURIComponent(name)}`);
      if (probeBanner?.name === name) setProbeBanner(null);
      await loadMap(query);
      onStatusRefresh();
    } catch (ex: any) {
      setMcpErr(ex.message || `Failed to delete ${name}`);
    }
  }

  const unwatchedSuggestions = suggestions.filter((s) => !s.already_watched && !s.watched);
  const availableKinds = Object.keys(kindCounts).sort();

  const graphTransform = `translate(${(SVG_W / 2 + pan.x).toFixed(1)}, ${(SVG_H / 2 + pan.y).toFixed(
    1
  )}) scale(${zoom.toFixed(3)}) translate(${(-SVG_W / 2).toFixed(1)}, ${(-SVG_H / 2).toFixed(1)})`;

  return (
    <div className="mx-auto max-w-7xl space-y-5 px-4 py-6 sm:px-6">
      {/* Language Search Bar */}
      <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            loadMap(query);
          }}
          className="flex flex-col gap-2 sm:flex-row"
        >
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Explore your local digital world using plain language (files, notes, topics, past thoughts)..."
              className="w-full rounded-[2px] border border-zinc-800 bg-[#050505] py-2 pl-9 pr-3 text-sm text-zinc-100 placeholder-zinc-500 outline-none focus:border-[#45F3FF]"
            />
          </div>
          <button
            type="submit"
            className="rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-4 py-2 font-mono text-xs uppercase text-[#45F3FF] hover:bg-[#45F3FF]/20"
          >
            Search World
          </button>
          <button
            type="button"
            onClick={rescanAll}
            disabled={busy}
            className="flex items-center justify-center gap-1.5 rounded-[2px] border border-zinc-800 bg-[#050505] px-3.5 py-2 font-mono text-xs text-zinc-300 hover:border-zinc-600"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
            Rescan
          </button>
        </form>

        {searchResults.length > 0 && (
          <div className="mt-4 grid gap-2 md:grid-cols-2">
            {searchResults.map((hit) => {
              const matchedNode = nodes.find(
                (n) =>
                  n.id === hit.id ||
                  (hit.path && n.source_ref === hit.path) ||
                  n.name.toLowerCase() === hit.title.toLowerCase()
              );
              return (
                <div
                  key={hit.id}
                  onClick={() => {
                    if (matchedNode) setSelectedNode(matchedNode);
                  }}
                  className={`rounded-[2px] border border-zinc-800 bg-[#050505] p-3 transition ${
                    matchedNode ? "cursor-pointer hover:border-[#45F3FF]/50" : ""
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
                    <span className="uppercase text-[#45F3FF]">{hit.kind}</span>
                    <span className="text-zinc-500 tabular-nums">
                      score {hit.score.toFixed(2)}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center gap-1.5 text-xs font-medium text-zinc-100">
                    <FileText className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                    <span className="truncate">{hit.title}</span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-xs text-zinc-400">{hit.snippet}</p>
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[10px] text-zinc-600">{hit.path}</span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onAskAbout(
                          `Tell me what is in ${hit.title} (${hit.path}) and how it connects to my work.`
                        );
                      }}
                      className="shrink-0 font-mono text-[10px] text-[#45F3FF] hover:underline"
                    >
                      Ask Convo →
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="grid items-start gap-5 lg:grid-cols-3">
        {/* Interactive Force-Directed Knowledge Graph Canvas */}
        <div className="flex flex-col rounded-[2px] border border-zinc-800 bg-[#0B0C10] lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
            <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-zinc-300">
              <Network className="h-3.5 w-3.5 text-[#45F3FF]" />
              World Map Graph
              <span className="hidden text-[10px] normal-case text-zinc-500 sm:inline">
                · drag nodes, pan canvas, scroll zoom
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-zinc-500 tabular-nums">
              <span>{stats.documents} docs</span>
              <span>{stats.entities} nodes</span>
              <span>{stats.edges} edges</span>
              <div className="ml-1 flex items-center border border-zinc-800 bg-[#050505]">
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.max(0.45, Number((z * 0.85).toFixed(2))))}
                  title="Zoom out"
                  className="px-1.5 py-1 text-zinc-400 hover:text-zinc-100"
                >
                  <ZoomOut className="h-3 w-3" />
                </button>
                <span className="border-x border-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  type="button"
                  onClick={() => setZoom((z) => Math.min(3.0, Number((z * 1.18).toFixed(2))))}
                  title="Zoom in"
                  className="px-1.5 py-1 text-zinc-400 hover:text-zinc-100"
                >
                  <ZoomIn className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  onClick={resetGraphView}
                  title="Reset view and node layout"
                  className="border-l border-zinc-800 px-1.5 py-1 text-zinc-400 hover:text-[#45F3FF]"
                >
                  <RotateCcw className="h-3 w-3" />
                </button>
              </div>
            </div>
          </div>

          {/* Node-Kind Filter Pills */}
          {nodes.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 border-b border-zinc-800/80 bg-[#050505] px-4 py-2 font-mono text-[10px]">
              <button
                type="button"
                onClick={() => setKindFilter("all")}
                className={`rounded-[2px] border px-2 py-0.5 uppercase transition ${
                  kindFilter === "all"
                    ? "border-[#45F3FF]/60 bg-[#45F3FF]/10 text-[#45F3FF]"
                    : "border-zinc-800 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                }`}
              >
                All ({nodes.length})
              </button>
              {availableKinds.map((kind) => {
                const color = NODE_COLORS[kind] || "#94A3B8";
                const active = kindFilter === kind;
                return (
                  <button
                    key={kind}
                    type="button"
                    onClick={() => setKindFilter(active ? "all" : kind)}
                    className={`flex items-center gap-1.5 rounded-[2px] border px-2 py-0.5 uppercase transition ${
                      active
                        ? "border-zinc-500 bg-zinc-900 text-zinc-100"
                        : "border-zinc-800 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                    }`}
                  >
                    <span className="inline-block h-2 w-2" style={{ backgroundColor: color }} />
                    {kind} ({kindCounts[kind]})
                  </button>
                );
              })}
              {searchHitNodeIds.size > 0 && (
                <span className="ml-auto flex items-center gap-1 text-[#45F3FF]">
                  <span className="inline-block h-1.5 w-1.5 animate-pulse bg-[#45F3FF]" />
                  {searchHitNodeIds.size} search hit{searchHitNodeIds.size === 1 ? "" : "s"}
                </span>
              )}
            </div>
          )}

          <div className="relative h-[440px] overflow-hidden bg-[#050505] bg-grid-hairline select-none">
            {nodes.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center p-6 text-center">
                <div className="font-mono text-xs uppercase tracking-widest text-zinc-500">
                  Empty World Map
                </div>
                <p className="mt-2 max-w-sm text-xs text-zinc-400">
                  Attach any local folder on the right (or click a detected folder chip) to watch
                  your private knowledge graph materialize locally.
                </p>
              </div>
            ) : (
              <svg
                ref={svgRef}
                viewBox={`0 0 ${SVG_W} ${SVG_H}`}
                preserveAspectRatio="xMidYMid meet"
                onPointerDown={handleCanvasPointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
                className="h-full w-full cursor-grab active:cursor-grabbing"
              >
                <g transform={graphTransform}>
                  {edges.map((e) => {
                    if (!visibleNodeIds.has(e.src_id) || !visibleNodeIds.has(e.dst_id)) return null;
                    const s = positioned.get(e.src_id);
                    const d = positioned.get(e.dst_id);
                    if (!s || !d) return null;
                    const hl =
                      selectedNode &&
                      (selectedNode.id === e.src_id || selectedNode.id === e.dst_id);
                    return (
                      <line
                        key={e.id}
                        x1={s.x}
                        y1={s.y}
                        x2={d.x}
                        y2={d.y}
                        stroke={hl ? "#45F3FF" : "#27272A"}
                        strokeOpacity={hl ? 0.9 : 0.65}
                        strokeWidth={hl ? 1.6 : 0.9}
                      />
                    );
                  })}
                  {Array.from(positioned.values())
                    .filter((entry) => visibleNodeIds.has(entry.node.id))
                    .map(({ x, y, r, node }) => {
                      const color = NODE_COLORS[node.kind] || "#94A3B8";
                      const isSel = selectedNode?.id === node.id;
                      const isHit = searchHitNodeIds.has(node.id);
                      return (
                        <g
                          key={node.id}
                          data-node-id={node.id}
                          tabIndex={0}
                          onPointerDown={(e) => handleNodePointerDown(e, node.id, x, y)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              setSelectedNode(node);
                            }
                          }}
                          className="cursor-pointer outline-none"
                        >
                          {isHit && (
                            <circle
                              cx={x}
                              cy={y}
                              r={r + 8}
                              fill="none"
                              stroke="#45F3FF"
                              className="map-pulse-ring"
                            />
                          )}
                          {isSel && (
                            <circle
                              cx={x}
                              cy={y}
                              r={r + 5}
                              fill="none"
                              stroke="#FFC857"
                              strokeWidth={1.5}
                            />
                          )}
                          <circle
                            cx={x}
                            cy={y}
                            r={r}
                            fill={color}
                            fillOpacity={isSel || isHit ? 1 : 0.85}
                            stroke="#050505"
                            strokeWidth={1}
                          />
                          {(r >= 6.2 || isSel || isHit || node.kind === "project" || zoom >= 1.35) && (
                            <text
                              x={x + r + 5}
                              y={y + 3}
                              fill={isSel ? "#FFFFFF" : isHit ? "#45F3FF" : "#A1A1AA"}
                              fontSize={isSel ? "10.5" : "9.5"}
                              fontFamily="JetBrains Mono, monospace"
                            >
                              {node.name.slice(0, 26)}
                            </text>
                          )}
                        </g>
                      );
                    })}
                </g>
              </svg>
            )}
          </div>

          {/* Rich Node Inspector (calls GET /api/map/node/{id}) */}
          {selectedNode && (
            <div className="space-y-3 border-t border-zinc-800 bg-[#0B0C10] p-4">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 font-mono text-[10px] uppercase">
                    <span
                      className="inline-block h-2 w-2"
                      style={{ backgroundColor: NODE_COLORS[selectedNode.kind] || "#94A3B8" }}
                    />
                    <span className="text-[#45F3FF]">{selectedNode.kind}</span>
                    {loadingNode && (
                      <span className="flex items-center gap-1 text-zinc-500">
                        <Loader2 className="h-3 w-3 animate-spin" />
                        loading neighborhood...
                      </span>
                    )}
                  </div>
                  <div className="mt-0.5 font-display text-base font-medium text-zinc-100">
                    {selectedNode.name}
                  </div>
                  <p className="mt-1 text-xs text-zinc-400">
                    {selectedNode.summary || "No summary recorded."}
                  </p>
                  {selectedNode.source_ref && (
                    <div className="mt-1 truncate font-mono text-[10px] text-zinc-500">
                      {selectedNode.source_ref}
                    </div>
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      onAskAbout(
                        `Summarize everything in my World Map connected to "${selectedNode.name}".`
                      )
                    }
                    className="flex items-center gap-1 rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-3 py-1.5 font-mono text-[11px] text-[#45F3FF] hover:bg-[#45F3FF]/20"
                  >
                    Ask Convo
                    <ArrowRight className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedNode(null)}
                    className="p-1 text-zinc-500 hover:text-zinc-200"
                    title="Close inspector"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              </div>

              {/* Connected Neighbor Chips (clickable to jump) */}
              {inspectorNeighbors.length > 0 && (
                <div>
                  <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                    Connected Neighbors ({inspectorNeighbors.length}) — click to jump
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {inspectorNeighbors.slice(0, 14).map(({ node: nb, relation }) => (
                      <button
                        key={nb.id}
                        type="button"
                        onClick={() => setSelectedNode(nb)}
                        className="flex items-center gap-1.5 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-1 font-mono text-[10px] text-zinc-300 transition hover:border-[#45F3FF]/60 hover:text-white"
                      >
                        <span
                          className="inline-block h-1.5 w-1.5 shrink-0"
                          style={{ backgroundColor: NODE_COLORS[nb.kind] || "#94A3B8" }}
                        />
                        <span className="max-w-[160px] truncate">{nb.name}</span>
                        <span className="text-zinc-600">({relation})</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Indexed File Content Preview */}
              {parsedFilePreview && parsedFilePreview.snippet && (
                <div className="rounded-[2px] border border-zinc-800 bg-[#050505]">
                  <div className="flex items-center justify-between gap-2 border-b border-zinc-800 bg-[#0B0C10] px-3 py-1.5 font-mono text-[10px] text-zinc-400">
                    <span className="flex min-w-0 items-center gap-1.5">
                      <FileCode2 className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
                      <span className="truncate">
                        {parsedFilePreview.title || parsedFilePreview.path || "Indexed File Preview"}
                      </span>
                    </span>
                    <span className="shrink-0 text-zinc-500 tabular-nums">
                      {parsedFilePreview.size_bytes
                        ? `${(parsedFilePreview.size_bytes / 1024).toFixed(1)} KB`
                        : ""}
                      {parsedFilePreview.truncated ? " · preview truncated" : ""}
                    </span>
                  </div>
                  <pre className="max-h-44 overflow-auto p-3 font-mono text-[11px] leading-relaxed text-zinc-300 whitespace-pre-wrap">
                    {parsedFilePreview.snippet}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Rail: Watched Folders + Suggested Chips + Morel Apps + MCP Server Manager */}
        <div className="space-y-5">
          {/* Watched Local Sources */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="flex items-center justify-between">
              <h3 className="font-mono text-xs uppercase tracking-wider text-zinc-300">
                Watched Folders
              </h3>
              <span className="font-mono text-[10px] text-zinc-500">{sources.length} attached</span>
            </div>

            <form onSubmit={addFolder} className="mt-3 flex gap-1.5">
              <input
                type="text"
                value={newPath}
                onChange={(e) => setNewPath(e.target.value)}
                placeholder="/Users/you/Notes or repo path"
                className="min-w-0 flex-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
              />
              <button
                type="submit"
                disabled={busy}
                className="flex shrink-0 items-center gap-1 rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-2.5 py-1.5 font-mono text-xs text-[#45F3FF] hover:bg-[#45F3FF]/20"
              >
                <FolderPlus className="h-3.5 w-3.5" />
                Watch
              </button>
            </form>
            {err && <div className="mt-2 font-mono text-[11px] text-[#FF5E5B]">{err}</div>}

            {/* One-Click Suggested Local Folders */}
            {unwatchedSuggestions.length > 0 && (
              <div className="mt-3 border-t border-zinc-800/80 pt-2.5">
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  Detected Nearby (1-Click Watch)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {unwatchedSuggestions.slice(0, 6).map((s) => {
                    const loadingThis = attachingSuggestion === s.path;
                    return (
                      <button
                        key={s.path}
                        type="button"
                        disabled={Boolean(attachingSuggestion)}
                        onClick={() => attachSuggested(s)}
                        title={`${s.path}${s.reason ? ` — ${s.reason}` : ""}`}
                        className="flex items-center gap-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-1 font-mono text-[10px] text-zinc-300 transition hover:border-[#45F3FF]/60 hover:text-[#45F3FF] disabled:opacity-50"
                      >
                        {loadingThis ? (
                          <Loader2 className="h-3 w-3 animate-spin text-[#45F3FF]" />
                        ) : (
                          <Plus className="h-3 w-3 text-[#45F3FF]" />
                        )}
                        <span className="max-w-[140px] truncate">{s.name}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="mt-3 space-y-2">
              {sources.length === 0 ? (
                <div className="rounded-[2px] border border-dashed border-zinc-800 p-3 font-mono text-[11px] text-zinc-500">
                  No folders attached yet. Add any folder path above or run{" "}
                  <code>morel watch ~/Notes</code>.
                </div>
              ) : (
                sources.map((src) => (
                  <div
                    key={src.id}
                    className="flex items-start justify-between gap-2 rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-zinc-200">{src.name}</div>
                      <div className="truncate font-mono text-[10px] text-zinc-500">{src.path}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-zinc-400 tabular-nums">
                        {src.doc_count} docs · scanned {formatRelativeTime(src.last_scanned_at)}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => removeSource(src.id)}
                      className="p-1 text-zinc-500 hover:text-[#FF5E5B]"
                      title="Stop watching"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Modular Apps + Stdio MCP Server Manager */}
          <div className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-4 space-y-4">
            <div>
              <div className="flex items-center justify-between">
                <h3 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-300">
                  <Wrench className="h-3.5 w-3.5 text-[#45F3FF]" />
                  Morel Apps
                </h3>
                <span className="font-mono text-[10px] text-zinc-500">Auto-routed in Convo</span>
              </div>
              <div className="mt-3 space-y-2">
                {apps.map((a) => {
                  const isMcp = (a.source || "").toLowerCase() === "mcp";
                  return (
                    <div
                      key={a.id}
                      className="rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span className="truncate text-xs font-medium text-zinc-200">
                            {a.name}
                          </span>
                          {isMcp && (
                            <span className="rounded-[2px] border border-[#45F3FF]/40 bg-[#45F3FF]/10 px-1 py-0.2 font-mono text-[9px] uppercase text-[#45F3FF]">
                              MCP
                            </span>
                          )}
                          {a.requires_network && (
                            <span className="rounded-[2px] border border-zinc-700 px-1 py-0.2 font-mono text-[9px] uppercase text-zinc-400">
                              net
                            </span>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => toggleApp(a.id, !a.enabled)}
                          className={`rounded-[2px] border px-2 py-0.5 font-mono text-[10px] uppercase transition ${
                            a.enabled
                              ? "border-[#45F3FF]/50 bg-[#45F3FF]/10 text-[#45F3FF]"
                              : "border-zinc-800 bg-zinc-900 text-zinc-500"
                          }`}
                        >
                          {a.enabled ? "ON" : "OFF"}
                        </button>
                      </div>
                      <p className="mt-1 text-[11px] text-zinc-500">{a.description}</p>
                      {a.blocked_by_airgap && a.enabled && (
                        <div className="mt-1 flex items-center gap-1 font-mono text-[10px] text-[#FFC857]">
                          <ShieldAlert className="h-3 w-3" />
                          Locked by Air-Gap Mode
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
              {pluginsDir && (
                <div className="mt-2.5 font-mono text-[10px] text-zinc-500">
                  Drop custom Python apps into <code className="text-zinc-400">{pluginsDir}</code>
                </div>
              )}
            </div>

            {/* Stdio MCP Server Manager */}
            <div className="border-t border-zinc-800 pt-4">
              <div className="flex items-center justify-between gap-2">
                <h4 className="flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-zinc-300">
                  <Server className="h-3.5 w-3.5 text-[#45F3FF]" />
                  MCP Servers ({mcpServers.length})
                </h4>
                <button
                  type="button"
                  onClick={() => setShowAddMcp((v) => !v)}
                  className="flex items-center gap-1 rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-2 py-0.5 font-mono text-[10px] uppercase text-[#45F3FF] hover:bg-[#45F3FF]/20"
                >
                  {showAddMcp ? <X className="h-3 w-3" /> : <Plus className="h-3 w-3" />}
                  {showAddMcp ? "Close" : "Add stdio"}
                </button>
              </div>

              {showAddMcp && (
                <form
                  onSubmit={addMcpServer}
                  className="mt-3 space-y-2 rounded-[2px] border border-zinc-800 bg-[#050505] p-3"
                >
                  <input
                    type="text"
                    required
                    value={mcpName}
                    onChange={(e) => setMcpName(e.target.value)}
                    placeholder="Server name (e.g., sqlite, filesystem)"
                    className="w-full rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                  />
                  <input
                    type="text"
                    required
                    value={mcpCommand}
                    onChange={(e) => setMcpCommand(e.target.value)}
                    placeholder="Executable command (e.g., npx, python3, uvx)"
                    className="w-full rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                  />
                  <input
                    type="text"
                    value={mcpArgs}
                    onChange={(e) => setMcpArgs(e.target.value)}
                    placeholder='Args (e.g., -y @modelcontextprotocol/server-memory)'
                    className="w-full rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5 font-mono text-xs text-zinc-100 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                  />
                  <label className="flex cursor-pointer items-center gap-2 font-mono text-[11px] text-zinc-400">
                    <input
                      type="checkbox"
                      checked={mcpRequiresNet}
                      onChange={(e) => setMcpRequiresNet(e.target.checked)}
                      className="accent-[#FFC857]"
                    />
                    Requires network (blocked when Air-Gap is ON)
                  </label>
                  <button
                    type="submit"
                    disabled={mcpBusy}
                    className="w-full rounded-[2px] border border-[#45F3FF]/60 bg-[#45F3FF]/10 py-1.5 font-mono text-xs uppercase text-[#45F3FF] hover:bg-[#45F3FF]/20 disabled:opacity-40"
                  >
                    {mcpBusy ? "Registering..." : "Register MCP Server"}
                  </button>
                </form>
              )}

              {mcpErr && (
                <div className="mt-2 rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-2.5 py-1.5 font-mono text-[11px] text-[#FF5E5B]">
                  {mcpErr}
                </div>
              )}

              {probeBanner && (
                <div
                  className={`mt-2 rounded-[2px] border px-2.5 py-2 font-mono text-[11px] ${
                    probeBanner.ok
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                      : "border-[#FF5E5B]/50 bg-[#FF5E5B]/10 text-[#FF5E5B]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">
                      [{probeBanner.name}] {probeBanner.message}
                    </span>
                    <button
                      type="button"
                      onClick={() => setProbeBanner(null)}
                      className="text-zinc-400 hover:text-white"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                  {probeBanner.tools && probeBanner.tools.length > 0 && (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {probeBanner.tools.map((t) => (
                        <span
                          key={t}
                          className="rounded-[2px] border border-emerald-500/30 bg-[#050505] px-1.5 py-0.5 text-[10px] text-zinc-200"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="mt-3 space-y-2">
                {mcpServers.length === 0 ? (
                  <div className="rounded-[2px] border border-dashed border-zinc-800 p-3 font-mono text-[11px] text-zinc-500">
                    No stdio MCP servers configured. Add a server above or drop entries into{" "}
                    <code>~/.morel/mcp.json</code>.
                  </div>
                ) : (
                  mcpServers.map((srv) => {
                    const isProbing = probingServer === srv.name;
                    const reqNet = Boolean(srv.requires_network);
                    const statusStr = (srv.status || "configured").toLowerCase();
                    const statusColor =
                      statusStr === "ok" || statusStr === "connected" || statusStr === "ready"
                        ? "text-emerald-400"
                        : statusStr.includes("error") || statusStr.includes("block")
                        ? "text-[#FF5E5B]"
                        : "text-zinc-400";
                    return (
                      <div
                        key={srv.name}
                        className="rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span className="truncate font-mono text-xs font-medium text-zinc-100">
                              {srv.name}
                            </span>
                            <span
                              className={`rounded-[2px] border px-1 py-0.2 font-mono text-[9px] uppercase ${
                                reqNet
                                  ? "border-[#FFC857]/40 text-[#FFC857]"
                                  : "border-emerald-500/40 text-emerald-400"
                              }`}
                            >
                              {reqNet ? "net" : "local"}
                            </span>
                          </div>
                          <div className="flex shrink-0 items-center gap-1">
                            <button
                              type="button"
                              disabled={isProbing}
                              onClick={() => probeMcpServer(srv.name)}
                              title="Probe stdio server (initialize + tools/list)"
                              className="flex items-center gap-1 rounded-[2px] border border-zinc-700 bg-[#0B0C10] px-2 py-0.5 font-mono text-[10px] text-zinc-200 hover:border-[#45F3FF] hover:text-[#45F3FF] disabled:opacity-40"
                            >
                              {isProbing ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Play className="h-2.5 w-2.5" />
                              )}
                              Probe
                            </button>
                            <button
                              type="button"
                              onClick={() => deleteMcpServer(srv.name)}
                              title="Remove MCP server"
                              className="p-1 text-zinc-500 hover:text-[#FF5E5B]"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                        <div className="mt-1 truncate font-mono text-[10px] text-zinc-500">
                          {srv.command} {(srv.args || []).join(" ")}
                        </div>
                        <div className="mt-1 flex items-center justify-between font-mono text-[10px]">
                          <span className={`uppercase ${statusColor}`}>{statusStr}</span>
                          <span className="text-zinc-500 tabular-nums">
                            {srv.tool_count ?? 0} tool{(srv.tool_count ?? 0) === 1 ? "" : "s"}
                          </span>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
