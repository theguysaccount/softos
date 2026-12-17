import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BatteryCharging,
  Check,
  Copy,
  Cpu,
  Lock,
  Play,
  Plug,
  Radar,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wifi,
} from "lucide-react";
import { apiGet, apiPost, type NormalizedClusterInfo, type StatusPayload } from "../api";

interface DiscoveredShard {
  node_id: string;
  hostname: string;
  chip: string;
  total_ram_gb: number;
  ai_memory_gb: number;
  host: string;
  port: number;
  url: string;
  requires_token: boolean;
  rtt_ms: number;
}

interface ShieldRedactResponse {
  compiled_text: string;
  summary: {
    session_id: string;
    redacted_count: number;
    one_way_secret_count: number;
    reversible_entity_count: number;
    category_counts: Record<string, number>;
    compile_ms: number;
    zero_leak_verified: boolean;
  };
}

interface TeeSelfTestResponse {
  scenario: string;
  result: {
    valid: boolean;
    platform: string;
    peer_id: string;
    measurement_sha384: string;
    enclave_pubkey_sha256: string;
    reason: string;
    checked_at: number;
  };
  quote_preview: {
    platform: string;
    peer_id: string;
    debug_enabled: boolean;
    secure_boot: boolean;
    measurement_sha384: string;
    signature_alg: string;
  };
}

interface CoopStatusPayload {
  etiquette: {
    allowed: boolean;
    reasons: string[];
    on_ac_power: boolean;
    cpu_percent: number;
    memory_percent: number;
    idle_seconds: number | null;
  };
  mlx_available: boolean;
  hardware: {
    accelerator: string;
    total_ram_gb: number;
    ai_memory_gb: number;
  };
  protocol: {
    algorithm: string;
    default_block_size: number;
    default_top_k: number;
    witness_slashing: boolean;
  };
}

interface CoopBenchPayload {
  layers: number;
  block_size: number;
  top_k: number;
  raw_fp32_bytes: number;
  raw_bf16_bytes: number;
  wire_bytes: number;
  fp32_compression_ratio: number;
  bf16_compression_ratio: number;
  elapsed_ms: number;
  dct_max_err: number;
}

const TEE_SCENARIOS = [
  { id: "valid_h100_cc", label: "Valid H100 CC" },
  { id: "debug_enclave", label: "Debug Enclave" },
  { id: "tampered_measurement", label: "Tampered SHA-384" },
  { id: "replayed_nonce", label: "Replayed Nonce" },
  { id: "forged_signature", label: "Forged Sig" },
];

const PLACEHOLDER_SPLIT_RX = /(<[A-Z0-9_]+_\d+>)/g;

interface Props {
  status: StatusPayload;
  clusterInfo: NormalizedClusterInfo;
  onClusterRefresh: (probe?: boolean) => Promise<void>;
}

export function RingsView({ status, clusterInfo, onClusterRefresh }: Props) {
  // Ring 1 LAN Auto-Discovery state
  const [discovering, setDiscovering] = useState(false);
  const [discovered, setDiscovered] = useState<DiscoveredShard[] | null>(null);
  const [joinToken, setJoinToken] = useState("");
  const [joinMsg, setJoinMsg] = useState<string | null>(null);

  // Ring 2 Semantic Privacy Shield state (live daemon call)
  const [shieldText, setShieldText] = useState(
    "Review Meridian Bio Inc. acquisition ($42.5M) with Dr. Elena Vance (elena@meridianbio.com) from /Users/elena/vault/cap-table.xlsx. Do not expose sk_live_99a8b7c6d5e4f3a2b1."
  );
  const [shieldEntities, setShieldEntities] = useState("Helios-V4");
  const [shieldLoading, setShieldLoading] = useState(false);
  const [shieldResult, setShieldResult] = useState<ShieldRedactResponse | null>(null);

  // Ring 2-CC Hardware TEE Verifier state
  const [teeScenario, setTeeScenario] = useState("valid_h100_cc");
  const [teeLoading, setTeeLoading] = useState(false);
  const [teeResult, setTeeResult] = useState<TeeSelfTestResponse | null>(null);

  // Ring 3 Nous-Style DeMo Cooperative Swarm & Etiquette state
  const [coopStatus, setCoopStatus] = useState<CoopStatusPayload | null>(null);
  const [benchLoading, setBenchLoading] = useState(false);
  const [benchResult, setBenchResult] = useState<CoopBenchPayload | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [copiedSnippet, setCopiedSnippet] = useState<"mcp" | "sse" | null>(null);

  const mcpConfigJson = JSON.stringify(
    {
      mcpServers: {
        softos: {
          command: "softos",
          args: ["mcp", "serve"],
        },
      },
    },
    null,
    2
  );
  const sseShieldCmd =
    'curl -N http://127.0.0.1:7474/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "X-SoftOS-Ring2-Shield: true" \\\n  -d \'{"model":"morel","stream":true,"messages":[{"role":"user","content":"Review Meridian Bio Inc. $42.5M deal."}]}\'';

  async function copySnippet(kind: "mcp" | "sse", text: string) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // ignore
    }
    setCopiedSnippet(kind);
    window.setTimeout(() => setCopiedSnippet(null), 1600);
  }

  const loadCoopStatus = useCallback(async () => {
    try {
      const data = await apiGet<CoopStatusPayload>("/api/coop/status");
      setCoopStatus(data);
    } catch {
      // Keep graceful null state if daemon hasn't loaded coop endpoint
    }
  }, []);

  const runShieldRedact = useCallback(async (text: string, vaultCsv: string) => {
    setShieldLoading(true);
    try {
      const entities = vaultCsv
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length >= 2);
      const data = await apiPost<ShieldRedactResponse>("/api/shield/redact", {
        text,
        entities,
      });
      setShieldResult(data);
    } finally {
      setShieldLoading(false);
    }
  }, []);

  const runTeeSelfTest = useCallback(async (scenario: string) => {
    setTeeScenario(scenario);
    setTeeLoading(true);
    try {
      const data = await apiPost<TeeSelfTestResponse>("/api/shield/tee-selftest", { scenario });
      setTeeResult(data);
    } finally {
      setTeeLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCoopStatus();
    runShieldRedact(shieldText, shieldEntities);
    runTeeSelfTest("valid_h100_cc");
  }, [loadCoopStatus, runShieldRedact, runTeeSelfTest]);

  async function scanLanShards() {
    setDiscovering(true);
    setJoinMsg(null);
    try {
      const res = await apiGet<{ discovered: DiscoveredShard[] }>("/api/cluster/discover?timeout=0.8");
      setDiscovered(res.discovered || []);
    } catch (err: any) {
      setJoinMsg(err?.message || "LAN discovery failed");
      setDiscovered([]);
    } finally {
      setDiscovering(false);
    }
  }

  async function joinDiscoveredShard(shard: DiscoveredShard) {
    setJoinMsg(null);
    try {
      await apiPost("/api/cluster/peers", {
        base_url: shard.url,
        token: joinToken.trim() || undefined,
        name: shard.hostname,
      });
      setJoinMsg(`Joined ${shard.hostname} (${shard.url}) into Ring 1 Pod`);
      await onClusterRefresh(true);
    } catch (err: any) {
      setJoinMsg(err?.message || "Failed to join shard — verify pairing token");
    }
  }

  async function runCoopBenchmark() {
    setBenchLoading(true);
    setBenchError(null);
    try {
      const data = await apiPost<CoopBenchPayload>("/api/coop/bench", {
        layers: 12,
        top_k: 4,
      });
      setBenchResult(data);
      loadCoopStatus();
    } catch (err: any) {
      setBenchError(err?.message || "MLX DeMo benchmark failed");
    } finally {
      setBenchLoading(false);
    }
  }

  const wireTokens = (shieldResult?.compiled_text || "").split(PLACEHOLDER_SPLIT_RX);

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
      {/* Header Banner */}
      <div className="flex flex-col justify-between gap-4 border border-zinc-800 bg-[#0B0C10] p-5 sm:flex-row sm:items-center">
        <div>
          <div className="flex items-center gap-2 font-mono text-[10px] font-semibold uppercase tracking-[0.18em] text-[#45F3FF]">
            <ShieldCheck className="h-3.5 w-3.5" />
            <span>SOFT OS · THREE-RING SOVEREIGN ARCHITECTURE</span>
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-zinc-100">
            Ring 1 Pod · Ring 2 Shield &amp; TEE · Ring 3 DeMo Swarm
          </h1>
          <p className="mt-1 font-mono text-xs text-zinc-400">
            Every control below calls your live local SoftOS daemon — zero simulated counters.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span
            className={`border px-2.5 py-1 uppercase ${
              status.settings.air_gapped
                ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-400"
                : "border-[#FFC857]/50 bg-[#FFC857]/10 text-[#FFC857]"
            }`}
          >
            Ring 1: {status.settings.air_gapped ? "Air-Gapped" : "Network Enabled"}
          </span>
          <span className="border border-[#45F3FF]/40 bg-[#45F3FF]/10 px-2.5 py-1 text-[#45F3FF] tabular-nums">
            {clusterInfo.pooledMemoryGb} GB Pooled ({clusterInfo.activeNodeCount} node
            {clusterInfo.activeNodeCount === 1 ? "" : "s"})
          </span>
        </div>
      </div>

      {/* RING 1: ZERO-CONFIG LAN SHARD AUTO-DISCOVERY */}
      <section className="border border-zinc-800 bg-[#0B0C10]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <Radar className="h-4 w-4 text-[#45F3FF]" />
            <div>
              <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
                Ring 1 · Zero-Config Room LAN Shard Discovery
              </h2>
              <p className="font-mono text-[11px] text-zinc-500">
                Probes UDP :7479 for Macs/PCs running <code>softos shard</code> (pairing tokens never leave UDP).
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={scanLanShards}
            disabled={discovering}
            className="inline-flex items-center gap-2 border border-[#45F3FF]/60 bg-[#45F3FF]/10 px-3.5 py-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-[#45F3FF] transition hover:bg-[#45F3FF]/20 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${discovering ? "animate-spin" : ""}`} />
            <span>{discovering ? "Scanning LAN..." : "Scan Room LAN"}</span>
          </button>
        </div>

        <div className="p-5">
          {discovered === null ? (
            <div className="flex flex-wrap items-center justify-between gap-3 border border-dashed border-zinc-800 bg-[#050505] p-4 font-mono text-xs text-zinc-400">
              <span>
                Click <strong className="text-[#45F3FF]">Scan Room LAN</strong> to discover spare
                Apple Silicon or CUDA machines running <code>softos shard --port 7476</code>.
              </span>
              <code className="text-[11px] text-zinc-500">softos cluster discover</code>
            </div>
          ) : discovered.length === 0 ? (
            <div className="border border-zinc-800 bg-[#050505] p-4 font-mono text-xs text-zinc-400">
              0 LAN shards responded on UDP :7479. On a spare Mac or PC on the same Wi-Fi/Thunderbolt, run{" "}
              <code className="text-[#45F3FF]">softos shard --port 7476</code>, then scan again.
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-3">
                <label className="font-mono text-[11px] text-zinc-400" htmlFor="lan-join-token">
                  Pairing Token (optional if matching local vault):
                </label>
                <input
                  id="lan-join-token"
                  type="password"
                  value={joinToken}
                  onChange={(e) => setJoinToken(e.target.value)}
                  placeholder="Enter peer token..."
                  className="border border-zinc-700 bg-[#050505] px-2.5 py-1 font-mono text-xs text-zinc-100 focus:border-[#45F3FF] focus:outline-none"
                />
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {discovered.map((shard) => (
                  <div
                    key={`${shard.node_id}-${shard.url}`}
                    className="flex items-center justify-between gap-3 border border-zinc-800 bg-[#050505] p-3.5"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 font-mono text-xs font-semibold text-zinc-100">
                        <Wifi className="h-3.5 w-3.5 text-emerald-400" />
                        <span className="truncate">{shard.hostname}</span>
                        <span className="text-[10px] text-zinc-500">{shard.rtt_ms} ms</span>
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-zinc-400 tabular-nums">
                        {shard.chip} · {shard.total_ram_gb} GB ({shard.ai_memory_gb} GB AI) · {shard.url}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => joinDiscoveredShard(shard)}
                      className="shrink-0 border border-emerald-500/50 bg-emerald-500/10 px-3 py-1.5 font-mono text-[11px] font-semibold uppercase text-emerald-400 hover:bg-emerald-500/20"
                    >
                      Fuse Pod
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
          {joinMsg && (
            <div className="mt-3 font-mono text-xs text-[#45F3FF]">{joinMsg}</div>
          )}
        </div>
      </section>

      {/* RING 2: LIVE SEMANTIC PRIVACY SHIELD + RING 2-CC HARDWARE TEE VERIFIER */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="flex flex-col border border-zinc-800 bg-[#0B0C10] lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-5 py-3.5">
            <div className="flex items-center gap-2">
              <Lock className="h-4 w-4 text-emerald-400" />
              <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
                Ring 2 · Live Semantic Privacy Shield
              </h2>
            </div>
            <button
              type="button"
              onClick={() => runShieldRedact(shieldText, shieldEntities)}
              disabled={shieldLoading}
              className="border border-emerald-500/50 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] font-semibold uppercase text-emerald-400 hover:bg-emerald-500/20 disabled:opacity-50"
            >
              {shieldLoading ? "Compiling..." : "Compile Wire Frame"}
            </button>
          </div>

          <div className="flex-1 space-y-4 p-5">
            <div>
              <label className="mb-1.5 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Ring 1 Local Prompt (sent to local /api/shield/redact)
              </label>
              <textarea
                value={shieldText}
                onChange={(e) => setShieldText(e.target.value)}
                rows={3}
                className="w-full resize-none border border-zinc-800 bg-[#050505] p-3 font-mono text-xs text-zinc-100 focus:border-[#45F3FF] focus:outline-none"
              />
            </div>

            <div className="flex items-center gap-2">
              <label className="shrink-0 font-mono text-[10px] uppercase text-zinc-400">
                Vault Terms:
              </label>
              <input
                type="text"
                value={shieldEntities}
                onChange={(e) => setShieldEntities(e.target.value)}
                className="w-full border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-100 focus:border-[#45F3FF] focus:outline-none"
              />
            </div>

            <div className="border border-emerald-500/30 bg-[#050505] p-3.5">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] uppercase">
                <span className="text-emerald-400">Zero-Leak Outbound Wire Frame</span>
                {shieldResult && (
                  <span className="text-zinc-400 tabular-nums">
                    {shieldResult.summary.compile_ms} ms · {shieldResult.summary.reversible_entity_count} reversible ·{" "}
                    <span className="text-[#FF5E5B]">
                      {shieldResult.summary.one_way_secret_count} sealed 1-way
                    </span>
                  </span>
                )}
              </div>
              <div className="font-mono text-xs leading-relaxed text-zinc-200">
                {wireTokens.map((tok, i) => {
                  if (/^<SECRET_\d+>$/.test(tok)) {
                    return (
                      <span
                        key={i}
                        className="mx-0.5 inline-block border border-[#FF5E5B]/50 bg-[#FF5E5B]/15 px-1.5 py-0.5 text-[11px] font-bold text-[#FF5E5B]"
                      >
                        {tok}
                      </span>
                    );
                  }
                  if (/^<[A-Z0-9_]+_\d+>$/.test(tok)) {
                    return (
                      <span
                        key={i}
                        className="mx-0.5 inline-block border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[11px] font-bold text-emerald-300"
                      >
                        {tok}
                      </span>
                    );
                  }
                  return <span key={i}>{tok}</span>;
                })}
              </div>
            </div>
          </div>

          <div className="border-t border-zinc-800 bg-[#050505] px-5 py-2.5 font-mono text-[10px] text-zinc-400">
            Supports both sync &amp; token-by-token SSE streaming (<code>stream: true</code>) via{" "}
            <code className="text-[#45F3FF]">X-SoftOS-Ring2-Shield: true</code>
          </div>
        </section>

        {/* RING 2-CC: HARDWARE TEE QUOTE VERIFIER */}
        <section className="flex flex-col border border-zinc-800 bg-[#0B0C10] lg:col-span-5">
          <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[#45F3FF]" />
              <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
                Ring 2-CC · Hardware TEE Verifier
              </h2>
            </div>
            <span className="font-mono text-[10px] uppercase text-zinc-500">H100 · SEV-SNP · TDX</span>
          </div>

          <div className="flex-1 space-y-4 p-5">
            <div className="flex flex-wrap gap-1.5">
              {TEE_SCENARIOS.map((sc) => (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => runTeeSelfTest(sc.id)}
                  disabled={teeLoading}
                  className={`border px-2.5 py-1 font-mono text-[10px] uppercase transition ${
                    teeScenario === sc.id
                      ? "border-[#45F3FF] bg-[#45F3FF]/15 text-[#45F3FF]"
                      : "border-zinc-800 bg-[#050505] text-zinc-400 hover:border-zinc-600 hover:text-zinc-200"
                  }`}
                >
                  {sc.label}
                </button>
              ))}
            </div>

            {teeResult && (
              <div
                className={`border p-4 font-mono text-xs ${
                  teeResult.result.valid
                    ? "border-emerald-500/40 bg-emerald-500/10"
                    : "border-[#FF5E5B]/50 bg-[#FF5E5B]/10"
                }`}
              >
                <div className="flex items-center justify-between font-semibold uppercase">
                  <span className={teeResult.result.valid ? "text-emerald-400" : "text-[#FF5E5B]"}>
                    {teeResult.result.valid ? "ATTESTATION VERIFIED" : "ENCLAVE REJECTED (HTTP 403)"}
                  </span>
                  <span className="text-[10px] text-zinc-300">{teeResult.result.platform}</span>
                </div>
                <div className="mt-2 space-y-1 text-[11px] text-zinc-300">
                  <div>
                    <span className="text-zinc-500">Reason:</span> {teeResult.result.reason}
                  </div>
                  <div>
                    <span className="text-zinc-500">Peer:</span> {teeResult.quote_preview.peer_id}
                  </div>
                  <div>
                    <span className="text-zinc-500">Debug Lock:</span>{" "}
                    {teeResult.quote_preview.debug_enabled ? "OPEN (BLOCKED)" : "DISABLED (SAFE)"}
                  </div>
                  <div className="truncate">
                    <span className="text-zinc-500">SHA-384:</span> {teeResult.quote_preview.measurement_sha384}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="border-t border-zinc-800 bg-[#050505] px-5 py-2.5 font-mono text-[10px] text-zinc-400">
            Live cryptographic verification via <code>TEEAttestationVerifier.verify_quote()</code>
          </div>
        </section>
      </div>

      {/* RING 3: NOUS-STYLE DEMO COOPERATIVE TRAINING & HARDWARE ETIQUETTE */}
      <section className="border border-zinc-800 bg-[#0B0C10]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 text-[#FFC857]" />
            <div>
              <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
                Ring 3 · Nous-Style DeMo Cooperative Swarm &amp; Hardware Etiquette
              </h2>
              <p className="font-mono text-[11px] text-zinc-500">
                2D-DCT Top-k decoupled momentum + Psyche-style witness slashing + AC-power/thermal guard.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={runCoopBenchmark}
            disabled={benchLoading}
            className="inline-flex items-center gap-2 border border-[#FFC857]/60 bg-[#FFC857]/15 px-3.5 py-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-[#FFC857] transition hover:bg-[#FFC857]/25 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{benchLoading ? "Running MLX DCT..." : "Run Bare-Metal MLX DeMo Bench"}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 divide-y divide-zinc-800 lg:grid-cols-12 lg:divide-x lg:divide-y-0">
          {/* Live Hardware Etiquette */}
          <div className="space-y-3 p-5 lg:col-span-5">
            <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <span className="flex items-center gap-1.5">
                <BatteryCharging className="h-3.5 w-3.5 text-[#45F3FF]" />
                Hardware Etiquette Gate
              </span>
              {coopStatus && (
                <span
                  className={`px-2 py-0.5 font-bold ${
                    coopStatus.etiquette.allowed
                      ? "bg-emerald-500/15 text-emerald-400"
                      : "bg-[#FFC857]/15 text-[#FFC857]"
                  }`}
                >
                  {coopStatus.etiquette.allowed ? "MESH READY" : "PROTECTED / PAUSED"}
                </span>
              )}
            </div>

            {coopStatus ? (
              <div className="grid grid-cols-2 gap-2.5 font-mono text-xs tabular-nums">
                <div className="border border-zinc-800 bg-[#050505] p-3">
                  <div className="text-[10px] uppercase text-zinc-500">Power Source</div>
                  <div className="mt-1 font-semibold text-zinc-100">
                    {coopStatus.etiquette.on_ac_power ? "AC Power" : "Battery"}
                  </div>
                </div>
                <div className="border border-zinc-800 bg-[#050505] p-3">
                  <div className="text-[10px] uppercase text-zinc-500">CPU Load</div>
                  <div className="mt-1 font-semibold text-zinc-100">
                    {coopStatus.etiquette.cpu_percent.toFixed(1)}%
                  </div>
                </div>
                <div className="border border-zinc-800 bg-[#050505] p-3">
                  <div className="text-[10px] uppercase text-zinc-500">RAM Pressure</div>
                  <div className="mt-1 font-semibold text-zinc-100">
                    {coopStatus.etiquette.memory_percent.toFixed(1)}%
                  </div>
                </div>
                <div className="border border-zinc-800 bg-[#050505] p-3">
                  <div className="text-[10px] uppercase text-zinc-500">MLX Metal</div>
                  <div className="mt-1 font-semibold text-emerald-400">
                    {coopStatus.mlx_available ? "Active" : "Unavailable"}
                  </div>
                </div>
              </div>
            ) : (
              <div className="font-mono text-xs text-zinc-500">Loading hardware etiquette...</div>
            )}

            {coopStatus && (
              <div className="font-mono text-[11px] text-zinc-400">
                Gate status:{" "}
                <code className="text-zinc-200">
                  {coopStatus.etiquette.allowed
                    ? "ac_power_ok_and_thermal_safe"
                    : coopStatus.etiquette.reasons.join(", ")}
                </code>
              </div>
            )}
          </div>

          {/* Live MLX DeMo Benchmark Result */}
          <div className="p-5 lg:col-span-7">
            <div className="mb-3 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <Activity className="h-3.5 w-3.5 text-[#FFC857]" />
              <span>Live Apple Silicon 2D-DCT Top-k Compression Telemetry</span>
            </div>

            {benchError && (
              <div className="border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 p-3 font-mono text-xs text-[#FF5E5B]">
                {benchError}
              </div>
            )}

            {benchResult ? (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono tabular-nums">
                <div className="border border-[#FFC857]/40 bg-[#FFC857]/10 p-3.5">
                  <div className="text-[10px] uppercase text-[#FFC857]">vs FP32</div>
                  <div className="mt-1 text-xl font-bold text-[#FFC857]">
                    {benchResult.fp32_compression_ratio}×
                  </div>
                </div>
                <div className="border border-zinc-800 bg-[#050505] p-3.5">
                  <div className="text-[10px] uppercase text-zinc-500">Wire Payload</div>
                  <div className="mt-1 text-xl font-bold text-emerald-400">
                    {(benchResult.wire_bytes / 1024).toFixed(2)} KB
                  </div>
                  <div className="text-[10px] text-zinc-500">
                    from {(benchResult.raw_fp32_bytes / (1024 * 1024)).toFixed(2)} MB
                  </div>
                </div>
                <div className="border border-zinc-800 bg-[#050505] p-3.5">
                  <div className="text-[10px] uppercase text-zinc-500">Step Time</div>
                  <div className="mt-1 text-xl font-bold text-[#45F3FF]">
                    {benchResult.elapsed_ms} ms
                  </div>
                </div>
                <div className="border border-zinc-800 bg-[#050505] p-3.5">
                  <div className="text-[10px] uppercase text-zinc-500">DCT Max Err</div>
                  <div className="mt-1 text-xl font-bold text-zinc-100">
                    {benchResult.dct_max_err.toExponential(1)}
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex items-center gap-3 border border-dashed border-zinc-800 bg-[#050505] p-5 font-mono text-xs text-zinc-400">
                <Cpu className="h-5 w-5 shrink-0 text-[#FFC857]" />
                <span>
                  Click <strong className="text-[#FFC857]">Run Bare-Metal MLX DeMo Bench</strong> to execute a real
                  8-layer 256×256 2D-DCT Top-k compression pass on your local Apple Silicon right now.
                </span>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* PLUG INTO CURSOR / CLAUDE / CODEX: NATIVE STDIO MCP + STREAMING /V1 SHIELD */}
      <section className="border border-zinc-800 bg-[#0B0C10]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Plug className="h-4 w-4 text-[#45F3FF]" />
            <h2 className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-100">
              Universal AI Interop · Native Stdio MCP &amp; Streaming Shield Proxy
            </h2>
          </div>
          <span className="font-mono text-[10px] uppercase text-zinc-500">
            Cursor · Claude Desktop · Codex · Antigravity
          </span>
        </div>

        <div className="grid grid-cols-1 divide-y divide-zinc-800 lg:grid-cols-2 lg:divide-x lg:divide-y-0">
          <div className="p-5">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#45F3FF]">
                MCP Host Config (6 Sovereign Tools)
              </span>
              <button
                type="button"
                onClick={() => copySnippet("mcp", mcpConfigJson)}
                className="inline-flex items-center gap-1 border border-zinc-700 bg-[#050505] px-2.5 py-1 font-mono text-[10px] uppercase text-zinc-300 hover:border-[#45F3FF] hover:text-[#45F3FF]"
              >
                {copiedSnippet === "mcp" ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                <span>{copiedSnippet === "mcp" ? "Copied" : "Copy JSON"}</span>
              </button>
            </div>
            <pre className="overflow-x-auto border border-zinc-800 bg-[#050505] p-3 font-mono text-[11px] leading-relaxed text-zinc-200">
              <code>{mcpConfigJson}</code>
            </pre>
          </div>

          <div className="p-5">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-400">
                Streaming OpenAI /v1 Proxy + Ring 2 Shield
              </span>
              <button
                type="button"
                onClick={() => copySnippet("sse", sseShieldCmd)}
                className="inline-flex items-center gap-1 border border-zinc-700 bg-[#050505] px-2.5 py-1 font-mono text-[10px] uppercase text-zinc-300 hover:border-emerald-400 hover:text-emerald-400"
              >
                {copiedSnippet === "sse" ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                <span>{copiedSnippet === "sse" ? "Copied" : "Copy curl"}</span>
              </button>
            </div>
            <pre className="overflow-x-auto border border-zinc-800 bg-[#050505] p-3 font-mono text-[11px] leading-relaxed text-zinc-200">
              <code>{sseShieldCmd}</code>
            </pre>
          </div>
        </div>
      </section>
    </div>
  );
}
