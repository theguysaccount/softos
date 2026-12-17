import { useCallback, useEffect, useState } from "react";
import {
  Check,
  Copy,
  Database,
  Download,
  FileUp,
  FolderSync,
  HardDrive,
  Laptop,
  Play,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import { apiDelete, apiDownload, apiGet, apiPost, apiUpload, formatRelativeTime } from "../api";

interface TrustedPeer {
  device_id: string;
  device_name: string;
  peer_url: string;
  shard_url: string;
  chip: string;
  total_ram_gb: number;
  paired_at: number;
  last_sync_at: number | null;
}

interface FlashdriveStatus {
  identity: {
    device_id: string;
    device_name: string;
    pod_id: string;
    ed25519_public_key_hex: string;
  };
  encryption: string;
  storage_model: string;
  counts: {
    threads: number;
    turns: number;
    tasks: number;
    facts: number;
    tombstones: number;
    blobs: number;
    signed_ops: number;
    trusted_peers: number;
  };
  encrypted_blob_bytes: number;
  trusted_peers: TrustedPeer[];
  flashdrive_dir: string;
  auto_sync?: {
    interval_seconds: number;
    runs: number;
    last_run_at: number | null;
    blind_drop_dir: string;
  };
}

interface P2PThread {
  id: string;
  platform: string;
  native_id: string;
  machine: string;
  title: string;
  summary: string;
  project_slug: string;
  model: string;
  turn_count: number;
  last_user_prompt: string;
  last_assistant_reply: string;
  updated_ts_ms: number;
  turns?: { id: string; turn_index: number; role: string; content: string }[];
}

interface P2PBlob {
  blob_id: string;
  name: string;
  kind: string;
  mime_type: string;
  size_bytes: number;
  plaintext_sha256: string;
  present_locally: boolean;
  created_ts_ms: number;
}

interface PairInvite {
  token: string;
  pair_code: string;
  host_url: string;
  bootstrap_cmd: string;
  expires_in_seconds: number;
  pod_id: string;
}

interface VersionedFact {
  id: string;
  subject_key: string;
  predicate: string;
  value: string;
  source_id: string;
  source_digest: string;
  supersedes_id: string | null;
  valid_from: number;
}

interface EvalRun {
  id: string;
  created_at: number;
  mode: string;
  duration_ms: number;
  metrics: {
    user_active_facts: number;
    stress_cases: number;
    supersession_accuracy: number;
    deletion_lineage_accuracy: number;
    stale_fact_leak_rate: number;
    context_reduction_ratio: number;
  };
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

export function FlashdriveView() {
  const [fdStatus, setFdStatus] = useState<FlashdriveStatus | null>(null);
  const [threads, setThreads] = useState<P2PThread[]>([]);
  const [selectedThread, setSelectedThread] = useState<P2PThread | null>(null);
  const [platformFilter, setPlatformFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [blobs, setBlobs] = useState<P2PBlob[]>([]);
  const [facts, setFacts] = useState<VersionedFact[]>([]);
  const [evalRuns, setEvalRuns] = useState<EvalRun[]>([]);

  const [pairInvite, setPairInvite] = useState<PairInvite | null>(null);
  const [copiedPair, setCopiedPair] = useState(false);
  const [dropDirInput, setDropDirInput] = useState("");
  const [actionBanner, setActionBanner] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  // Versioned Fact Form
  const [factSubject, setFactSubject] = useState("");
  const [factPredicate, setFactPredicate] = useState("");
  const [factValue, setFactValue] = useState("");
  const [factSource, setFactSource] = useState("user-console");
  const [lastDeletionReport, setLastDeletionReport] = useState<Record<string, any> | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [st, th, bl, fa, ev] = await Promise.all([
        apiGet<FlashdriveStatus>("/api/flashdrive/status"),
        apiGet<{ threads: P2PThread[] }>(
          `/api/flashdrive/threads?limit=40${platformFilter !== "all" ? `&platform=${encodeURIComponent(platformFilter)}` : ""}`
        ),
        apiGet<{ blobs: P2PBlob[] }>("/api/flashdrive/blobs?limit=40"),
        apiGet<{ facts: VersionedFact[] }>("/api/memory/facts?limit=40"),
        apiGet<{ runs: EvalRun[] }>("/api/eval/runs?limit=5"),
      ]);
      setFdStatus(st);
      if (st.auto_sync?.blind_drop_dir && !dropDirInput) {
        setDropDirInput(st.auto_sync.blind_drop_dir);
      }
      setThreads(th.threads || []);
      setBlobs(bl.blobs || []);
      setFacts(fa.facts || []);
      setEvalRuns(ev.runs || []);
    } catch (err: any) {
      setActionBanner(`Load error: ${err?.message || err}`);
    }
  }, [platformFilter, dropDirInput]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  async function runSearch() {
    if (!searchQuery.trim()) {
      await loadAll();
      return;
    }
    setBusy("search");
    try {
      const res = await apiGet<{ threads: P2PThread[] }>(
        `/api/flashdrive/search?q=${encodeURIComponent(searchQuery.trim())}&limit=30`
      );
      setThreads(res.threads || []);
    } finally {
      setBusy(null);
    }
  }

  async function openThread(id: string) {
    try {
      const full = await apiGet<P2PThread>(`/api/flashdrive/threads/${encodeURIComponent(id)}?turn_limit=30`);
      setSelectedThread(full);
    } catch (err: any) {
      setActionBanner(`Could not read thread: ${err?.message || err}`);
    }
  }

  async function handleIngest() {
    setBusy("ingest");
    try {
      const res = await apiPost<{ ingested: Record<string, number> }>("/api/flashdrive/ingest", {
        limit_per_platform: 25,
      });
      const ing = res.ingested || {};
      setActionBanner(
        `Ingested Antigravity=${ing.antigravity ?? 0} · Codex=${ing.codex ?? 0} · Claude=${ing.claude ?? 0} · Turns=${ing.turns ?? 0}`
      );
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Ingest failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleSyncPeers() {
    setBusy("sync");
    try {
      const res = await apiPost<{ synced_peers: number; note?: string; results?: any[] }>("/api/flashdrive/sync", {});
      if (res.synced_peers === 0) {
        setActionBanner(res.note || "No paired laptops registered yet — click Pair Another Laptop.");
      } else {
        setActionBanner(`Synced with ${res.synced_peers} paired Ring 1 laptop(s).`);
      }
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Sync failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleCreatePairInvite() {
    setBusy("pair");
    try {
      const inv = await apiPost<PairInvite>("/api/pod/pair/create", { ttl_seconds: 1800, enable_lan: true });
      setPairInvite(inv);
      setCopiedPair(false);
    } catch (err: any) {
      setActionBanner(`Pairing invite failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleBlindDropSync() {
    setBusy("drop");
    try {
      const res = await apiPost<{
        drop_dir: string;
        accepted_ops: number;
        exported_ops: number;
        exported_blobs: number;
      }>("/api/flashdrive/blind-drop/sync", {
        drop_dir: dropDirInput.trim() || undefined,
        remember: Boolean(dropDirInput.trim()),
      });
      setActionBanner(
        `Zero-Knowledge Blind Drop synced (${res.drop_dir}) · imported ${res.accepted_ops} ops · exported ${res.exported_ops} encrypted ops & ${res.exported_blobs} blobs (0 plaintext).`
      );
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Blind drop failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleFileUpload(file: File | null) {
    if (!file) return;
    setBusy("upload");
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("kind", file.name.endsWith(".safetensors") ? "adapter" : "file");
      const res = await apiUpload<{ blob: P2PBlob }>("/api/flashdrive/blobs", fd);
      setActionBanner(`AES-256-GCM encrypted & stored ${res.blob.name} (${res.blob.blob_id}).`);
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Upload failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleAddFact(e: React.FormEvent) {
    e.preventDefault();
    if (!factSubject.trim() || !factPredicate.trim() || !factValue.trim()) return;
    setBusy("fact");
    try {
      const res = await apiPost<{ fact: VersionedFact }>("/api/memory/facts", {
        subject: factSubject.trim(),
        predicate: factPredicate.trim(),
        value: factValue.trim(),
        source_id: factSource.trim() || "user-console",
      });
      setActionBanner(
        res.fact.supersedes_id
          ? `Superseded prior fact (${res.fact.supersedes_id}) with authoritative value "${res.fact.value}" & queued P2P sync.`
          : `Recorded cited fact "${res.fact.subject_key} · ${res.fact.predicate} = ${res.fact.value}" & queued P2P sync.`
      );
      setFactValue("");
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Fact error: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleDeleteFact(factId: string) {
    setBusy(`del-${factId}`);
    try {
      const res = await apiDelete<{ report: Record<string, any> }>(`/api/memory/facts/${encodeURIComponent(factId)}`);
      setLastDeletionReport(res.report || res);
      setActionBanner(`Cryptographically deleted ${factId} and emitted signed P2P Tombstone.`);
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Deletion failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  async function handleRunEval() {
    setBusy("eval");
    try {
      const res = await apiPost<{ run: EvalRun }>("/api/eval/run", {});
      setActionBanner(
        `Eval ${res.run.id}: ${(res.run.metrics.supersession_accuracy * 100).toFixed(0)}% supersession · ${(
          res.run.metrics.deletion_lineage_accuracy * 100
        ).toFixed(0)}% deletion audit · ${res.run.metrics.context_reduction_ratio}x context reduction (${res.run.duration_ms}ms).`
      );
      await loadAll();
    } catch (err: any) {
      setActionBanner(`Eval failed: ${err?.message || err}`);
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-4 sm:p-6">
      {/* Header & P2P Flashdrive Identity Strip */}
      <div className="border border-zinc-800 bg-[#0B0C10] p-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.16em] text-[#45F3FF]">
              <HardDrive className="h-3.5 w-3.5" />
              Ring 1 Peer-to-Peer Encrypted Flashdrive · Sovereign Thread &amp; Fact Mesh
            </div>
            <h1 className="mt-1 font-display text-xl font-semibold text-zinc-100">
              {fdStatus?.identity.device_name || "Local SoftOS Pod"}
            </h1>
            <p className="mt-1 font-mono text-[11px] text-zinc-400">
              Pod <span className="text-zinc-200">{fdStatus?.identity.pod_id || "—"}</span> · Device{" "}
              <span className="text-zinc-200">{fdStatus?.identity.device_id || "—"}</span> ·{" "}
              <span className="text-emerald-400">{fdStatus?.encryption || "AES-256-GCM + Ed25519"}</span>
              {fdStatus?.auto_sync && (
                <>
                  {" "}
                  · Auto-sync every {fdStatus.auto_sync.interval_seconds}s (last:{" "}
                  {formatRelativeTime(fdStatus.auto_sync.last_run_at)})
                </>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={handleCreatePairInvite}
              disabled={busy !== null}
              className="flex items-center gap-1.5 border border-[#45F3FF]/60 bg-[#45F3FF]/10 px-3 py-1.5 font-mono text-xs uppercase tracking-wider text-[#45F3FF] transition hover:bg-[#45F3FF]/20 disabled:opacity-50"
            >
              <Laptop className="h-3.5 w-3.5" />
              Pair Another Laptop
            </button>
            <button
              onClick={handleIngest}
              disabled={busy !== null}
              className="flex items-center gap-1.5 border border-zinc-700 bg-zinc-900 px-3 py-1.5 font-mono text-xs uppercase tracking-wider text-zinc-200 transition hover:border-zinc-500 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${busy === "ingest" ? "animate-spin" : ""}`} />
              Ingest Local Threads
            </button>
            <button
              onClick={handleSyncPeers}
              disabled={busy !== null}
              className="flex items-center gap-1.5 border border-emerald-500/50 bg-emerald-500/10 px-3 py-1.5 font-mono text-xs uppercase tracking-wider text-emerald-400 transition hover:bg-emerald-500/20 disabled:opacity-50"
            >
              <FolderSync className="h-3.5 w-3.5" />
              Sync Peers
            </button>
          </div>
        </div>

        {/* Live Counts Strip (Genuine Real Counts Only) */}
        <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-6">
          {[
            { label: "P2P Threads", val: fdStatus?.counts.threads ?? 0 },
            { label: "Synced Turns", val: fdStatus?.counts.turns ?? 0 },
            { label: "Active Facts", val: facts.length },
            { label: "Tombstones", val: fdStatus?.counts.tombstones ?? 0 },
            { label: "Encrypted Blobs", val: fdStatus?.counts.blobs ?? 0 },
            { label: "Paired Laptops", val: fdStatus?.counts.trusted_peers ?? 0 },
          ].map((stat) => (
            <div key={stat.label} className="border border-zinc-800/80 bg-[#050505] px-3 py-2">
              <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">{stat.label}</div>
              <div className="mt-0.5 font-mono text-lg font-semibold text-zinc-100 tabular-nums">{stat.val}</div>
            </div>
          ))}
        </div>

        {actionBanner && (
          <div className="mt-3 border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 font-mono text-xs text-emerald-300">
            {actionBanner}
          </div>
        )}

        {/* 1-Command Zero-Cloud LAN Pairing Invite Box */}
        {pairInvite && (
          <div className="mt-3 border border-[#45F3FF]/50 bg-[#07131A] p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-mono text-xs text-[#45F3FF]">
                ONE-TIME LAN PAIRING COMMAND · Pair Code <span className="font-bold text-[#FFC857]">{pairInvite.pair_code}</span>{" "}
                · Single-use ({Math.round(pairInvite.expires_in_seconds / 60)} min TTL)
              </div>
              <button
                onClick={() => {
                  navigator.clipboard.writeText(pairInvite.bootstrap_cmd);
                  setCopiedPair(true);
                }}
                className="flex items-center gap-1 border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-2.5 py-1 font-mono text-[11px] text-[#45F3FF] hover:bg-[#45F3FF]/20"
              >
                {copiedPair ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                {copiedPair ? "Copied" : "Copy Command"}
              </button>
            </div>
            <pre className="mt-2 overflow-x-auto border border-zinc-800 bg-[#050505] p-2.5 font-mono text-[11px] text-emerald-300">
              {pairInvite.bootstrap_cmd}
            </pre>
            <p className="mt-1.5 font-mono text-[10px] text-zinc-400">
              Run on any Mac/Linux laptop on the same Wi-Fi or Tailscale. Pulls SoftOS over LAN, exchanges Ed25519 + AES-256-GCM Pod key, burns the token, and runs immediate bidirectional sync.
            </p>
          </div>
        )}
      </div>

      {/* Main Two-Column Grid: P2P Threads + Encrypted File Vault & Blind Dead-Drop */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left 7 cols: Cross-Agent P2P Thread Browser */}
        <div className="flex flex-col border border-zinc-800 bg-[#0B0C10] lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-3">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
              Cross-Agent P2P Threads ({threads.length})
            </div>
            <div className="flex flex-wrap items-center gap-1">
              {["all", "antigravity", "codex", "claude"].map((p) => (
                <button
                  key={p}
                  onClick={() => setPlatformFilter(p)}
                  className={`border px-2 py-0.5 font-mono text-[10px] uppercase transition ${
                    platformFilter === p
                      ? "border-[#45F3FF]/60 bg-[#45F3FF]/10 text-[#45F3FF]"
                      : "border-zinc-800 text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2 border-b border-zinc-800 px-4 py-2">
            <Search className="h-3.5 w-3.5 text-zinc-500" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && runSearch()}
              placeholder="Search local P2P-synced Antigravity, Codex & Claude threads..."
              className="flex-1 bg-transparent font-mono text-xs text-zinc-200 outline-none placeholder:text-zinc-600"
            />
            <button
              onClick={runSearch}
              className="border border-zinc-700 px-2 py-0.5 font-mono text-[10px] uppercase text-zinc-300 hover:border-[#45F3FF]"
            >
              Search
            </button>
          </div>

          <div className="max-h-[380px] divide-y divide-zinc-800/70 overflow-y-auto">
            {threads.length === 0 ? (
              <div className="p-6 text-center font-mono text-xs text-zinc-500">
                No synced threads yet — click <span className="text-zinc-300">Ingest Local Threads</span> above.
              </div>
            ) : (
              threads.map((th) => (
                <button
                  key={th.id}
                  onClick={() => openThread(th.id)}
                  className={`block w-full px-4 py-3 text-left transition hover:bg-zinc-900/70 ${
                    selectedThread?.id === th.id ? "bg-[#45F3FF]/5" : ""
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-xs font-medium text-zinc-100">
                      {th.title || th.id}
                    </span>
                    <span className="shrink-0 border border-zinc-700 px-1.5 py-0.5 font-mono text-[9px] uppercase text-[#45F3FF]">
                      {th.platform}
                    </span>
                  </div>
                  <div className="mt-1 line-clamp-2 font-mono text-[11px] text-zinc-400">
                    {th.summary || th.last_user_prompt || "Encrypted metadata synced"}
                  </div>
                  <div className="mt-1.5 flex items-center gap-3 font-mono text-[10px] text-zinc-500">
                    <span>{th.machine}</span>
                    {th.project_slug && <span>repo: {th.project_slug}</span>}
                    <span>{th.turn_count} turns</span>
                  </div>
                </button>
              ))
            )}
          </div>

          {selectedThread && (
            <div className="border-t border-zinc-700 bg-[#050505] p-4">
              <div className="flex items-center justify-between">
                <div className="font-mono text-xs font-semibold text-[#45F3FF]">
                  {selectedThread.title} ({selectedThread.platform})
                </div>
                <button
                  onClick={() => setSelectedThread(null)}
                  className="font-mono text-[10px] uppercase text-zinc-500 hover:text-zinc-300"
                >
                  Close
                </button>
              </div>
              <div className="mt-2 max-h-[200px] space-y-2 overflow-y-auto">
                {(selectedThread.turns || []).length === 0 ? (
                  <div className="font-mono text-[11px] text-zinc-400">
                    {selectedThread.summary || "No individual turn chunks indexed for this thread yet."}
                  </div>
                ) : (
                  (selectedThread.turns || []).map((t) => (
                    <div key={t.id} className="border border-zinc-800/80 bg-[#0B0C10] p-2">
                      <div className="font-mono text-[9px] uppercase text-zinc-500">{t.role}</div>
                      <div className="mt-0.5 whitespace-pre-wrap font-mono text-[11px] text-zinc-300">
                        {t.content.slice(0, 500)}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right 5 cols: Encrypted File Vault + Offline Blind Dead-Drop + Paired Devices */}
        <div className="space-y-5 lg:col-span-5">
          {/* Encrypted File Vault */}
          <div className="border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="flex items-center justify-between">
              <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
                Encrypted Flashdrive Blobs ({blobs.length})
              </div>
              <label className="flex cursor-pointer items-center gap-1.5 border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-2.5 py-1 font-mono text-[10px] uppercase text-[#45F3FF] hover:bg-[#45F3FF]/20">
                <FileUp className="h-3.5 w-3.5" />
                Encrypt File
                <input
                  type="file"
                  className="hidden"
                  onChange={(e) => handleFileUpload(e.target.files?.[0] || null)}
                />
              </label>
            </div>
            <p className="mt-1 font-mono text-[10px] text-zinc-500">
              Files &amp; LoRA adapters stored as AES-256-GCM ciphertext, SHA-256 verified, and synced P2P to paired laptops.
            </p>
            <div className="mt-3 max-h-[160px] space-y-1.5 overflow-y-auto">
              {blobs.length === 0 ? (
                <div className="border border-dashed border-zinc-800 p-3 text-center font-mono text-[11px] text-zinc-500">
                  No encrypted files stored yet.
                </div>
              ) : (
                blobs.map((b) => (
                  <div
                    key={b.blob_id}
                    className="flex items-center justify-between border border-zinc-800 bg-[#050505] px-3 py-2"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-mono text-xs text-zinc-200">{b.name}</div>
                      <div className="font-mono text-[10px] text-zinc-500">
                        {formatBytes(b.size_bytes)} · {b.kind} · sha256:{b.plaintext_sha256.slice(0, 10)}
                      </div>
                    </div>
                    <button
                      onClick={() => apiDownload(`/api/flashdrive/blobs/${encodeURIComponent(b.blob_id)}`, b.name)}
                      className="ml-2 shrink-0 border border-zinc-700 p-1.5 text-zinc-300 hover:border-[#45F3FF] hover:text-[#45F3FF]"
                      title="Decrypt & download"
                    >
                      <Download className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Offline Zero-Knowledge Blind Dead-Drop (R2 / iCloud / USB Bridge) */}
          <div className="border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
              Offline Zero-Knowledge Dead-Drop (R2 / iCloud / USB)
            </div>
            <p className="mt-1 font-mono text-[10px] text-zinc-500">
              Bridges laptops on different networks using pure AES-256-GCM + Ed25519 ciphertext packs (zero plaintext on disk or cloud).
            </p>
            <div className="mt-2.5 flex gap-2">
              <input
                value={dropDirInput}
                onChange={(e) => setDropDirInput(e.target.value)}
                placeholder="~/Library/Mobile Documents/.../SoftOS-Drop (or R2 mount)"
                className="flex-1 border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-[11px] text-zinc-200 outline-none focus:border-[#45F3FF]"
              />
              <button
                onClick={handleBlindDropSync}
                disabled={busy !== null}
                className="border border-emerald-500/50 bg-emerald-500/10 px-3 py-1.5 font-mono text-[10px] uppercase text-emerald-400 hover:bg-emerald-500/20"
              >
                Sync Drop
              </button>
            </div>
          </div>

          {/* Paired Ring 1 Laptops */}
          <div className="border border-zinc-800 bg-[#0B0C10] p-4">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
              Paired Ring 1 Laptops ({fdStatus?.trusted_peers.length ?? 0})
            </div>
            <div className="mt-2 space-y-1.5">
              {(fdStatus?.trusted_peers || []).length === 0 ? (
                <div className="font-mono text-[11px] text-zinc-500">
                  No other laptops paired yet — click <span className="text-[#45F3FF]">Pair Another Laptop</span> above.
                </div>
              ) : (
                (fdStatus?.trusted_peers || []).map((p) => (
                  <div
                    key={p.device_id}
                    className="flex items-center justify-between border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-xs"
                  >
                    <div>
                      <div className="text-zinc-100">{p.device_name}</div>
                      <div className="text-[10px] text-zinc-500">
                        {p.chip || "Paired peer"} · {p.peer_url || p.device_id}
                      </div>
                    </div>
                    <span className="text-[10px] text-emerald-400">
                      Synced {formatRelativeTime(p.last_sync_at)}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Row: Versioned Factual Memory Lineage + Reproducible Eval Harness */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Versioned Factual Memory & Cryptographic Deletion */}
        <div className="border border-zinc-800 bg-[#0B0C10] p-4 lg:col-span-7">
          <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
            <Database className="h-3.5 w-3.5 text-[#FFC857]" />
            Versioned Factual Memory &amp; Cryptographic Deletion Ledger
          </div>
          <p className="mt-1 font-mono text-[10px] text-zinc-400">
            Mutable facts stay inspectable and cited here (never stale in LoRA). Updating supersedes prior rows deterministically; deleting emits a SHA-256 audit report + signed P2P Tombstone across laptops.
          </p>

          <form onSubmit={handleAddFact} className="mt-3 grid gap-2 sm:grid-cols-4">
            <input
              value={factSubject}
              onChange={(e) => setFactSubject(e.target.value)}
              placeholder="Subject (e.g. Project Orion)"
              className="border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
            />
            <input
              value={factPredicate}
              onChange={(e) => setFactPredicate(e.target.value)}
              placeholder="Attribute (e.g. budget)"
              className="border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
            />
            <input
              value={factValue}
              onChange={(e) => setFactValue(e.target.value)}
              placeholder="Value (e.g. $90,000)"
              className="border border-zinc-800 bg-[#050505] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
            />
            <div className="flex gap-1.5">
              <input
                value={factSource}
                onChange={(e) => setFactSource(e.target.value)}
                placeholder="Source ID"
                className="w-full border border-zinc-800 bg-[#050505] px-2 py-1.5 font-mono text-xs text-zinc-300 outline-none focus:border-[#FFC857]"
              />
              <button
                type="submit"
                disabled={busy !== null}
                className="flex shrink-0 items-center gap-1 border border-[#FFC857]/60 bg-[#FFC857]/10 px-2.5 py-1.5 font-mono text-xs text-[#FFC857] hover:bg-[#FFC857]/20"
              >
                <Plus className="h-3.5 w-3.5" />
                Save
              </button>
            </div>
          </form>

          <div className="mt-3 max-h-[200px] space-y-1.5 overflow-y-auto">
            {facts.length === 0 ? (
              <div className="border border-dashed border-zinc-800 p-3 text-center font-mono text-[11px] text-zinc-500">
                No active versioned facts recorded yet.
              </div>
            ) : (
              facts.map((f) => (
                <div
                  key={f.id}
                  className="flex items-center justify-between gap-2 border border-zinc-800 bg-[#050505] px-3 py-2 font-mono text-xs"
                >
                  <div className="min-w-0">
                    <span className="text-[#FFC857]">{f.subject_key}</span>{" "}
                    <span className="text-zinc-500">· {f.predicate} =</span>{" "}
                    <span className="font-semibold text-zinc-100">{f.value}</span>
                    <div className="mt-0.5 text-[10px] text-zinc-500">
                      source: {f.source_id} · digest: {f.source_digest.slice(0, 12)}
                      {f.supersedes_id && <span className="text-emerald-400"> · supersedes {f.supersedes_id}</span>}
                    </div>
                  </div>
                  <button
                    onClick={() => handleDeleteFact(f.id)}
                    className="shrink-0 border border-rose-500/40 bg-rose-500/10 p-1.5 text-rose-400 hover:bg-rose-500/20"
                    title="Delete with SHA-256 lineage audit + P2P tombstone"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>

          {lastDeletionReport && (
            <div className="mt-3 border border-rose-500/40 bg-rose-950/20 p-2.5 font-mono text-[10px] text-rose-200">
              <div className="font-semibold text-rose-300">SHA-256 Deletion Audit Report</div>
              <pre className="mt-1 overflow-x-auto text-[10px]">
                {JSON.stringify(lastDeletionReport, null, 2)}
              </pre>
            </div>
          )}
        </div>

        {/* Reproducible Personal Eval Harness */}
        <div className="border border-zinc-800 bg-[#0B0C10] p-4 lg:col-span-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              Personal Eval Harness ({evalRuns.length} runs)
            </div>
            <button
              onClick={handleRunEval}
              disabled={busy !== null}
              className="flex items-center gap-1 border border-emerald-500/60 bg-emerald-500/10 px-2.5 py-1 font-mono text-[10px] uppercase text-emerald-400 hover:bg-emerald-500/20"
            >
              <Play className="h-3 w-3" />
              Run Eval
            </button>
          </div>
          <p className="mt-1 font-mono text-[10px] text-zinc-400">
            Verifies deterministic supersession accuracy, adapter-contamination lineage, and context-token reduction. Starts at genuine 0 runs.
          </p>

          <div className="mt-3 space-y-2">
            {evalRuns.length === 0 ? (
              <div className="border border-dashed border-zinc-800 p-4 text-center font-mono text-[11px] text-zinc-500">
                0 eval runs recorded yet — click <span className="text-emerald-400">Run Eval</span> or run{" "}
                <code>softos eval run</code>.
              </div>
            ) : (
              evalRuns.map((r) => (
                <div key={r.id} className="border border-zinc-800 bg-[#050505] p-3 font-mono text-xs">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-zinc-200">{r.id}</span>
                    <span className="text-zinc-500">
                      {formatRelativeTime(r.created_at)} · {r.duration_ms}ms
                    </span>
                  </div>
                  <div className="mt-2 grid grid-cols-3 gap-2 text-[10px]">
                    <div>
                      <div className="text-zinc-500">Supersession</div>
                      <div className="text-sm font-semibold text-emerald-400">
                        {(r.metrics.supersession_accuracy * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-zinc-500">Deletion Audit</div>
                      <div className="text-sm font-semibold text-[#45F3FF]">
                        {(r.metrics.deletion_lineage_accuracy * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-zinc-500">Ctx Shrink</div>
                      <div className="text-sm font-semibold text-[#FFC857]">
                        {r.metrics.context_reduction_ratio}x
                      </div>
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
