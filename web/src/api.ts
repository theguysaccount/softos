export interface HardwareTier {
  tier_id: string;
  label: string;
  min_memory_gb: number;
  recommended_model_mlx: string;
  recommended_model_cuda: string;
  recommended_model_ollama: string;
  lora_rank: number;
  lora_layers: number;
  lora_batch_size: number;
  lora_max_seq_len: number;
  grad_checkpoint: boolean;
  notes: string;
}

export interface HardwareProfile {
  hostname: string;
  os_name: string;
  os_version: string;
  arch: string;
  cpu_brand: string;
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  accelerator: string;
  accelerator_name: string;
  unified_memory: boolean;
  total_ram_gb: number;
  available_ram_gb: number;
  vram_gb: number;
  effective_ai_memory_gb: number;
  disk_free_gb: number;
  on_ac_power: boolean;
  battery_percent: number | null;
  cpu_percent: number;
  memory_percent: number;
  idle_seconds: number | null;
  lan_ip: string | null;
  tailscale_ip: string | null;
  preferred_backend: string;
  dream_backend: string;
  capabilities: Record<string, boolean>;
  tier: HardwareTier;
}

export interface DiscoveredModel {
  id: string;
  name: string;
  path: string;
  backend: string;
  size_gb: number;
  quantization: string;
  architecture: string;
  lora_supported: boolean;
  source: string;
}

export interface CatalogModel {
  repo_id: string;
  name: string;
  est_size_gb: number;
  quantization: string;
  lora_supported: boolean;
  fits_this_machine: boolean;
  tier_id?: string;
  min_ram_gb?: number;
  min_memory_gb?: number;
  backend?: string;
  installed?: boolean;
  recommended?: boolean;
  notes?: string;
}

export interface AdapterRecord {
  id: string;
  name: string;
  base_model: string;
  dream_run_id: string | null;
  path: string;
  parent_adapter_id: string | null;
  example_count: number;
  val_loss: number | null;
  active: number;
  created_at: number;
}

export interface MorningBriefingDoc {
  title?: string;
  name?: string;
  path: string;
  modified_at?: number;
  mtime?: number;
}

export interface MorningBriefingTodo {
  text?: string;
  title?: string;
  due?: string | null;
  due_date?: string | null;
  source?: string;
  path?: string;
}

export interface MorningBriefingRepo {
  name?: string;
  path: string;
  branch?: string;
  dirty_count?: number;
  changes?: number;
  status?: string;
}

export interface MorningBriefing {
  generated_at?: number;
  recent_docs?: MorningBriefingDoc[];
  modified_files?: MorningBriefingDoc[];
  recent_files?: MorningBriefingDoc[];
  open_todos?: MorningBriefingTodo[];
  upcoming_due_dates?: MorningBriefingTodo[];
  todos?: MorningBriefingTodo[];
  due_dates?: MorningBriefingTodo[];
  dirty_repos?: MorningBriefingRepo[];
  dirty_git_repos?: MorningBriefingRepo[];
  latest_dream?: {
    id?: string;
    adapter_name?: string;
    initial_val_loss?: number | null;
    final_val_loss?: number | null;
    delta?: number | null;
    verdict?: string;
    finished_at?: number | null;
    example_count?: number;
  } | null;
  dream_delta?: Record<string, any> | null;
  pending_dream_count?: number;
  pending_memories?: number;
  undreamed_turns?: number;
  queued_examples?: number;
  active_adapter_name?: string | null;
  summary?: string;
}

export interface SuggestedSource {
  path: string;
  name: string;
  kind: string;
  reason?: string;
  description?: string;
  file_count_hint?: number;
  doc_count?: number;
  already_watched?: boolean;
  watched?: boolean;
}

export interface ClusterNode {
  node_id: string;
  name?: string;
  hostname?: string;
  base_url?: string;
  accelerator?: string;
  accelerator_name?: string;
  total_ram_gb?: number;
  available_ram_gb?: number;
  effective_memory_gb?: number;
  is_local?: boolean;
  enabled?: boolean | number;
  status?: string;
  role?: string;
  quarantined?: boolean;
  head_layers?: number | null;
  tail_layers?: number | null;
  tail_layer_start?: number | null;
  tail_layer_end?: number | null;
  local_layers?: number[] | null;
  local_layer_indices?: number[] | null;
  latency_ms?: number | null;
  layer_start?: number | null;
  layer_end?: number | null;
  layer_count?: number | null;
  share_pct?: number | null;
  total_layers?: number | null;
  loaded_model?: string | null;
  last_heartbeat?: number | null;
}

export interface SandwichPrivacy {
  enabled: boolean;
  active?: boolean;
  plaintext_exposed: boolean;
  personal_lora_local_only: boolean;
  head_layers: number;
  tail_layers: number;
  local_layers?: number[] | number;
  remote_middle_layers?: number[] | number;
  offloaded_layer_pct: number;
}

export interface SpotCheckSummary {
  rate: number;
  total_run: number;
  total_passed: number;
  total_failed: number;
  pass_rate?: number | null;
  quarantined_peers: Array<string | Record<string, any>> | number;
  quarantined_count?: number;
  last_check?: SpotCheckResult | null;
}

export interface ExchangePeerRecord {
  peer_id: string;
  peer_name?: string;
  earned_credits: number;
  spent_credits: number;
  slashed_credits?: number;
  earned_layer_tokens?: number;
  spent_layer_tokens?: number;
  spot_checks_passed: number;
  spot_checks_failed: number;
  trust_score: number;
  quarantined: boolean;
}

export interface ExchangeLedgerEntry {
  id: string;
  peer_id: string;
  peer_name?: string;
  direction: "earned" | "spent" | "slashed" | string;
  layer_tokens: number;
  compute_credits: number;
  spot_check_passed?: number | boolean | null;
  cos_sim?: number | null;
  reason?: string;
  prev_hash?: string;
  entry_hash?: string;
  created_at: number;
}

export interface ExchangeX402Overflow {
  enabled: boolean;
  rate_usdc_per_1m_layer_tokens: number;
  currency: string;
  network: string;
}

export interface ExchangeLedgerSummary {
  earned_layer_tokens: number;
  spent_layer_tokens: number;
  earned_credits: number;
  spent_credits: number;
  slashed_credits: number;
  net_credits: number;
  tit_for_tat_ratio: number | null;
  spot_checks_total: number;
  spot_checks_passed: number;
  spot_checks_failed?: number;
  spot_check_pass_rate: number | null;
  quarantined_peers?: number | string[];
  chain_valid: boolean;
  entries_count?: number;
  entries_checked?: number;
  peers: ExchangePeerRecord[];
  x402_overflow?: ExchangeX402Overflow;
  recent_entries?: ExchangeLedgerEntry[];
}

export interface SpotCheckResult {
  passed: boolean | null;
  skipped?: boolean;
  peer_id?: string;
  peer_name?: string;
  layer_start?: number;
  layer_end?: number;
  cos_sim?: number | null;
  max_abs_err?: number | null;
  reason: string;
}

export interface CartridgeBenchmarks {
  nll_before?: number | null;
  nll_after?: number | null;
  nll_reduction_pct?: number | null;
  zero_ctx_nll_before?: number | null;
  zero_ctx_nll_after?: number | null;
  dp_clip_norm?: number | null;
  pii_scrubbed?: boolean;
  [key: string]: any;
}

export interface CartridgeManifest {
  schema_version?: string;
  cartridge_id?: string;
  name?: string;
  domain?: string;
  version?: string;
  base_model?: string;
  author?: string;
  files_sha256?: Record<string, string>;
  content_sha256?: string;
  benchmarks?: CartridgeBenchmarks | null;
  signature_alg?: string;
  signature?: string;
  key_fingerprint?: string;
  created_at?: number;
}

export interface CartridgeRecord {
  id: string;
  name: string;
  domain: string;
  version: string;
  base_model: string;
  author?: string;
  sha256: string;
  signature?: string;
  verified: number | boolean;
  path?: string;
  manifest_json?: string;
  manifest?: CartridgeManifest | null;
  benchmarks?: CartridgeBenchmarks | null;
  stacked_adapter_id?: string | null;
  installed_at: number;
  download_url?: string;
}

export interface ClusterCapacity {
  node_count?: number;
  online_node_count?: number;
  pooled_memory_gb?: number;
  single_node_memory_gb?: number;
  memory_multiplier?: number;
  total_ram_gb?: number;
  available_ram_gb?: number;
  effective_memory_gb?: number;
  unlocked_model_class?: string;
  recommended_cluster_model?: string;
  max_parameters_4bit_b?: number;
  beats_appliance_128gb?: boolean;
  max_model_params?: string;
  tier_label?: string;
  notes?: string;
}

export interface ClusterPayload {
  ok?: boolean;
  enabled?: boolean;
  backend?: string;
  world_size?: number;
  active_nodes?: number;
  node_count?: number;
  has_active_peers?: boolean;
  pooled_memory_gb?: number;
  pooled_ram_gb?: number;
  total_ram_gb?: number;
  effective_memory_gb?: number;
  unlocked_model_class?: string;
  recommended_cluster_model?: string;
  active_model_path?: string;
  frontier_tier?: string;
  total_layers?: number;
  active_model?: string;
  loaded_model?: string;
  local_node?: ClusterNode;
  nodes?: ClusterNode[];
  peers?: ClusterNode[];
  shard_plan?: ClusterNode[];
  shards?: ClusterNode[];
  capacity?: ClusterCapacity;
  discovery_port?: number;
  discovery_active?: boolean;
  join_command?: string;
  topology?: "linear" | "sandwich" | string;
  sandwich_privacy?: SandwichPrivacy | null;
  spot_check?: SpotCheckSummary | null;
}

export interface NormalizedClusterInfo {
  nodes: ClusterNode[];
  shardPlan: ClusterNode[];
  healthyNodes: ClusterNode[];
  activeNodeCount: number;
  totalRegisteredNodes: number;
  isMultiNode: boolean;
  pooledMemoryGb: number;
  totalRamGb: number;
  effectiveMemoryGb: number;
  memoryMultiplier: number;
  unlockedModelClass: string;
  recommendedClusterModel: string | null;
  totalLayers: number;
  loadedModel: string | null;
  joinCommand: string;
  topology: "linear" | "sandwich";
  sandwichPrivacy: SandwichPrivacy | null;
  spotCheck: SpotCheckSummary | null;
}

function deterministicModelClassFromGb(gb: number): string {
  if (gb >= 120) return "180B+";
  if (gb >= 88) return "70B–120B";
  if (gb >= 42) return "32B";
  if (gb >= 22) return "14B";
  if (gb >= 14) return "7B–8B";
  return "3B";
}

export function isClusterNodeHealthy(node: ClusterNode): boolean {
  if (node.enabled === false || node.enabled === 0) return false;
  if (node.quarantined) return false;
  const st = (node.status || "online").toLowerCase();
  return ![
    "offline",
    "unreachable",
    "error",
    "down",
    "disabled",
    "disconnected",
    "failed",
    "quarantined",
  ].includes(st);
}

export function normalizeCluster(
  cluster: ClusterPayload | null | undefined,
  hw: HardwareProfile
): NormalizedClusterInfo {
  const byId = new Map<string, ClusterNode>();
  const register = (list?: ClusterNode[]) => {
    if (!Array.isArray(list)) return;
    for (const item of list) {
      if (!item) continue;
      const key = item.node_id || item.base_url || item.hostname || item.name || "";
      if (!key) continue;
      const prev = byId.get(key) || ({ node_id: key } as ClusterNode);
      byId.set(key, { ...prev, ...item, node_id: item.node_id || prev.node_id || key });
    }
  };

  if (cluster?.local_node) {
    register([{ ...cluster.local_node, is_local: cluster.local_node.is_local ?? true }]);
  }
  register(cluster?.nodes);
  register(cluster?.peers);
  register(cluster?.shards);
  register(cluster?.shard_plan);

  let nodes = Array.from(byId.values());
  if (nodes.length === 0) {
    nodes = [
      {
        node_id: "local",
        name: hw.hostname,
        hostname: hw.hostname,
        base_url: "local://mlx",
        accelerator: hw.accelerator_name || hw.accelerator,
        total_ram_gb: hw.total_ram_gb,
        available_ram_gb: hw.available_ram_gb,
        effective_memory_gb: hw.effective_ai_memory_gb || hw.total_ram_gb,
        is_local: true,
        status: "online",
        latency_ms: 0,
      },
    ];
  }

  // Sort: local / lower layer_start first
  nodes.sort((a, b) => {
    if (typeof a.layer_start === "number" && typeof b.layer_start === "number") {
      return a.layer_start - b.layer_start;
    }
    if (a.is_local && !b.is_local) return -1;
    if (!a.is_local && b.is_local) return 1;
    return 0;
  });

  const healthyNodes = nodes.filter(isClusterNodeHealthy);
  const activeNodeCount =
    typeof cluster?.world_size === "number" && cluster.world_size > 0
      ? cluster.world_size
      : typeof cluster?.active_nodes === "number" && cluster.active_nodes > 0
      ? cluster.active_nodes
      : Math.max(1, healthyNodes.length);

  const summedTotalRam = healthyNodes.reduce(
    (sum, n) => sum + Number(n.total_ram_gb ?? n.effective_memory_gb ?? 0),
    0
  );
  const summedEffectiveRam = healthyNodes.reduce(
    (sum, n) => sum + Number(n.effective_memory_gb ?? n.total_ram_gb ?? 0),
    0
  );

  const rawTotalRam =
    cluster?.total_ram_gb ??
    cluster?.capacity?.total_ram_gb ??
    (summedTotalRam > 0 ? summedTotalRam : hw.total_ram_gb);

  const rawPooled =
    cluster?.pooled_memory_gb ??
    cluster?.pooled_ram_gb ??
    cluster?.capacity?.pooled_memory_gb ??
    rawTotalRam;

  const rawEffective =
    cluster?.effective_memory_gb ??
    cluster?.pooled_memory_gb ??
    cluster?.capacity?.effective_memory_gb ??
    cluster?.capacity?.pooled_memory_gb ??
    (summedEffectiveRam > 0 ? summedEffectiveRam : hw.effective_ai_memory_gb || hw.total_ram_gb);

  const totalRamGb = Math.round(Number(rawTotalRam || hw.total_ram_gb) * 10) / 10;
  const pooledMemoryGb = Math.round(Number(rawPooled || totalRamGb) * 10) / 10;
  const effectiveMemoryGb = Math.round(Number(rawEffective || pooledMemoryGb) * 10) / 10;
  const memoryMultiplier =
    typeof cluster?.capacity?.memory_multiplier === "number" && cluster.capacity.memory_multiplier > 0
      ? Math.round(cluster.capacity.memory_multiplier * 100) / 100
      : hw.total_ram_gb > 0
      ? Math.round((totalRamGb / hw.total_ram_gb) * 100) / 100
      : 1;

  const unlockedModelClass =
    cluster?.unlocked_model_class ||
    cluster?.frontier_tier ||
    cluster?.capacity?.unlocked_model_class ||
    cluster?.capacity?.max_model_params ||
    deterministicModelClassFromGb(totalRamGb);

  const recommendedClusterModel =
    cluster?.recommended_cluster_model ||
    cluster?.capacity?.recommended_cluster_model ||
    null;

  let maxLayerEnd = 0;
  for (const n of nodes) {
    if (typeof n.layer_end === "number" && n.layer_end > maxLayerEnd) {
      maxLayerEnd = n.layer_end;
    }
    if (typeof n.total_layers === "number" && n.total_layers > maxLayerEnd) {
      maxLayerEnd = n.total_layers;
    }
  }
  const totalLayers =
    typeof cluster?.total_layers === "number" && cluster.total_layers > 0
      ? cluster.total_layers
      : maxLayerEnd;

  const loadedModel =
    cluster?.active_model ||
    cluster?.loaded_model ||
    cluster?.active_model_path ||
    nodes.find((n) => n.loaded_model)?.loaded_model ||
    null;

  const shardPlan =
    Array.isArray(cluster?.shard_plan) && cluster!.shard_plan!.length > 0
      ? cluster!.shard_plan!.map((sp) => {
          const match = byId.get(sp.node_id || sp.base_url || sp.hostname || sp.name || "");
          return match ? { ...match, ...sp } : sp;
        })
      : healthyNodes.length > 0
      ? healthyNodes
      : nodes;

  const topology: "linear" | "sandwich" =
    cluster?.topology === "sandwich" || cluster?.sandwich_privacy?.enabled
      ? "sandwich"
      : "linear";

  return {
    nodes,
    shardPlan,
    healthyNodes,
    activeNodeCount,
    totalRegisteredNodes: nodes.length,
    isMultiNode: activeNodeCount >= 2,
    pooledMemoryGb,
    totalRamGb,
    effectiveMemoryGb,
    memoryMultiplier,
    unlockedModelClass,
    recommendedClusterModel,
    totalLayers,
    loadedModel,
    joinCommand: cluster?.join_command || "morel shard --port 7476",
    topology,
    sandwichPrivacy: cluster?.sandwich_privacy ?? null,
    spotCheck: cluster?.spot_check ?? null,
  };
}

export interface StatusPayload {
  version: string;
  home_dir: string;
  hardware: HardwareProfile;
  hardware_tiers: HardwareTier[];
  engine: {
    backend: string;
    loaded: boolean;
    active_model_path: string;
    active_model_name: string;
    active_adapter: AdapterRecord | null;
    dream_paused: boolean;
    last_metrics: Record<string, any>;
  };
  models: DiscoveredModel[];
  recommended_models?: CatalogModel[];
  counts: Record<string, number>;
  settings: Record<string, any>;
  dream_running: boolean;
  openai_endpoint?: string;
  morning_briefing?: MorningBriefing;
  cluster?: ClusterPayload | null;
  remote: {
    enabled: boolean;
    lan_url: string | null;
    tailscale_url: string | null;
    local_url: string;
  };
}

export interface ProactiveCard {
  id: string;
  kind: string;
  priority: "high" | "medium" | "low";
  title: string;
  body: string;
  source_ref: string;
  action_prompt: string;
  action_label: string;
  created_at: number;
}

export interface HomePayload {
  cards: ProactiveCard[];
  counts?: Record<string, number>;
  recent_dream?: DreamRun | null;
  active_adapter?: AdapterRecord | null;
  briefing?: MorningBriefing | null;
  suggested_sources?: SuggestedSource[];
}

export interface ToolExecution {
  app_id: string;
  name: string;
  status: "ok" | "blocked_airgap" | "error";
  summary: string;
  output: Record<string, any>;
  source?: string;
  step?: number;
  tool?: string;
  query?: string;
  args?: Record<string, any>;
}

export interface AgentStepEvent {
  step: number;
  max_steps?: number;
  thought?: string;
  reasoning?: string;
  action?: string;
  tool_call?: {
    app?: string;
    app_id?: string;
    tool?: string;
    name?: string;
    query?: string;
    args?: Record<string, any>;
    status?: string;
    summary?: string;
    output?: Record<string, any>;
  } | null;
  execution?: ToolExecution | null;
  tool_execution?: ToolExecution | null;
  tool_result?: any;
  observation?: any;
  citations?: Citation[];
  status?: string;
  summary?: string;
}

export interface Citation {
  kind: string;
  title: string;
  path: string;
  score: number;
  snippet: string;
}

export interface ChatMessage {
  id: string;
  thread_id: string;
  role: "user" | "assistant";
  content: string;
  tool_calls: ToolExecution[];
  citations: Citation[];
  metrics: Record<string, any>;
  agent_steps?: AgentStepEvent[];
  context_evidence?: string;
  created_at: number;
}

export interface CompareResult {
  prompt?: string;
  adapter_name?: string | null;
  base: {
    text: string;
    metrics: Record<string, any>;
  };
  adapted: {
    text: string;
    metrics: Record<string, any>;
  };
}

export interface ThreadSummary {
  id: string;
  title: string;
  message_count: number;
  created_at: number;
  updated_at: number;
}

export interface MapNode {
  id: string;
  name: string;
  kind: string;
  summary: string;
  source_ref: string;
  weight: number;
  first_seen: number;
  last_seen: number;
}

export interface MapEdge {
  id: string;
  src_id: string;
  dst_id: string;
  relation: string;
  weight: number;
}

export interface NodeNeighborhood {
  found?: boolean;
  entity?: MapNode;
  node?: MapNode;
  edges?: MapEdge[];
  neighbors?: (MapNode & { relation?: string; direction?: string })[];
  file_preview?:
    | {
        path?: string;
        title?: string;
        ext?: string;
        size_bytes?: number;
        mtime?: number;
        snippet?: string;
        truncated?: boolean;
      }
    | string
    | null;
  preview?: string | null;
  source_ref?: string;
}

export interface SourceRecord {
  id: string;
  kind: string;
  name: string;
  path: string;
  enabled: number;
  doc_count: number;
  last_scanned_at: number | null;
}

export interface AppDescriptor {
  id: string;
  name: string;
  description: string;
  category: string;
  requires_network: boolean;
  enabled: boolean;
  blocked_by_airgap: boolean;
  source: string;
  keywords: string[];
  tool_count?: number;
  tools?: Array<{ name: string; description?: string }>;
}

export interface MCPServerRecord {
  name: string;
  command: string;
  args: string[];
  env?: Record<string, string>;
  requires_network: boolean | number;
  enabled?: boolean | number;
  status?: string;
  tool_count?: number;
  tools?: Array<{ name: string; description?: string }>;
  error?: string | null;
  created_at?: number;
}

export interface DreamExample {
  id: string;
  source: string;
  user_prompt: string;
  assistant_response: string;
  system_note: string;
  context_text?: string;
  included: number;
  trained_in_run_id?: string | null;
  created_at: number;
}

export interface PreferencePair {
  id: string;
  prompt: string;
  chosen: string;
  rejected: string;
  context_text?: string;
  source: string;
  included: number | boolean;
  trained_in_run_id?: string | null;
  created_at: number;
}

export interface ConsolidationMetrics {
  mode?: string;
  zero_ctx_nll_before?: number | null;
  zero_ctx_nll_after?: number | null;
  zero_ctx_nll_delta?: number | null;
  nll_reduction_pct?: number | null;
  context_tokens_compressed?: number | null;
  kl_distill_items?: number | null;
  sft_anchor_items?: number | null;
  replay_anchor_items?: number | null;
  orpo_pairs_count?: number | null;
  orpo_margin_before?: number | null;
  orpo_margin_after?: number | null;
  orpo_margin_gain?: number | null;
  orpo_win_rate_before?: number | null;
  orpo_win_rate_after?: number | null;
  top_k?: number | null;
  temperature?: number | null;
  kl_beta?: number | null;
  orpo_weight?: number | null;
}

export interface LossPoint {
  step: number;
  train_loss: number | null;
  ce_loss?: number | null;
  kl_loss?: number | null;
  orpo_loss?: number | null;
  val_loss: number | null;
  it_sec?: number | null;
  tok_sec?: number | null;
  peak_mem_gb?: number | null;
}

export interface ProbeResult {
  prompt: string;
  expected?: string;
  before_answer: string;
  after_answer: string;
}

export interface DreamRun {
  id: string;
  status: "running" | "completed" | "failed";
  backend: string;
  base_model: string;
  parent_adapter_id: string | null;
  adapter_id: string | null;
  adapter_path: string | null;
  trigger_mode: string;
  example_count: number;
  valid_count: number;
  iters_target: number;
  iters_completed: number;
  initial_val_loss: number | null;
  final_val_loss: number | null;
  final_train_loss: number | null;
  peak_memory_gb: number | null;
  loss_history: LossPoint[];
  consolidation_metrics?: ConsolidationMetrics | null;
  probe_results?: ProbeResult[];
  pii_redacted?: number;
  pii_redacted_count?: number;
  log_tail: string;
  verdict: string;
  started_at: number;
  finished_at: number | null;
}

export interface DreamStatusPayload {
  running: boolean;
  backend: string;
  consolidation_mode?: string;
  on_ac_power: boolean;
  battery_percent: number | null;
  undreamed_turns: number;
  examples: DreamExample[];
  preferences?: PreferencePair[];
  runs: DreamRun[];
  adapters: AdapterRecord[];
  active_adapter: AdapterRecord | null;
  schedule: {
    enabled: boolean;
    hour_local: number;
    require_ac_power: boolean;
    iters: number;
    learning_rate: number;
  };
}

export interface NetworkAuditEvent {
  id: string;
  target: string;
  app_id: string;
  allowed: number;
  reason: string;
  created_at: number;
}

export function getToken(): string {
  const urlToken = new URLSearchParams(window.location.search).get("token");
  if (urlToken) {
    localStorage.setItem("morel_pairing_token", urlToken);
    return urlToken;
  }
  return localStorage.getItem("morel_pairing_token") || "";
}

export function withAuthQuery(path: string): string {
  const tok = getToken();
  if (!tok) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}token=${encodeURIComponent(tok)}`;
}

function authHeaders(): HeadersInit {
  const tok = getToken();
  return tok ? { "X-Morel-Token": tok } : {};
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(path, { headers: authHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function apiPut<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "PUT",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function apiDelete<T>(path: string): Promise<T> {
  const res = await fetch(path, { method: "DELETE", headers: authHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function apiUpload<T>(path: string, formData: FormData): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: authHeaders(),
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function apiDownload(path: string, fallbackFilename: string): Promise<void> {
  const res = await fetch(path, { headers: authHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  const blob = await res.blob();
  const disp = res.headers.get("content-disposition") || "";
  const match = /filename="?([^";]+)"?/i.exec(disp);
  const filename = match?.[1] || fallbackFilename;
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function streamPost(
  path: string,
  body: unknown,
  onEvent: (ev: Record<string, any>) => void
): Promise<void> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const data = await res.json();
    onEvent({ type: "json", ...data });
    return;
  }
  if (!res.body) return;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop() || "";
    for (const part of parts) {
      for (const line of part.split("\n")) {
        if (line.startsWith("data:")) {
          try {
            onEvent(JSON.parse(line.slice(5).trim()));
          } catch {
            // ignore malformed frame
          }
        }
      }
    }
  }
}

export function formatRelativeTime(ts: number | null | undefined): string {
  if (!ts) return "never";
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}
