import { useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  GitCompareArrows,
  Layers,
  Loader2,
  MessageSquarePlus,
  Mic,
  MicOff,
  Moon,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import {
  apiGet,
  apiPost,
  formatRelativeTime,
  streamPost,
  type AgentStepEvent,
  type AppDescriptor,
  type ChatMessage,
  type Citation,
  type CompareResult,
  type StatusPayload,
  type ThreadSummary,
  type ToolExecution,
} from "../api";
import { Markdown } from "../components/Markdown";

interface Props {
  status: StatusPayload;
  pendingPrompt: string | null;
  onConsumePendingPrompt: () => void;
  onStatusRefresh: () => void;
}

type SpeechRecognitionCtor = new () => {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start: () => void;
  stop: () => void;
  onresult: ((ev: any) => void) | null;
  onerror: ((ev: any) => void) | null;
  onend: (() => void) | null;
};

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as any;
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

interface TeachModalState {
  userPrompt: string;
  originalResp: string;
  assistantResp: string;
  contextText: string;
  trainOrpo: boolean;
  orpoTouchedManually: boolean;
  saveDreamMemory: boolean;
  msgId: string;
}

function extractSerializedContext(msg: ChatMessage): string {
  if (typeof msg.context_evidence === "string" && msg.context_evidence.trim()) {
    return msg.context_evidence.trim();
  }
  if (
    typeof msg.metrics?.context_evidence === "string" &&
    msg.metrics.context_evidence.trim()
  ) {
    return msg.metrics.context_evidence.trim();
  }
  const chunks: string[] = [];
  if (Array.isArray(msg.citations)) {
    for (const c of msg.citations) {
      if (c.snippet || c.title) {
        chunks.push(
          `[Source: ${c.title}${c.path ? ` (${c.path})` : ""}]\n${(c.snippet || "").trim()}`
        );
      }
    }
  }
  if (Array.isArray(msg.tool_calls)) {
    for (const tc of msg.tool_calls) {
      const payload =
        tc.output && Object.keys(tc.output).length > 0
          ? JSON.stringify(tc.output).slice(0, 900)
          : tc.summary;
      chunks.push(`[Tool: ${tc.name} (${tc.status})]\n${payload}`);
    }
  }
  return chunks.join("\n\n").slice(0, 2600).trim();
}

export function ConvoView({
  status,
  pendingPrompt,
  onConsumePendingPrompt,
  onStatusRefresh,
}: Props) {
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string>("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [apps, setApps] = useState<AppDescriptor[]>([]);
  const [selectedApps, setSelectedApps] = useState<string[]>([]);
  const [input, setInput] = useState("");
  const [useAdapter, setUseAdapter] = useState(true);
  const [agenticMode, setAgenticMode] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [streamText, setStreamText] = useState("");
  const [streamTools, setStreamTools] = useState<ToolExecution[]>([]);
  const [streamAgentSteps, setStreamAgentSteps] = useState<AgentStepEvent[]>([]);
  const [streamCitations, setStreamCitations] = useState<Citation[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [expandedTraces, setExpandedTraces] = useState<Record<string, boolean>>({});
  const [copiedTool, setCopiedTool] = useState<string | null>(null);
  const [taughtLabels, setTaughtLabels] = useState<Record<string, string>>({});
  const [teachSaving, setTeachSaving] = useState(false);
  const [teachModal, setTeachModal] = useState<TeachModalState | null>(null);

  // Voice Input state
  const speechCtor = useMemo(() => getSpeechRecognitionCtor(), []);
  const recognitionRef = useRef<InstanceType<SpeechRecognitionCtor> | null>(null);
  const [listening, setListening] = useState(false);

  // Base vs Personal LoRA side-by-side compare state
  const [comparing, setComparing] = useState(false);
  const [comparePrompt, setComparePrompt] = useState<string | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResult | null>(null);

  const bottomRef = useRef<HTMLDivElement>(null);

  const activeAdapter = status.engine.active_adapter;
  const mcpAppIds = useMemo(() => {
    const s = new Set<string>();
    for (const a of apps) {
      if ((a.source || "").toLowerCase() === "mcp") s.add(a.id);
    }
    return s;
  }, [apps]);

  function isMcpTool(tc: ToolExecution): boolean {
    return (
      (tc.source || "").toLowerCase() === "mcp" ||
      (tc.app_id || "").toLowerCase().startsWith("mcp") ||
      mcpAppIds.has(tc.app_id)
    );
  }

  async function loadConvo(tid?: string) {
    const data = await apiGet<{
      threads: ThreadSummary[];
      active_thread: ThreadSummary;
      messages: ChatMessage[];
    }>(tid ? `/api/convo?thread_id=${encodeURIComponent(tid)}` : "/api/convo");
    setThreads(data.threads);
    setActiveThreadId(data.active_thread.id);
    setMessages(data.messages);
  }

  useEffect(() => {
    loadConvo();
    apiGet<{ apps: AppDescriptor[] }>("/api/apps")
      .then((r) => setApps(r.apps || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamText, streamAgentSteps, compareResult, comparing]);

  useEffect(() => {
    return () => {
      try {
        recognitionRef.current?.stop();
      } catch {
        // ignore
      }
    };
  }, []);

  useEffect(() => {
    if (!teachModal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setTeachModal(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [teachModal]);

  useEffect(() => {
    if (pendingPrompt && activeThreadId && !streaming) {
      const p = pendingPrompt;
      onConsumePendingPrompt();
      sendMessage(p);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingPrompt, activeThreadId]);

  async function createThread() {
    const res = await apiPost<{ thread: ThreadSummary; threads: ThreadSummary[] }>("/api/convo/new");
    setThreads(res.threads);
    setActiveThreadId(res.thread.id);
    setMessages([]);
    setCompareResult(null);
    setComparePrompt(null);
  }

  function toggleVoice() {
    if (!speechCtor) return;
    if (listening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // ignore
      }
      setListening(false);
      return;
    }
    try {
      const rec = new speechCtor();
      rec.continuous = false;
      rec.interimResults = false;
      rec.lang = navigator.language || "en-US";
      rec.onresult = (ev: any) => {
        const transcript = Array.from(ev.results || [])
          .map((r: any) => r[0]?.transcript || "")
          .join(" ")
          .trim();
        if (transcript) {
          setInput((prev) => (prev.trim() ? `${prev.trim()} ${transcript}` : transcript));
        }
      };
      rec.onerror = () => {
        setListening(false);
      };
      rec.onend = () => {
        setListening(false);
      };
      recognitionRef.current = rec;
      rec.start();
      setListening(true);
    } catch {
      setListening(false);
    }
  }

  async function sendMessage(overrideText?: string) {
    const text = (overrideText ?? input).trim();
    if (!text || streaming) return;
    if (listening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // ignore
      }
      setListening(false);
    }
    setError(null);
    if (!overrideText) setInput("");
    setStreaming(true);
    setStreamText("");
    setStreamTools([]);
    setStreamAgentSteps([]);
    setStreamCitations([]);

    const tempUser: ChatMessage = {
      id: `tmp_${Date.now()}`,
      thread_id: activeThreadId,
      role: "user",
      content: text,
      tool_calls: [],
      citations: [],
      metrics: {},
      created_at: Date.now() / 1000,
    };
    setMessages((prev) => [...prev, tempUser]);

    let acc = "";
    const collectedSteps: AgentStepEvent[] = [];
    try {
      await streamPost(
        "/api/chat/stream",
        {
          message: text,
          thread_id: activeThreadId || undefined,
          explicit_apps: selectedApps,
          use_adapter: activeAdapter ? useAdapter : false,
          agentic: agenticMode,
        },
        (ev) => {
          if (ev.type === "meta") {
            setStreamTools(ev.tool_calls || []);
            setStreamCitations(ev.citations || []);
            if (ev.user_message) {
              setMessages((prev) => prev.map((m) => (m.id === tempUser.id ? ev.user_message : m)));
            }
          } else if (ev.type === "agent_step") {
            const stepEv: AgentStepEvent = {
              step: typeof ev.step === "number" ? ev.step : collectedSteps.length + 1,
              max_steps: ev.max_steps,
              thought: ev.thought || ev.reasoning || "",
              tool_call: ev.tool_call || null,
              execution: ev.execution || ev.tool_execution || null,
              tool_result: ev.tool_result ?? ev.observation ?? null,
              citations: ev.citations || [],
              status: ev.status || ev.execution?.status,
              summary: ev.summary || ev.execution?.summary,
            };
            collectedSteps.push(stepEv);
            setStreamAgentSteps([...collectedSteps]);
            if (Array.isArray(ev.citations) && ev.citations.length > 0) {
              setStreamCitations((prev) => {
                const seen = new Set(prev.map((c) => `${c.path}|${c.title}`));
                const merged = [...prev];
                for (const c of ev.citations) {
                  const k = `${c.path}|${c.title}`;
                  if (!seen.has(k)) {
                    seen.add(k);
                    merged.push(c);
                  }
                }
                return merged;
              });
            }
          } else if (ev.type === "token") {
            acc += ev.text || "";
            setStreamText(acc);
          } else if (ev.type === "done") {
            if (ev.message) {
              const hydratedMsg: ChatMessage = {
                ...ev.message,
                agent_steps:
                  Array.isArray(ev.message.agent_steps) && ev.message.agent_steps.length > 0
                    ? ev.message.agent_steps
                    : Array.isArray(ev.agent_steps) && ev.agent_steps.length > 0
                    ? ev.agent_steps
                    : collectedSteps.length > 0
                    ? [...collectedSteps]
                    : undefined,
              };
              setMessages((prev) => [...prev, hydratedMsg]);
            }
            setStreamText("");
            setStreamTools([]);
            setStreamAgentSteps([]);
            setStreamCitations([]);
            onStatusRefresh();
          } else if (ev.type === "error") {
            setError(ev.error || "Inference error");
          }
        }
      );
    } catch (e: any) {
      setError(e.message || "Streaming failed");
    } finally {
      setStreaming(false);
    }
  }

  async function runCompare(explicitPrompt?: string) {
    const lastUserMsg = [...messages].reverse().find((m) => m.role === "user")?.content || "";
    const prompt = (explicitPrompt ?? input.trim()) || lastUserMsg;
    if (!prompt || comparing || streaming) return;
    setError(null);
    setComparing(true);
    setComparePrompt(prompt);
    setCompareResult(null);
    if (!explicitPrompt && input.trim()) setInput("");

    try {
      const res = await apiPost<CompareResult>("/api/chat/compare", {
        message: prompt,
        thread_id: activeThreadId || undefined,
      });
      setCompareResult({ ...res, prompt });
      onStatusRefresh();
    } catch (e: any) {
      setError(e.message || "Base vs. LoRA comparison failed");
      setComparePrompt(null);
    } finally {
      setComparing(false);
    }
  }

  async function saveTeach() {
    if (!teachModal || teachSaving) return;
    const promptText = teachModal.userPrompt.trim();
    const chosenText = teachModal.assistantResp.trim();
    const rejectedText = teachModal.originalResp.trim();
    const ctxText = teachModal.contextText.trim();
    if (!promptText || !chosenText) return;

    const isEdited = rejectedText.length > 0 && chosenText !== rejectedText;
    const doOrpo = teachModal.trainOrpo && isEdited;
    const doMemory = teachModal.saveDreamMemory || !doOrpo;

    setTeachSaving(true);
    setError(null);
    try {
      if (doOrpo) {
        await apiPost("/api/dream/preferences", {
          prompt: promptText,
          chosen: chosenText,
          rejected: rejectedText,
          context_text: ctxText || undefined,
          source: "convo-edit",
        });
      }
      if (doMemory) {
        await apiPost("/api/dream/examples", {
          user_prompt: promptText,
          assistant_response: chosenText,
          context_text: ctxText || undefined,
          source: doOrpo ? "convo-orpo-correction" : "convo-correction",
          system_note:
            "Explicitly curated by user from Convo for nightly KL Context-to-Weights + ORPO Dream.",
        });
      }
      const badgeLabel =
        doOrpo && doMemory
          ? "ORPO + KL Queued"
          : doOrpo
          ? "ORPO Pair Queued"
          : "Queued for Dream";
      setTaughtLabels((prev) => ({ ...prev, [teachModal.msgId]: badgeLabel }));
      setTeachModal(null);
      onStatusRefresh();
    } catch (e: any) {
      setError(e.message || "Failed to queue Dream memory / ORPO preference");
    } finally {
      setTeachSaving(false);
    }
  }

  function openTeachFor(idx: number, msg: ChatMessage) {
    let userPrompt = "Remember this personal workflow instruction:";
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i].role === "user") {
        userPrompt = messages[i].content;
        break;
      }
    }
    setTeachModal({
      userPrompt,
      originalResp: msg.content,
      assistantResp: msg.content,
      contextText: extractSerializedContext(msg),
      trainOrpo: false,
      orpoTouchedManually: false,
      saveDreamMemory: true,
      msgId: msg.id,
    });
  }

  function findPrecedingUserPrompt(idx: number): string {
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i].role === "user") return messages[i].content;
    }
    return "";
  }

  function toggleExplicitApp(id: string) {
    setSelectedApps((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }

  function copyToolOutput(key: string, output: unknown) {
    navigator.clipboard.writeText(JSON.stringify(output, null, 2)).catch(() => {});
    setCopiedTool(key);
    setTimeout(() => setCopiedTool(null), 1500);
  }

  const lastUserPromptExists = messages.some((m) => m.role === "user");

  return (
    <div className="mx-auto flex h-[calc(100vh-52px)] max-w-7xl flex-col lg:flex-row">
      {/* Thread Sidebar */}
      <aside className="hidden w-60 shrink-0 flex-col border-r border-zinc-800 bg-[#0B0C10] lg:flex">
        <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-3">
          <span className="font-mono text-[11px] uppercase tracking-widest text-zinc-400">
            Streams
          </span>
          <button
            onClick={createThread}
            className="flex items-center gap-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-1 font-mono text-[11px] text-[#45F3FF] transition hover:border-[#45F3FF]/60"
          >
            <MessageSquarePlus className="h-3 w-3" />
            New
          </button>
        </div>
        <div className="flex-1 space-y-1 overflow-y-auto p-2">
          {threads.map((t) => (
            <button
              key={t.id}
              onClick={() => loadConvo(t.id)}
              className={`w-full rounded-[2px] border px-3 py-2 text-left transition ${
                t.id === activeThreadId
                  ? "border-[#45F3FF]/50 bg-[#45F3FF]/10 text-zinc-100"
                  : "border-transparent bg-transparent text-zinc-400 hover:border-zinc-800 hover:text-zinc-200"
              }`}
            >
              <div className="truncate text-xs font-medium">{t.title}</div>
              <div className="mt-0.5 flex items-center justify-between font-mono text-[10px] text-zinc-500">
                <span>{t.message_count} msgs</span>
                <span>{formatRelativeTime(t.updated_at)}</span>
              </div>
            </button>
          ))}
        </div>
        <div className="border-t border-zinc-800 p-3 font-mono text-[10px] text-zinc-500">
          <div className="truncate">Model: {status.engine.active_model_name}</div>
          <div className="mt-0.5 truncate text-[#FFC857]">
            {activeAdapter
              ? useAdapter
                ? `LoRA: ${activeAdapter.name}`
                : `Bypassed (${activeAdapter.name})`
              : "LoRA: Base weights"}
          </div>
        </div>
      </aside>

      {/* Main Conversation Stream */}
      <div className="flex flex-1 flex-col overflow-hidden">
        <div className="flex-1 space-y-5 overflow-y-auto px-4 py-5 sm:px-6">
          {messages.length === 0 && !streaming && !comparing && !compareResult && (
            <div className="mx-auto mt-12 max-w-xl rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-6 text-center">
              <div className="font-mono text-[11px] uppercase tracking-widest text-[#45F3FF]">
                Continuous Local Convo
              </div>
              <h2 className="mt-2 font-display text-xl font-semibold text-zinc-100">
                Zero cloud hops. Automatic local App &amp; MCP routing.
              </h2>
              <p className="mt-2 text-xs leading-relaxed text-zinc-400">
                Everything you talk about stays in{" "}
                <code className="text-zinc-300">~/.morel/morel.db</code>. Click{" "}
                <span className="text-[#FFC857]">Teach Morel</span> on any turn to refine how
                tonight&apos;s on-device LoRA Dream shapes your model&apos;s weights.
              </p>
              <div className="mt-4 flex flex-wrap justify-center gap-2">
                {[
                  "Check my hardware specs and active LoRA status",
                  "Remember that I prefer concise bullet points with exact numbers",
                  "Search my World Map for active projects",
                ].map((sample) => (
                  <button
                    key={sample}
                    onClick={() => sendMessage(sample)}
                    className="rounded-[2px] border border-zinc-800 bg-[#050505] px-3 py-1.5 text-left font-mono text-[11px] text-zinc-300 transition hover:border-[#45F3FF]/60 hover:text-white"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => {
            const msgSteps: AgentStepEvent[] =
              msg.role === "assistant"
                ? (Array.isArray(msg.agent_steps) && msg.agent_steps.length > 0
                    ? msg.agent_steps
                    : Array.isArray(msg.metrics?.agent_steps) && msg.metrics.agent_steps.length > 0
                    ? msg.metrics.agent_steps
                    : [])
                : [];
            const traceOpen = Boolean(expandedTraces[msg.id]);
            const stepExecSummaries = new Set(
              msgSteps
                .map((s) => {
                  const ex = s.execution || s.tool_execution;
                  return ex ? `${ex.app_id}|${ex.summary}` : "";
                })
                .filter(Boolean)
            );
            const extraToolCalls =
              msg.role === "assistant" && Array.isArray(msg.tool_calls)
                ? msgSteps.length > 0
                  ? msg.tool_calls.filter(
                      (tc) => !stepExecSummaries.has(`${tc.app_id}|${tc.summary}`)
                    )
                  : msg.tool_calls
                : [];

            return (
            <div
              key={msg.id}
              className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
            >
              <div
                className={`min-w-0 max-w-3xl rounded-[2px] border px-4 py-3 ${
                  msg.role === "user"
                    ? "border-[#45F3FF]/35 bg-[#45F3FF]/[0.06] text-zinc-100"
                    : "w-full border-zinc-800 bg-[#0B0C10] text-zinc-100"
                }`}
              >
                {/* Collapsible Multi-Step ReAct Autonomous Reasoning & Tool Chain */}
                {msg.role === "assistant" && msgSteps.length > 0 && (
                  <div className="mb-3 rounded-[2px] border border-[#45F3FF]/35 bg-[#050505]">
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedTraces((p) => ({ ...p, [msg.id]: !p[msg.id] }))
                      }
                      className="flex w-full flex-wrap items-center justify-between gap-2 px-3 py-2 text-left font-mono text-[11px] transition hover:bg-zinc-900/50"
                    >
                      <span className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <Sparkles className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
                        <span className="font-semibold uppercase tracking-wider text-[#45F3FF]">
                          Autonomous Reasoning &amp; Tool Chain
                        </span>
                        <span className="text-zinc-600">·</span>
                        <span className="flex flex-wrap items-center gap-1 text-[10px] text-zinc-300 tabular-nums">
                          {msgSteps.map((s, si) => {
                            const ex = s.execution || s.tool_execution;
                            const appLabel =
                              ex?.name ||
                              s.tool_call?.tool ||
                              s.tool_call?.app ||
                              s.tool_call?.app_id ||
                              `Step ${s.step || si + 1}`;
                            return (
                              <span key={si} className="inline-flex items-center gap-1">
                                <span className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-1.5 py-0.2 text-zinc-300">
                                  Step {s.step || si + 1}: {appLabel}
                                </span>
                                <span className="text-zinc-600">→</span>
                              </span>
                            );
                          })}
                          <span className="rounded-[2px] border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.2 text-emerald-400">
                            Final Answer
                          </span>
                        </span>
                      </span>
                      <span className="flex shrink-0 items-center gap-1.5 text-[10px] text-zinc-400">
                        <span>{msgSteps.length} {msgSteps.length === 1 ? "step" : "steps"}</span>
                        {traceOpen ? (
                          <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5 text-zinc-400" />
                        )}
                      </span>
                    </button>

                    {traceOpen && (
                      <div className="divide-y divide-zinc-800 border-t border-zinc-800">
                        {msgSteps.map((s, si) => {
                          const ex = s.execution || s.tool_execution;
                          const tc = s.tool_call;
                          const stepKey = `${msg.id}-step-${si}`;
                          const payload = ex?.output ?? s.tool_result ?? tc?.args ?? null;
                          const statusStr = (ex?.status || s.status || "ok").toLowerCase();
                          const toolTitle =
                            ex?.name ||
                            (tc?.tool ? `${tc.app || tc.app_id || "mcp"}.${tc.tool}` : null) ||
                            tc?.app ||
                            tc?.app_id ||
                            "Tool Action";
                          const queryLabel =
                            tc?.query ||
                            ex?.summary ||
                            s.summary ||
                            (tc?.args ? JSON.stringify(tc.args) : "");

                          return (
                            <div key={stepKey} className="space-y-1.5 p-3 font-mono text-[11px]">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex items-center gap-2">
                                  <span className="rounded-[2px] border border-[#45F3FF]/45 bg-[#45F3FF]/10 px-1.5 py-0.2 text-[10px] font-semibold uppercase text-[#45F3FF] tabular-nums">
                                    Step {s.step || si + 1}
                                  </span>
                                  <span className="font-medium text-zinc-200">{toolTitle}</span>
                                </div>
                                <div className="flex items-center gap-2">
                                  <span
                                    className={`rounded-[2px] border px-1.5 py-0.2 text-[9px] uppercase ${
                                      statusStr === "ok"
                                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                                        : "border-[#FF5E5B]/40 bg-[#FF5E5B]/10 text-[#FF5E5B]"
                                    }`}
                                  >
                                    {statusStr === "blocked_airgap" ? "AIR-GAP BLOCKED" : statusStr}
                                  </span>
                                  {payload && (
                                    <button
                                      type="button"
                                      onClick={() => copyToolOutput(stepKey, payload)}
                                      className="flex items-center gap-1 text-[10px] text-zinc-400 hover:text-[#45F3FF]"
                                    >
                                      {copiedTool === stepKey ? (
                                        <Check className="h-3 w-3 text-emerald-400" />
                                      ) : (
                                        <Copy className="h-3 w-3" />
                                      )}
                                      {copiedTool === stepKey ? "Copied" : "Copy"}
                                    </button>
                                  )}
                                </div>
                              </div>

                              {(s.thought || s.reasoning) && (
                                <div className="text-xs leading-relaxed text-zinc-400">
                                  <span className="text-zinc-500">Thought: </span>
                                  {s.thought || s.reasoning}
                                </div>
                              )}

                              {queryLabel && (
                                <div className="truncate text-[10px] text-zinc-500">
                                  Input/Summary: <span className="text-zinc-300">{queryLabel}</span>
                                </div>
                              )}

                              {payload && (
                                <pre className="max-h-40 overflow-auto rounded-[2px] border border-zinc-800 bg-[#0B0C10] p-2 text-[10px] text-zinc-400">
                                  {typeof payload === "string"
                                    ? payload
                                    : JSON.stringify(payload, null, 2)}
                                </pre>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}

                {/* Executed Apps & MCP Tools (pre-grounding or non-stepped calls) */}
                {msg.role === "assistant" && extraToolCalls.length > 0 && (
                  <div className="mb-3 space-y-1.5 border-b border-zinc-800/80 pb-2.5">
                    {extraToolCalls.map((tc, tIdx) => {
                      const key = `${msg.id}-${tIdx}`;
                      const open = Boolean(expandedTools[key]);
                      const isMcp = isMcpTool(tc);
                      return (
                        <div
                          key={key}
                          className="rounded-[2px] border border-zinc-800 bg-[#050505]"
                        >
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedTools((p) => ({ ...p, [key]: !p[key] }))
                            }
                            className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left font-mono text-[11px] transition hover:bg-zinc-900/40"
                          >
                            <span className="flex min-w-0 items-center gap-2">
                              {tc.status === "blocked_airgap" ? (
                                <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-[#FF5E5B]" />
                              ) : tc.status === "error" ? (
                                <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-[#FF5E5B]" />
                              ) : (
                                <Wrench className="h-3.5 w-3.5 shrink-0 text-[#45F3FF]" />
                              )}
                              {isMcp && (
                                <span className="shrink-0 rounded-[2px] border border-[#45F3FF]/50 bg-[#45F3FF]/10 px-1 py-0.2 text-[9px] font-semibold uppercase text-[#45F3FF]">
                                  MCP
                                </span>
                              )}
                              <span className="shrink-0 font-medium text-zinc-200">{tc.name}</span>
                              <span className="truncate text-zinc-500">· {tc.summary}</span>
                            </span>
                            <span className="flex shrink-0 items-center gap-2">
                              <span
                                className={`rounded-[2px] border px-1 py-0.2 text-[9px] uppercase ${
                                  tc.status === "ok"
                                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                                    : "border-[#FF5E5B]/40 bg-[#FF5E5B]/10 text-[#FF5E5B]"
                                }`}
                              >
                                {tc.status === "blocked_airgap"
                                  ? "AIR-GAP BLOCKED"
                                  : tc.status}
                              </span>
                              {open ? (
                                <ChevronDown className="h-3.5 w-3.5 text-zinc-500" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5 text-zinc-500" />
                              )}
                            </span>
                          </button>
                          {open && (
                            <div className="border-t border-zinc-800">
                              <div className="flex items-center justify-between border-b border-zinc-900 bg-[#0B0C10] px-2.5 py-1 font-mono text-[9px] uppercase text-zinc-500">
                                <span>Tool Payload ({tc.app_id})</span>
                                <button
                                  type="button"
                                  onClick={() => copyToolOutput(key, tc.output)}
                                  className="flex items-center gap-1 text-zinc-400 hover:text-[#45F3FF]"
                                >
                                  {copiedTool === key ? (
                                    <Check className="h-3 w-3 text-emerald-400" />
                                  ) : (
                                    <Copy className="h-3 w-3" />
                                  )}
                                  {copiedTool === key ? "Copied" : "Copy JSON"}
                                </button>
                              </div>
                              <pre className="max-h-52 overflow-auto p-2.5 font-mono text-[11px] text-zinc-400">
                                {JSON.stringify(tc.output, null, 2)}
                              </pre>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}

                {msg.role === "assistant" ? (
                  <Markdown content={msg.content} />
                ) : (
                  <div className="whitespace-pre-wrap text-sm leading-relaxed">{msg.content}</div>
                )}

                {/* Grounded Citations */}
                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5 border-t border-zinc-800/70 pt-2.5">
                    {msg.citations.slice(0, 5).map((c, ci) => (
                      <span
                        key={ci}
                        title={c.path}
                        className="inline-flex items-center gap-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-0.5 font-mono text-[10px] text-zinc-400"
                      >
                        <BookOpen className="h-3 w-3 text-[#45F3FF]" />
                        {c.title}
                      </span>
                    ))}
                  </div>
                )}

                {/* Assistant Telemetry + Compare + Teach Morel */}
                {msg.role === "assistant" && (
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/70 pt-2 font-mono text-[10px] text-zinc-500">
                    <div className="flex flex-wrap items-center gap-2.5 tabular-nums">
                      {msg.metrics?.decode_tps ? (
                        <>
                          <span className="flex items-center gap-1 text-zinc-300">
                            <Cpu className="h-3 w-3 text-[#45F3FF]" />
                            {msg.metrics.decode_tps} tok/s
                          </span>
                          <span>prefill {msg.metrics.prefill_tps} tok/s</span>
                          <span>{msg.metrics.peak_memory_gb} GB</span>
                          <span
                            className={
                              msg.metrics.adapter_active ? "text-[#FFC857]" : "text-zinc-500"
                            }
                          >
                            {msg.metrics.adapter_active ? "LoRA ACTIVE" : "BASE"}
                          </span>
                          {(msg.metrics.backend === "mlx-cluster" ||
                            (typeof msg.metrics.world_size === "number" &&
                              msg.metrics.world_size >= 2)) && (
                            <span className="inline-flex items-center gap-1 rounded-[2px] border border-[#45F3FF]/45 bg-[#45F3FF]/10 px-1.5 py-0.2 text-[9px] uppercase text-[#45F3FF]">
                              <Layers className="h-2.5 w-2.5" />
                              CLUSTER · {msg.metrics.world_size || 2} SHARDS
                              {typeof msg.metrics.inter_shard_ms === "number"
                                ? ` (${msg.metrics.inter_shard_ms.toFixed(1)}ms)`
                                : ""}
                            </span>
                          )}
                        </>
                      ) : (
                        <span>{formatRelativeTime(msg.created_at)}</span>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5">
                      {activeAdapter && findPrecedingUserPrompt(idx) && (
                        <button
                          type="button"
                          disabled={comparing || streaming}
                          onClick={() => runCompare(findPrecedingUserPrompt(idx))}
                          title="Compare Frozen Base vs Active Personal LoRA on this prompt"
                          className="flex items-center gap-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-0.5 text-zinc-300 transition hover:border-[#45F3FF]/60 hover:text-[#45F3FF] disabled:opacity-40"
                        >
                          <GitCompareArrows className="h-3 w-3" />
                          Compare
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => openTeachFor(idx, msg)}
                        className={`flex items-center gap-1 rounded-[2px] border px-2 py-0.5 transition ${
                          taughtLabels[msg.id]
                            ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
                            : "border-zinc-800 bg-[#050505] text-[#FFC857] hover:border-[#FFC857]/60"
                        }`}
                      >
                        {taughtLabels[msg.id] ? (
                          <Check className="h-3 w-3" />
                        ) : (
                          <Moon className="h-3 w-3" />
                        )}
                        {taughtLabels[msg.id] || "Teach Morel"}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
            );
          })}

          {/* Live Base vs. Personal LoRA Side-by-Side Comparison Card */}
          {(comparing || compareResult) && (
            <div className="mx-auto max-w-4xl rounded-[2px] border border-[#FFC857]/45 bg-[#0B0C10]">
              <div className="flex items-center justify-between gap-2 border-b border-zinc-800 px-4 py-2.5">
                <div className="flex min-w-0 items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-[#FFC857]">
                  <GitCompareArrows className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">
                    Base vs. Personal LoRA Comparison
                    {compareResult?.adapter_name || activeAdapter?.name
                      ? ` · ${compareResult?.adapter_name || activeAdapter?.name}`
                      : ""}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setCompareResult(null);
                    setComparePrompt(null);
                  }}
                  className="p-0.5 text-zinc-500 hover:text-zinc-200"
                  title="Close comparison"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              {comparePrompt && (
                <div className="border-b border-zinc-800 bg-[#050505] px-4 py-2 font-mono text-[11px] text-zinc-400">
                  <span className="text-zinc-500">PROMPT: </span>
                  <span className="text-zinc-200">{comparePrompt}</span>
                </div>
              )}
              {comparing ? (
                <div className="flex items-center gap-2.5 p-5 font-mono text-xs text-zinc-400">
                  <Loader2 className="h-4 w-4 animate-spin text-[#45F3FF]" />
                  Evaluating Frozen Base weights and Active LoRA adapter side-by-side on local
                  silicon...
                </div>
              ) : (
                compareResult && (
                  <div className="grid divide-y divide-zinc-800 md:grid-cols-2 md:divide-x md:divide-y-0">
                    {/* Frozen Base Column */}
                    <div className="flex min-w-0 flex-col justify-between p-4">
                      <div className="min-w-0">
                        <div className="mb-2 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider">
                          <span className="text-zinc-400">Frozen Base Weights</span>
                          <span className="rounded-[2px] border border-zinc-800 bg-[#050505] px-1.5 py-0.5 text-zinc-500">
                            use_adapter=false
                          </span>
                        </div>
                        <Markdown content={compareResult.base?.text || "(empty response)"} />
                      </div>
                      {compareResult.base?.metrics?.decode_tps && (
                        <div className="mt-3 flex flex-wrap gap-2 border-t border-zinc-800/70 pt-2 font-mono text-[10px] text-zinc-500 tabular-nums">
                          <span>{compareResult.base.metrics.decode_tps} tok/s</span>
                          {compareResult.base.metrics.peak_memory_gb && (
                            <span>{compareResult.base.metrics.peak_memory_gb} GB</span>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Personal LoRA Column */}
                    <div className="flex min-w-0 flex-col justify-between bg-[#FFC857]/[0.025] p-4">
                      <div className="min-w-0">
                        <div className="mb-2 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider">
                          <span className="text-[#FFC857]">
                            Personal LoRA ({compareResult.adapter_name || activeAdapter?.name || "Active"})
                          </span>
                          <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1.5 py-0.5 text-[#FFC857]">
                            use_adapter=true
                          </span>
                        </div>
                        <Markdown content={compareResult.adapted?.text || "(empty response)"} />
                      </div>
                      {compareResult.adapted?.metrics?.decode_tps && (
                        <div className="mt-3 flex flex-wrap gap-2 border-t border-zinc-800/70 pt-2 font-mono text-[10px] text-[#FFC857]/80 tabular-nums">
                          <span>{compareResult.adapted.metrics.decode_tps} tok/s</span>
                          {compareResult.adapted.metrics.peak_memory_gb && (
                            <span>{compareResult.adapted.metrics.peak_memory_gb} GB</span>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )
              )}
            </div>
          )}

          {/* Live Streaming Assistant Bubble */}
          {streaming && (
            <div className="flex flex-col items-start">
              <div className="w-full max-w-3xl rounded-[2px] border border-[#45F3FF]/40 bg-[#0B0C10] px-4 py-3">
                {/* Live ReAct Multi-Step Autonomous Reasoning & Tool Chain */}
                {streamAgentSteps.length > 0 && (
                  <div className="mb-3 rounded-[2px] border border-[#45F3FF]/40 bg-[#050505] p-2.5 font-mono text-[11px]">
                    <div className="flex flex-wrap items-center gap-1.5 text-[10px] uppercase tracking-wider text-[#45F3FF]">
                      <Sparkles className="h-3 w-3 animate-pulse" />
                      <span className="font-semibold">Autonomous Reasoning &amp; Tool Chain</span>
                      <span className="text-zinc-600">·</span>
                      {streamAgentSteps.map((s, si) => (
                        <span key={si} className="inline-flex items-center gap-1 text-zinc-300">
                          <span>Step {s.step || si + 1}</span>
                          <span className="text-zinc-600">→</span>
                        </span>
                      ))}
                      <span className="text-[#FFC857]">
                        {streamText ? "Streaming Final Answer" : "Executing..."}
                      </span>
                    </div>
                    <div className="mt-2 space-y-1.5">
                      {streamAgentSteps.map((s, si) => {
                        const ex = s.execution || s.tool_execution;
                        const tc = s.tool_call;
                        const toolTitle =
                          ex?.name ||
                          (tc?.tool ? `${tc.app || tc.app_id || "mcp"}.${tc.tool}` : null) ||
                          tc?.app ||
                          tc?.app_id ||
                          "Tool";
                        const st = (ex?.status || s.status || "ok").toLowerCase();
                        return (
                          <div
                            key={si}
                            className="rounded-[2px] border border-zinc-800 bg-[#0B0C10] px-2.5 py-1.5"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-zinc-200">
                                <span className="text-[#45F3FF]">Step {s.step || si + 1}:</span>{" "}
                                {toolTitle}
                                {ex?.summary ? (
                                  <span className="text-zinc-500"> · {ex.summary}</span>
                                ) : tc?.query ? (
                                  <span className="text-zinc-500"> · {tc.query}</span>
                                ) : null}
                              </span>
                              <span
                                className={`text-[9px] uppercase ${
                                  st === "ok" ? "text-emerald-400" : "text-[#FF5E5B]"
                                }`}
                              >
                                {st === "blocked_airgap" ? "AIR-GAP BLOCKED" : st}
                              </span>
                            </div>
                            {(s.thought || s.reasoning) && (
                              <div className="mt-0.5 text-[10px] text-zinc-400">
                                {s.thought || s.reasoning}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {streamTools.length > 0 && streamAgentSteps.length === 0 && (
                  <div className="mb-2.5 flex flex-wrap gap-1.5">
                    {streamTools.map((tc, i) => (
                      <span
                        key={i}
                        className="inline-flex items-center gap-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-2 py-0.5 font-mono text-[10px] text-[#45F3FF]"
                      >
                        <Wrench className="h-3 w-3" />
                        {isMcpTool(tc) && (
                          <span className="text-[9px] font-semibold uppercase text-[#FFC857]">
                            [MCP]
                          </span>
                        )}
                        {tc.name}: {tc.summary}
                      </span>
                    ))}
                  </div>
                )}
                {streamCitations.length > 0 && (
                  <div className="mb-2 flex flex-wrap gap-1">
                    {streamCitations.slice(0, 4).map((c, i) => (
                      <span key={i} className="font-mono text-[10px] text-zinc-500">
                        [{c.title}]
                      </span>
                    ))}
                  </div>
                )}
                <div>
                  {streamText ? (
                    <Markdown content={streamText} />
                  ) : (
                    <span className="font-mono text-xs text-zinc-500">
                      Running local Metal/GPU prefill...
                    </span>
                  )}
                  <span className="mt-1 inline-block h-3.5 w-1.5 animate-pulse bg-[#45F3FF]" />
                </div>
              </div>
            </div>
          )}

          {error && (
            <div className="mx-auto max-w-3xl rounded-[2px] border border-[#FF5E5B]/50 bg-[#FF5E5B]/10 px-4 py-2.5 font-mono text-xs text-[#FF5E5B]">
              {error}
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        {/* Composer + App Selector + Base/LoRA Toggle Bar */}
        <div className="border-t border-zinc-800 bg-[#0B0C10] px-4 py-3 sm:px-6">
          <div className="mx-auto max-w-3xl space-y-2">
            {/* App Pills + ReAct Loop Switch + Base/LoRA Mode Switcher */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setAgenticMode((v) => !v)}
                  title="Multi-step Autonomous ReAct reasoning & tool loop"
                  className={`flex items-center gap-1 rounded-[2px] border px-2 py-0.5 font-mono text-[10px] uppercase transition ${
                    agenticMode
                      ? "border-[#45F3FF]/50 bg-[#45F3FF]/10 text-[#45F3FF]"
                      : "border-zinc-800 bg-[#050505] text-zinc-500 hover:text-zinc-300"
                  }`}
                >
                  <Sparkles className="h-2.5 w-2.5" />
                  ReAct {agenticMode ? "ON" : "OFF"}
                </button>
                <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  Apps:
                </span>
                {apps
                  .filter((a) => a.enabled)
                  .map((a) => {
                    const active = selectedApps.includes(a.id);
                    const isMcp = (a.source || "").toLowerCase() === "mcp";
                    return (
                      <button
                        key={a.id}
                        type="button"
                        onClick={() => toggleExplicitApp(a.id)}
                        title={a.description}
                        className={`flex items-center gap-1 rounded-[2px] border px-2 py-0.5 font-mono text-[10px] transition ${
                          active
                            ? "border-[#45F3FF] bg-[#45F3FF]/15 text-[#45F3FF]"
                            : "border-zinc-800 bg-[#050505] text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                        }`}
                      >
                        {isMcp && (
                          <span className="text-[8px] font-semibold uppercase text-[#45F3FF]">
                            MCP
                          </span>
                        )}
                        @{a.id}
                        {a.blocked_by_airgap ? " [airgap]" : ""}
                      </button>
                    );
                  })}
              </div>

              {/* Active Adapter Toggle & Side-by-Side Compare */}
              {activeAdapter && (
                <div className="flex items-center gap-1.5">
                  <div className="inline-flex rounded-[2px] border border-zinc-800 bg-[#050505] p-0.5 font-mono text-[10px]">
                    <button
                      type="button"
                      onClick={() => setUseAdapter(true)}
                      className={`rounded-[1px] px-2 py-0.5 transition ${
                        useAdapter
                          ? "bg-[#FFC857]/15 text-[#FFC857]"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      LoRA
                    </button>
                    <button
                      type="button"
                      onClick={() => setUseAdapter(false)}
                      className={`rounded-[1px] px-2 py-0.5 transition ${
                        !useAdapter
                          ? "bg-[#45F3FF]/15 text-[#45F3FF]"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      Base
                    </button>
                  </div>
                  <button
                    type="button"
                    disabled={comparing || streaming || (!input.trim() && !lastUserPromptExists)}
                    onClick={() => runCompare()}
                    title="Run prompt through both Frozen Base and Personal LoRA side-by-side"
                    className="flex items-center gap-1 whitespace-nowrap rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-2 py-1 font-mono text-[10px] uppercase text-[#FFC857] transition hover:bg-[#FFC857]/20 disabled:opacity-40"
                  >
                    <GitCompareArrows className="h-3 w-3" />
                    Compare
                  </button>
                </div>
              )}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage();
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                disabled={streaming}
                placeholder={
                  status.dream_running
                    ? "Dream LoRA training in progress — chat will resume in a moment..."
                    : listening
                    ? "Listening via browser speech recognition..."
                    : "Message your local brain (auto-routes Apps, MCP tools & World Map)..."
                }
                className="min-w-0 flex-1 rounded-[2px] border border-zinc-800 bg-[#050505] px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 outline-none focus:border-[#45F3FF] disabled:opacity-50"
              />
              {speechCtor && (
                <button
                  type="button"
                  onClick={toggleVoice}
                  disabled={streaming}
                  title={listening ? "Stop voice input" : "Voice input (Web Speech API)"}
                  className={`flex shrink-0 items-center justify-center rounded-[2px] border px-3 py-2.5 transition ${
                    listening
                      ? "animate-pulse border-[#FF5E5B] bg-[#FF5E5B]/15 text-[#FF5E5B]"
                      : "border-zinc-800 bg-[#050505] text-zinc-400 hover:border-[#45F3FF]/60 hover:text-[#45F3FF]"
                  }`}
                >
                  {listening ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                </button>
              )}
              <button
                type="submit"
                disabled={streaming || !input.trim()}
                className="flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-[2px] border border-[#45F3FF]/60 bg-[#45F3FF]/10 px-4 py-2.5 font-mono text-xs uppercase text-[#45F3FF] transition hover:bg-[#45F3FF]/20 disabled:opacity-40"
              >
                <Send className="h-3.5 w-3.5" />
                Send
              </button>
            </form>
          </div>
        </div>
      </div>

      {/* Teach Morel Modal (Contrastive ORPO Chosen ≻ Rejected + KL Context-to-Weights) */}
      {teachModal && (
        <div
          onClick={(e) => {
            if (e.target === e.currentTarget) setTeachModal(null);
          }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-[2px]"
        >
          <div className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-[2px] border border-[#FFC857]/40 bg-[#0B0C10] p-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#FFC857]">
                <Moon className="h-4 w-4" />
                Teach Tonight&apos;s KL + ORPO Dream
              </div>
              <button
                type="button"
                onClick={() => setTeachModal(null)}
                className="p-0.5 text-zinc-500 hover:text-zinc-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="mt-1 text-xs text-zinc-400">
              Edit the assistant&apos;s reply into your ideal response to train a{" "}
              <span className="text-[#FFC857]">Contrastive ORPO Pair (Chosen ≻ Rejected)</span>{" "}
              and compile attached citations/tool snippets into zero-prompt weights.
            </p>
            <div className="mt-4 space-y-3">
              <div>
                <label className="font-mono text-[10px] uppercase text-zinc-500">
                  Prompt / Situation
                </label>
                <textarea
                  rows={2}
                  value={teachModal.userPrompt}
                  onChange={(e) => setTeachModal({ ...teachModal, userPrompt: e.target.value })}
                  className="mt-1 w-full rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
                />
              </div>
              <div>
                <div className="flex items-center justify-between">
                  <label className="font-mono text-[10px] uppercase text-emerald-400">
                    Chosen Correction / Ideal Learned Behavior
                  </label>
                  {teachModal.originalResp.trim() &&
                    teachModal.assistantResp.trim() !== teachModal.originalResp.trim() && (
                      <span className="rounded-[2px] border border-[#FFC857]/40 bg-[#FFC857]/10 px-1.5 py-0.2 font-mono text-[9px] uppercase text-[#FFC857]">
                        Edited → Contrastive ORPO Ready
                      </span>
                    )}
                </div>
                <textarea
                  rows={4}
                  value={teachModal.assistantResp}
                  onChange={(e) => {
                    const nextResp = e.target.value;
                    const edited =
                      teachModal.originalResp.trim().length > 0 &&
                      nextResp.trim() !== teachModal.originalResp.trim();
                    setTeachModal({
                      ...teachModal,
                      assistantResp: nextResp,
                      trainOrpo: teachModal.orpoTouchedManually ? teachModal.trainOrpo : edited,
                    });
                  }}
                  onKeyDown={(e) => {
                    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") saveTeach();
                  }}
                  className="mt-1 w-full rounded-[2px] border border-zinc-800 bg-[#050505] p-2.5 text-xs text-zinc-100 outline-none focus:border-[#FFC857]"
                />
              </div>

              {/* Automatic 1-Click Contrastive ORPO Pair Checkbox & Rejected Preview */}
              {teachModal.originalResp.trim().length > 0 && (
                <div
                  className={`rounded-[2px] border p-3 ${
                    teachModal.trainOrpo &&
                    teachModal.assistantResp.trim() !== teachModal.originalResp.trim()
                      ? "border-[#FFC857]/55 bg-[#FFC857]/[0.05]"
                      : "border-zinc-800 bg-[#050505]"
                  }`}
                >
                  <label className="flex cursor-pointer items-start gap-2.5">
                    <input
                      type="checkbox"
                      checked={
                        teachModal.trainOrpo &&
                        teachModal.assistantResp.trim() !== teachModal.originalResp.trim()
                      }
                      disabled={teachModal.assistantResp.trim() === teachModal.originalResp.trim()}
                      onChange={(e) =>
                        setTeachModal({
                          ...teachModal,
                          trainOrpo: e.target.checked,
                          orpoTouchedManually: true,
                        })
                      }
                      className="mt-0.5 accent-[#FFC857]"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="font-mono text-[11px] font-medium text-zinc-100">
                        Train Contrastive ORPO Pair (suppress original flawed reply &amp; reinforce
                        my correction)
                      </div>
                      <div className="mt-0.5 text-[11px] text-zinc-400">
                        {teachModal.assistantResp.trim() === teachModal.originalResp.trim()
                          ? "Modify the assistant response above to activate Chosen ≻ Rejected contrastive suppression."
                          : "Single-model monolithic ORPO actively pushes down the original reply's log-odds overnight with 0 extra reference-model RAM."}
                      </div>
                    </div>
                  </label>

                  {teachModal.assistantResp.trim() !== teachModal.originalResp.trim() && (
                    <div className="mt-2.5 rounded-[2px] border border-[#FF5E5B]/35 bg-[#FF5E5B]/[0.04] p-2">
                      <div className="font-mono text-[9px] uppercase tracking-wider text-[#FF5E5B]">
                        Rejected Original Reply (≺ Suppress)
                      </div>
                      <div className="mt-0.5 line-clamp-2 text-[11px] text-zinc-400">
                        {teachModal.originalResp}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Teacher Context (RAG / Tool citations compiled into zero-prompt weights) */}
              <div>
                <div className="flex items-center justify-between">
                  <label className="font-mono text-[10px] uppercase text-[#45F3FF]">
                    Teacher Context (Citations / Tool Evidence → Zero-Prompt KL Weights)
                  </label>
                  <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[10px] text-zinc-300">
                    <input
                      type="checkbox"
                      checked={teachModal.saveDreamMemory}
                      onChange={(e) =>
                        setTeachModal({ ...teachModal, saveDreamMemory: e.target.checked })
                      }
                      className="accent-[#FFC857]"
                    />
                    Also queue KL Dream Memory
                  </label>
                </div>
                <textarea
                  rows={2}
                  value={teachModal.contextText}
                  onChange={(e) => setTeachModal({ ...teachModal, contextText: e.target.value })}
                  placeholder="Optional RAG / file / tool snippets (auto-attached when turn used citations or tools)..."
                  className="mt-1 w-full rounded-[2px] border border-zinc-800 bg-[#050505] p-2 font-mono text-[11px] text-zinc-300 placeholder-zinc-600 outline-none focus:border-[#45F3FF]"
                />
              </div>

              <div className="flex items-center gap-1.5 font-mono text-[10px] text-emerald-400/90">
                <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                API keys, tokens, and secrets are automatically scrubbed before LoRA training.
              </div>
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setTeachModal(null)}
                className="rounded-[2px] border border-zinc-800 px-3 py-1.5 font-mono text-xs text-zinc-400 hover:text-zinc-200"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={teachSaving || !teachModal.assistantResp.trim()}
                onClick={saveTeach}
                className="flex items-center gap-1.5 rounded-[2px] border border-[#FFC857]/60 bg-[#FFC857]/15 px-4 py-1.5 font-mono text-xs text-[#FFC857] hover:bg-[#FFC857]/25 disabled:opacity-40"
              >
                {teachSaving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {teachModal.trainOrpo &&
                teachModal.originalResp.trim() &&
                teachModal.assistantResp.trim() !== teachModal.originalResp.trim()
                  ? teachModal.saveDreamMemory
                    ? "Queue ORPO Pair + KL Memory"
                    : "Queue Contrastive ORPO Pair"
                  : "Save to Dream Queue"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
