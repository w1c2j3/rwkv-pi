import { existsSync, readFileSync, statSync } from "node:fs";
import { isAbsolute, relative, resolve } from "node:path";
import type { ExtensionAPI, ExtensionContext, Theme } from "@earendil-works/pi-coding-agent";
import {
  type Component,
  HStack,
  ScrollView,
  type TUI,
  type TuiMouseEvent,
  type TuiMouseEventResult,
  VStack,
  isViewportTUI,
  truncateToWidth,
  visibleWidth,
  wrapTextWithAnsi,
} from "@earendil-works/pi-tui";
import type { RwkvConfig } from "./config.js";
import type { Subagent } from "./subagents.js";

export type InspectorTab = "all" | "tools" | "diff" | "subagents";

export interface InspectorToolEntry {
  seq: number;
  toolCallId: string;
  toolName: string;
  actor: string;
  args: unknown;
  status: "running" | "ok" | "error" | "blocked";
  blockReason?: string;
  startedAt: number;
  finishedAt?: number;
  durationMs?: number;
  resultSummary?: string;
}

export interface InspectorDiffEntry {
  seq: number;
  ts: number;
  actor: string;
  toolName: string;
  path: string;
  kind: "added" | "modified" | "deleted";
  addedLines: number;
  removedLines: number;
  hunkLines: string[];
  applied?: boolean;
}

export interface InspectorSubagentView {
  id: string;
  name: string;
  state: Subagent["state"];
  write: boolean;
  requests: number;
  toolCalls: number;
  toolErrors: number;
  inputTokens: number;
  outputTokens: number;
  seconds: number;
  lastTool?: string;
  error?: string;
  addedLines: number;
  removedLines: number;
  changedFiles: string[];
  applied: boolean;
  recentTools: Array<{ ts: number; toolName: string; argsPreview: string; isError?: boolean; durationMs?: number }>;
  diffText?: string;
}

export interface InspectorPayloadSnapshot {
  msgCount: number;
  foldedLedger: boolean;
  estPromptChars: number;
  ts: number;
}

const MAX_TOOL_ENTRIES = 120;
const MAX_DIFF_ENTRIES = 60;
const MAX_SNAPSHOT_BYTES = 512 * 1024;
const MAX_HUNK_LINES = 80;
const DEFAULT_RIGHT_PCT = 42;
const MIN_SPLIT_WIDTH = 100;

function fmtTok(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function fmtDuration(ms?: number): string {
  if (ms === undefined || !Number.isFinite(ms)) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function fmtTime(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function toRelPath(hostCwd: string, rawPath: string): string {
  if (!rawPath) return "";
  const cleaned = rawPath.replace(/^\/workspace(?=\/|$)/, hostCwd);
  if (!isAbsolute(cleaned)) return cleaned.replace(/^\.\//, "");
  const rel = relative(hostCwd, cleaned);
  return rel && !rel.startsWith("..") ? rel : cleaned;
}

function resolveHostFile(hostCwd: string, rawPath: string): string | undefined {
  if (!rawPath || typeof rawPath !== "string") return undefined;
  const cleaned = rawPath.replace(/^\/workspace(?=\/|$)/, hostCwd);
  return isAbsolute(cleaned) ? cleaned : resolve(hostCwd, cleaned);
}

type FileSnapshot =
  | { status: "missing" }
  | { status: "skipped" }
  | { status: "ok"; text: string };

function readSnapshot(filePath: string | undefined): FileSnapshot {
  if (!filePath) return { status: "skipped" };
  try {
    if (!existsSync(filePath)) return { status: "missing" };
    const st = statSync(filePath);
    if (!st.isFile() || st.size > MAX_SNAPSHOT_BYTES) return { status: "skipped" };
    return { status: "ok", text: readFileSync(filePath, "utf8") };
  } catch {
    return { status: "skipped" };
  }
}

/**
 * Pure-TS unified diff hunk generator (Myers-free bounded LCS with context lines)
 * so we capture live RWKV edits instantaneously without spawning subprocesses.
 */
export function computeUnifiedDiff(
  before: string | undefined,
  after: string | undefined,
  contextLines = 2,
): { kind: "added" | "modified" | "deleted"; addedLines: number; removedLines: number; hunkLines: string[] } {
  const kind: "added" | "modified" | "deleted" =
    before === undefined ? "added" : after === undefined ? "deleted" : "modified";
  const a = before !== undefined ? before.replace(/\r\n/g, "\n").split("\n") : [];
  const b = after !== undefined ? after.replace(/\r\n/g, "\n").split("\n") : [];

  if (kind === "added") {
    const hunkLines = [`@@ -0,0 +1,${b.length} @@`];
    for (let i = 0; i < Math.min(b.length, MAX_HUNK_LINES - 2); i++) hunkLines.push(`+${b[i]}`);
    if (b.length > MAX_HUNK_LINES - 2) hunkLines.push(`… (+${b.length - (MAX_HUNK_LINES - 2)} more lines)`);
    return { kind, addedLines: b.length, removedLines: 0, hunkLines };
  }
  if (kind === "deleted") {
    const hunkLines = [`@@ -1,${a.length} +0,0 @@`];
    for (let i = 0; i < Math.min(a.length, MAX_HUNK_LINES - 2); i++) hunkLines.push(`-${a[i]}`);
    if (a.length > MAX_HUNK_LINES - 2) hunkLines.push(`… (-${a.length - (MAX_HUNK_LINES - 2)} more lines)`);
    return { kind, addedLines: 0, removedLines: a.length, hunkLines };
  }

  // Trim identical prefix and suffix to keep LCS tiny and O(diff) fast
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) {
    suffix++;
  }
  const midA = a.slice(prefix, a.length - suffix);
  const midB = b.slice(prefix, b.length - suffix);
  if (midA.length === 0 && midB.length === 0) {
    return { kind: "modified", addedLines: 0, removedLines: 0, hunkLines: [] };
  }

  type Op = { type: "eq" | "del" | "add"; line: string; oldLine: number; newLine: number };
  const ops: Op[] = [];

  if (midA.length * midB.length <= 250_000) {
    const m = midA.length;
    const n = midB.length;
    const dp = new Int32Array((m + 1) * (n + 1));
    const stride = n + 1;
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        dp[i * stride + j] =
          midA[i] === midB[j]
            ? 1 + dp[(i + 1) * stride + (j + 1)]!
            : Math.max(dp[(i + 1) * stride + j]!, dp[i * stride + (j + 1)]!);
      }
    }
    let i = 0;
    let j = 0;
    while (i < m || j < n) {
      if (i < m && j < n && midA[i] === midB[j]) {
        ops.push({ type: "eq", line: midA[i]!, oldLine: prefix + i + 1, newLine: prefix + j + 1 });
        i++;
        j++;
      } else if (i < m && (j === n || dp[(i + 1) * stride + j]! >= dp[i * stride + (j + 1)]!)) {
        ops.push({ type: "del", line: midA[i]!, oldLine: prefix + i + 1, newLine: prefix + j + 1 });
        i++;
      } else {
        ops.push({ type: "add", line: midB[j]!, oldLine: prefix + i + 1, newLine: prefix + j + 1 });
        j++;
      }
    }
  } else {
    for (let i = 0; i < midA.length; i++) {
      ops.push({ type: "del", line: midA[i]!, oldLine: prefix + i + 1, newLine: prefix + 1 });
    }
    for (let j = 0; j < midB.length; j++) {
      ops.push({ type: "add", line: midB[j]!, oldLine: prefix + midA.length + 1, newLine: prefix + j + 1 });
    }
  }

  let addedLines = 0;
  let removedLines = 0;
  for (const op of ops) {
    if (op.type === "add") addedLines++;
    else if (op.type === "del") removedLines++;
  }

  const hunkLines: string[] = [];
  const ctxBeforeStart = Math.max(0, prefix - contextLines);
  const ctxAfterEnd = Math.min(a.length, a.length - suffix + contextLines);
  const oldCount = ctxAfterEnd - ctxBeforeStart;
  const newCount = oldCount - removedLines + addedLines;
  hunkLines.push(`@@ -${ctxBeforeStart + 1},${oldCount} +${ctxBeforeStart + 1},${newCount} @@`);

  for (let i = ctxBeforeStart; i < prefix; i++) hunkLines.push(` ${a[i]}`);
  for (const op of ops) {
    if (hunkLines.length >= MAX_HUNK_LINES - 2) {
      hunkLines.push(`… (diff truncated; total +${addedLines}/-${removedLines} lines)`);
      return { kind, addedLines, removedLines, hunkLines };
    }
    hunkLines.push(`${op.type === "add" ? "+" : op.type === "del" ? "-" : " "}${op.line}`);
  }
  for (let i = a.length - suffix; i < ctxAfterEnd; i++) {
    if (hunkLines.length >= MAX_HUNK_LINES - 1) break;
    hunkLines.push(` ${a[i]}`);
  }
  return { kind, addedLines, removedLines, hunkLines };
}

export function formatToolArgsLines(toolName: string, args: unknown): string[] {
  if (args === undefined || args === null) return [];
  if (typeof args !== "object" || Array.isArray(args)) {
    return [`args: ${JSON.stringify(args).slice(0, 240)}`];
  }
  const obj = args as Record<string, unknown>;
  const lines: string[] = [];

  if (toolName === "edit" && Array.isArray(obj.edits)) {
    if (typeof obj.path === "string") lines.push(`path: ${obj.path}`);
    const edits = obj.edits as Array<Record<string, unknown>>;
    lines.push(`edits: ${edits.length} hunk(s)`);
    for (let i = 0; i < Math.min(edits.length, 6); i++) {
      const raw = edits[i];
      if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
        lines.push(`  [${i + 1}] <invalid edit>`);
        continue;
      }
      const e = raw as Record<string, unknown>;
      if ("start_line" in e || "end_line" in e) {
        const anchor = typeof e.start_text === "string" ? ` anchor=${JSON.stringify(e.start_text.slice(0, 48))}` : "";
        const newLen = typeof e.new_text === "string" ? e.new_text.split("\n").length : 0;
        lines.push(`  [${i + 1}] L${e.start_line ?? "?"}-${e.end_line ?? "?"}${anchor} → ${newLen}L`);
      } else if ("oldText" in e || "newText" in e) {
        const oLen = typeof e.oldText === "string" ? e.oldText.split("\n").length : 0;
        const nLen = typeof e.newText === "string" ? e.newText.split("\n").length : 0;
        lines.push(`  [${i + 1}] replace ${oLen}L → ${nLen}L`);
      }
    }
    if (edits.length > 6) lines.push(`  … +${edits.length - 6} more hunks`);
    return lines;
  }

  if (toolName === "write") {
    if (typeof obj.path === "string") lines.push(`path: ${obj.path}`);
    if (typeof obj.content === "string") {
      const contentLines = obj.content.split("\n").length;
      lines.push(`content: ${contentLines} lines (${obj.content.length} chars)`);
    }
    return lines;
  }

  for (const [k, v] of Object.entries(obj)) {
    if (v === undefined) continue;
    let formatted: string;
    if (typeof v === "string") {
      const single = v.replace(/\r?\n/g, "\\n");
      formatted = single.length > 180 ? `${single.slice(0, 177)}…` : single;
    } else {
      const json = JSON.stringify(v);
      formatted = json.length > 180 ? `${json.slice(0, 177)}…` : json;
    }
    lines.push(`${k}: ${formatted}`);
  }
  return lines;
}

function summarizeResult(result: unknown): string {
  if (!result) return "";
  if (typeof result === "string") return result.trim().slice(0, 320);
  const content = (result as { content?: Array<{ type?: string; text?: string }> }).content;
  if (Array.isArray(content)) {
    const joined = content
      .filter((c) => c?.type === "text" && typeof c.text === "string")
      .map((c) => c.text!)
      .join("\n")
      .trim();
    if (joined) {
      const lines = joined.split("\n").slice(0, 5);
      const out = lines.join("\n");
      return out.length > 360 ? `${out.slice(0, 357)}…` : out;
    }
  }
  return "";
}

export function resolveInspectorActor(
  model?: { id?: string; provider?: string },
  toolName?: string,
): string {
  if (toolName === "rwkv_batch_generate") return "RWKV·批量";
  const provider = model?.provider?.trim();
  if (!provider || provider === "rwkv") return "RWKV";
  const id = model?.id?.trim() ?? "";
  if (/qwen4/i.test(id)) return "主控·Qwen4";
  if (/qwen/i.test(id)) return "主控·Qwen";
  if (/deepseek/i.test(id) || /deepseek/i.test(provider)) return "主控·DeepSeek";
  if (/claude/i.test(id)) return "主控·Claude";
  if (/gpt/i.test(id)) return "主控·GPT";
  if (/gemini/i.test(id)) return "主控·Gemini";
  if (id) {
    const shortId = id.length > 16 ? `${id.slice(0, 15)}…` : id;
    return `主控·${shortId}`;
  }
  return "主控";
}

function normalizeActorLabel(actor: string): string {
  if (!actor || actor === "rwkv") return "RWKV";
  if (actor === "rwkv-teacher" || actor === "teacher") return "主控";
  if (actor === "rwkv-deepseek" || actor === "deepseek-main") return "主控·DeepSeek";
  return actor;
}

export class RwkvInspectorStore {
  readonly config: RwkvConfig;
  readonly hostCwd: string;
  readonly sandboxMode: "bwrap" | "host";

  private open: boolean;
  private tab: InspectorTab = "all";
  private rightPct = DEFAULT_RIGHT_PCT;
  private listeners = new Set<() => void>();

  activeModelLabel: string;
  activeProvider = "rwkv";
  agentRunning = false;
  turnCount = 0;
  responseCount = 0;
  totalInputTokens = 0;
  totalOutputTokens = 0;
  cacheHitTokens = 0;
  lastTokPerSec: number | undefined;
  blockedCalls = 0;
  liveThinking = "";
  payload?: InspectorPayloadSnapshot;

  readonly tools: InspectorToolEntry[] = [];
  readonly diffs: InspectorDiffEntry[] = [];
  subagents: InspectorSubagentView[] = [];
  subagentModeLabel = "";

  private toolSeq = 0;
  private diffSeq = 0;
  private toolById = new Map<string, InspectorToolEntry>();
  private preEditSnapshots = new Map<string, Array<{ path: string; hostPath: string; snapshot: FileSnapshot }>>();
  private subagentDiffCache = new Map<string, { key: string; diffText: string | undefined }>();
  private msgStartedAt: number | undefined;

  constructor(config: RwkvConfig, options: { hostCwd: string; sandboxMode: "bwrap" | "host"; defaultOpen?: boolean }) {
    this.config = config;
    this.hostCwd = options.hostCwd;
    this.sandboxMode = options.sandboxMode;
    this.open = options.defaultOpen ?? true;
    this.activeModelLabel = config.modelId;
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private emit() {
    for (const l of this.listeners) l();
  }

  isOpen(): boolean {
    return this.open;
  }

  setOpen(next: boolean): void {
    if (this.open === next) return;
    this.open = next;
    this.emit();
  }

  toggleOpen(): boolean {
    this.open = !this.open;
    this.emit();
    return this.open;
  }

  getTab(): InspectorTab {
    return this.tab;
  }

  setTab(next: InspectorTab): void {
    if (this.tab === next) return;
    this.tab = next;
    this.emit();
  }

  getRightPct(): number {
    return this.rightPct;
  }

  setRightPct(pct: number): void {
    const clamped = Math.max(25, Math.min(60, Math.round(pct)));
    if (this.rightPct === clamped) return;
    this.rightPct = clamped;
    this.emit();
  }

  clearHistory(): void {
    this.tools.length = 0;
    this.diffs.length = 0;
    this.toolById.clear();
    this.liveThinking = "";
    this.emit();
  }

  setActiveModel(modelId?: string, provider?: string): void {
    if (!modelId) return;
    this.activeProvider = provider?.trim() || "rwkv";
    this.activeModelLabel = modelId;
    this.emit();
  }

  recordPayloadMessages(messages: readonly Record<string, any>[]): void {
    let chars = 0;
    let foldedLedger = false;
    for (const m of messages) {
      const c = m?.content;
      if (typeof c === "string") {
        chars += c.length;
        if (c.includes("[Epoch State Ledger")) foldedLedger = true;
      } else if (Array.isArray(c)) {
        for (const p of c) {
          if (typeof p?.text === "string") chars += p.text.length;
        }
      }
    }
    this.payload = { msgCount: messages.length, foldedLedger, estPromptChars: chars, ts: Date.now() };
    this.emit();
  }

  onAgentStart(): void {
    this.agentRunning = true;
    this.turnCount++;
    this.liveThinking = "";
    this.emit();
  }

  onAgentEnd(): void {
    this.agentRunning = false;
    this.liveThinking = "";
    this.emit();
  }

  onMessageStart(role?: string): void {
    if (role === "assistant") {
      this.msgStartedAt = Date.now();
      this.liveThinking = "";
    }
  }

  onThinkingDelta(delta: string): void {
    if (!delta) return;
    this.liveThinking = (this.liveThinking + delta).slice(-1200);
    this.emit();
  }

  onMessageEnd(msg: any): void {
    if (msg?.role !== "assistant") return;
    this.responseCount++;
    if (msg.model) this.setActiveModel(String(msg.model), msg.provider ? String(msg.provider) : undefined);
    const usage = msg.usage ?? {};
    let outTok = 0;
    if (Number.isSafeInteger(usage.input) && usage.input > 0) this.totalInputTokens += usage.input;
    if (Number.isSafeInteger(usage.cacheRead) && usage.cacheRead > 0) {
      this.cacheHitTokens += usage.cacheRead;
      this.totalInputTokens += usage.cacheRead;
    }
    if (Number.isSafeInteger(usage.output) && usage.output > 0) {
      outTok = usage.output;
      this.totalOutputTokens += outTok;
    }
    if (this.msgStartedAt && outTok > 0) {
      const sec = Math.max(0.05, (Date.now() - this.msgStartedAt) / 1000);
      this.lastTokPerSec = outTok / sec;
    }
    this.msgStartedAt = undefined;
    // Extract final thinking block if streaming delta wasn't seen
    if (!this.liveThinking && Array.isArray(msg.content)) {
      const th = msg.content
        .filter((b: any) => b?.type === "thinking" && typeof b.thinking === "string")
        .map((b: any) => b.thinking)
        .join("\n")
        .trim();
      if (th) this.liveThinking = th.slice(-600);
    }
    this.emit();
  }

  capturePreEdit(toolCallId: string, toolName: string, args: unknown): void {
    if (!args || typeof args !== "object") return;
    const a = args as Record<string, unknown>;
    if (toolName === "edit" || toolName === "write") {
      const rawPath = String(a.path ?? a.file_path ?? a.filepath ?? a.filePath ?? a.filename ?? a.file ?? "");
      if (!rawPath) return;
      const hostPath = resolveHostFile(this.hostCwd, rawPath);
      if (!hostPath) return;
      this.preEditSnapshots.set(toolCallId, [{
        path: toRelPath(this.hostCwd, rawPath),
        hostPath,
        snapshot: readSnapshot(hostPath),
      }]);
      return;
    }
    if (toolName === "rwkv_batch_generate" && a.write !== false && Array.isArray(a.tasks)) {
      const snaps: Array<{ path: string; hostPath: string; snapshot: FileSnapshot }> = [];
      for (const item of a.tasks) {
        if (!item || typeof item !== "object") continue;
        const rawPath = String((item as Record<string, unknown>).path ?? "").trim();
        if (!rawPath) continue;
        const hostPath = resolveHostFile(this.hostCwd, rawPath);
        if (!hostPath) continue;
        snaps.push({
          path: toRelPath(this.hostCwd, rawPath),
          hostPath,
          snapshot: readSnapshot(hostPath),
        });
      }
      if (snaps.length > 0) this.preEditSnapshots.set(toolCallId, snaps);
    }
  }

  recordBlockedTool(toolCallId: string, toolName: string, args: unknown, reason: string, actor = "RWKV"): void {
    const label = normalizeActorLabel(actor);
    this.blockedCalls++;
    const now = Date.now();
    const existing = this.toolById.get(toolCallId);
    if (existing) {
      existing.toolName = toolName;
      existing.actor = label;
      existing.args = args;
      existing.status = "blocked";
      existing.blockReason = reason;
      existing.finishedAt = now;
      existing.durationMs = Math.max(0, now - existing.startedAt);
    } else {
      const entry: InspectorToolEntry = {
        seq: ++this.toolSeq,
        toolCallId,
        toolName,
        actor: label,
        args,
        status: "blocked",
        blockReason: reason,
        startedAt: now,
        finishedAt: now,
        durationMs: 0,
      };
      this.pushTool(entry);
    }
    this.preEditSnapshots.delete(toolCallId);
    this.emit();
  }

  onToolStart(toolCallId: string, toolName: string, args: unknown, actor = "RWKV"): void {
    const label = normalizeActorLabel(actor);
    if (!this.preEditSnapshots.has(toolCallId)) {
      this.capturePreEdit(toolCallId, toolName, args);
    }
    const existing = this.toolById.get(toolCallId);
    if (existing) {
      existing.args = args;
      existing.actor = label;
      this.emit();
      return;
    }
    const entry: InspectorToolEntry = {
      seq: ++this.toolSeq,
      toolCallId,
      toolName,
      actor: label,
      args,
      status: "running",
      startedAt: Date.now(),
    };
    this.pushTool(entry);
    this.emit();
  }

  onToolEnd(toolCallId: string, toolName: string, result: unknown, isError: boolean, durationMs?: number, actor = "RWKV"): void {
    const label = normalizeActorLabel(actor);
    const now = Date.now();
    let entry = this.toolById.get(toolCallId);
    if (!entry) {
      entry = {
        seq: ++this.toolSeq,
        toolCallId,
        toolName,
        actor: label,
        args: undefined,
        status: isError ? "error" : "ok",
        startedAt: now,
      };
      this.pushTool(entry);
    }
    entry.actor = label;
    entry.status = entry.status === "blocked" ? "blocked" : isError ? "error" : "ok";
    entry.finishedAt = now;
    entry.durationMs = durationMs ?? Math.max(0, now - entry.startedAt);
    entry.resultSummary = summarizeResult(result);

    const snaps = this.preEditSnapshots.get(toolCallId);
    this.preEditSnapshots.delete(toolCallId);
    if (snaps && !isError && (toolName === "edit" || toolName === "write" || toolName === "rwkv_batch_generate")) {
      const diffActor = toolName === "rwkv_batch_generate" ? "RWKV·批量" : label;
      for (const snap of snaps) {
        const after = readSnapshot(snap.hostPath);
        if (snap.snapshot.status !== "skipped" && after.status !== "skipped") {
          const beforeText = snap.snapshot.status === "ok" ? snap.snapshot.text : undefined;
          const afterText = after.status === "ok" ? after.text : undefined;
          const diff = computeUnifiedDiff(beforeText, afterText);
          if (diff.addedLines > 0 || diff.removedLines > 0) {
            this.diffs.push({
              seq: ++this.diffSeq,
              ts: now,
              actor: diffActor,
              toolName,
              path: snap.path,
              kind: diff.kind,
              addedLines: diff.addedLines,
              removedLines: diff.removedLines,
              hunkLines: diff.hunkLines,
              applied: true,
            });
            if (this.diffs.length > MAX_DIFF_ENTRIES) this.diffs.shift();
          }
        }
      }
    }
    this.emit();
  }

  syncSubagents(
    agents: readonly Subagent[],
    opts?: { modeLabel?: string; getDiff?: (id: string) => string },
  ): void {
    if (opts?.modeLabel !== undefined) this.subagentModeLabel = opts.modeLabel;
    const liveIds = new Set(agents.map((a) => a.id));
    for (const id of this.subagentDiffCache.keys()) {
      if (!liveIds.has(id)) this.subagentDiffCache.delete(id);
    }
    this.subagents = agents.map((a) => {
      const seconds = a.startedAt ? Math.round(((a.finishedAt ?? Date.now()) - a.startedAt) / 1000) : 0;
      let diffText: string | undefined;
      if (a.write && a.finishedAt && opts?.getDiff && (a.changes?.length ?? 0) > 0) {
        const cacheKey = `${a.finishedAt}:${a.applied ? 1 : 0}:${a.changes?.length ?? 0}:${a.addedLines ?? 0}:${a.removedLines ?? 0}`;
        const cached = this.subagentDiffCache.get(a.id);
        if (cached && cached.key === cacheKey) {
          diffText = cached.diffText;
        } else {
          try {
            diffText = opts.getDiff(a.id);
          } catch {}
          this.subagentDiffCache.set(a.id, { key: cacheKey, diffText });
        }
      }
      return {
        id: a.id,
        name: a.name,
        state: a.state,
        write: a.write,
        requests: a.requests,
        toolCalls: a.toolCalls,
        toolErrors: a.toolErrors,
        inputTokens: a.work.inputTokens,
        outputTokens: a.work.outputTokens,
        seconds,
        lastTool: a.lastTool,
        error: a.error,
        addedLines: a.addedLines ?? 0,
        removedLines: a.removedLines ?? 0,
        changedFiles: (a.changes ?? []).map((c) => `${c.kind[0]}:${c.path}`),
        applied: a.applied === true,
        recentTools: (a.recentTools ?? []).slice(-12),
        diffText,
      };
    });
    this.emit();
  }

  getTotalDiffLines(): { files: number; added: number; removed: number } {
    const fileSet = new Set<string>();
    let added = 0;
    let removed = 0;
    for (const d of this.diffs) {
      fileSet.add(d.path);
      added += d.addedLines;
      removed += d.removedLines;
    }
    for (const s of this.subagents) {
      if (s.applied) {
        added += s.addedLines;
        removed += s.removedLines;
        for (const f of s.changedFiles) fileSet.add(f.replace(/^[amd]:/, ""));
      }
    }
    return { files: fileSet.size, added, removed };
  }

  private pushTool(entry: InspectorToolEntry): void {
    this.tools.push(entry);
    this.toolById.set(entry.toolCallId, entry);
    if (this.tools.length > MAX_TOOL_ENTRIES) {
      const dropped = this.tools.shift();
      if (dropped) this.toolById.delete(dropped.toolCallId);
    }
  }
}

class DividerComponent implements Component {
  constructor(private readonly tui: TUI, private readonly theme: Theme) {}
  invalidate(): void {}
  render(_width: number): string[] {
    const rows = Math.max(1, this.tui.terminal.rows || 24);
    const ch = this.theme.fg("borderMuted", "│");
    return Array.from({ length: rows }, () => ch);
  }
}

interface TabHitRange {
  tab: InspectorTab;
  startX: number;
  endX: number;
}

class InspectorHeaderComponent implements Component {
  private tabRanges: TabHitRange[] = [];

  constructor(
    private readonly store: RwkvInspectorStore,
    private readonly theme: Theme,
    private readonly onTabChange: () => void,
  ) {}

  invalidate(): void {}

  handleMouse(event: TuiMouseEvent): TuiMouseEventResult | undefined {
    if (event.type !== "click" && event.type !== "press") return undefined;
    if (event.button !== "left") return undefined;
    // Tab bar is rendered on row 2 (0-indexed)
    if (event.y !== 2) return undefined;
    for (const r of this.tabRanges) {
      if (event.x >= r.startX && event.x < r.endX) {
        this.store.setTab(r.tab);
        this.onTabChange();
        return { handled: true, render: true };
      }
    }
    return undefined;
  }

  render(width: number): string[] {
    const w = Math.max(10, width);
    const t = this.theme;
    const cfg = this.store.config;
    const statusDot = this.store.agentRunning
      ? t.fg("success", "● 运行中")
      : t.fg("dim", "○ 空闲");
    const histTag =
      cfg.historyMode === "epoch"
        ? `epoch(${Math.round(cfg.epochBudgetTokens / 100) / 10}k${this.store.payload?.foldedLedger ? "·折" : ""})`
        : cfg.historyMode === "auto-fold"
          ? `auto-fold(13.5k→9k${this.store.payload?.foldedLedger ? "·折" : ""})`
          : cfg.historyMode;
    const modeTitle = this.store.activeProvider !== "rwkv" ? "◆ 主控⇄RWKV" : "◆ RWKV";
    const line1 = truncateToWidth(
      ` ${t.bold(t.fg("accent", modeTitle))} ${statusDot} ${t.fg("text", this.store.activeModelLabel)} ${t.fg("dim", `(text/${histTag}/${this.store.sandboxMode})`)}`,
      w,
    );

    const diffTotals = this.store.getTotalDiffLines();
    const speedStr = this.store.lastTokPerSec ? `${this.store.lastTokPerSec.toFixed(0)}t/s` : "—";
    const runningSubs = this.store.subagents.filter((s) => s.state === "running").length;
    const subTag = this.store.subagents.length
      ? ` · 子${runningSubs}/${this.store.subagents.length}`
      : "";
    const guardTag = this.store.blockedCalls > 0 ? ` · ${t.fg("warning", `拦${this.store.blockedCalls}`)}` : "";
    const line2 = truncateToWidth(
      ` ${t.fg("dim", `${speedStr} · ${fmtTok(this.store.totalInputTokens)}/${fmtTok(this.store.totalOutputTokens)} · 工具${this.store.tools.length}`)} · ${t.fg("toolDiffAdded", `+${diffTotals.added}`)}/${t.fg("toolDiffRemoved", `-${diffTotals.removed}`)}${t.fg("dim", subTag)}${guardTag}`,
      w,
    );

    const diffCount = this.store.diffs.length + this.store.subagents.filter((s) => s.addedLines + s.removedLines > 0).length;
    const tabs: Array<{ id: InspectorTab; label: string }> = [
      { id: "all", label: "1过程" },
      { id: "tools", label: `2工具(${this.store.tools.length})` },
      { id: "diff", label: `3Diff(${diffCount})` },
      { id: "subagents", label: `4子Agent(${this.store.subagents.length})` },
    ];
    this.tabRanges = [];
    let tabLine = " ";
    let curX = 1;
    const activeTab = this.store.getTab();
    for (const item of tabs) {
      const raw = ` ${item.label} `;
      const segW = visibleWidth(raw);
      this.tabRanges.push({ tab: item.id, startX: curX, endX: curX + segW });
      tabLine +=
        item.id === activeTab
          ? t.bg("selectedBg", t.bold(t.fg("accent", raw)))
          : t.fg("muted", raw);
      curX += segW;
    }
    const line3 = truncateToWidth(tabLine, w);
    const rule = t.fg("borderMuted", "─".repeat(w));
    return [line1, line2, line3, rule];
  }
}

class InspectorBodyComponent implements Component {
  constructor(private readonly store: RwkvInspectorStore, private readonly theme: Theme) {}

  invalidate(): void {}

  private pushWrapped(out: string[], text: string, width: number, indent = " "): void {
    const safeW = Math.max(8, width - visibleWidth(indent));
    for (const rawLine of text.split("\n")) {
      const wrapped = wrapTextWithAnsi(rawLine, safeW);
      if (wrapped.length === 0) out.push(indent);
      else for (const wl of wrapped) out.push(indent + wl);
    }
  }

  private formatActorBadge(actor: string): string {
    const t = this.theme;
    const norm = normalizeActorLabel(actor);
    if (norm === "RWKV·批量") return `${t.bold(t.fg("accent", "[RWKV·批量]"))} `;
    if (norm.startsWith("子Agent")) return `${t.bold(t.fg("success", `[${norm}]`))} `;
    if (norm.startsWith("主控")) return `${t.fg("warning", `[${norm}]`)} `;
    if (norm === "RWKV") return `${t.fg("accent", "[RWKV]")} `;
    return `${t.fg("dim", `[${norm}]`)} `;
  }

  private renderDiffBlock(out: string[], diff: InspectorDiffEntry, width: number, maxLines = 40): void {
    const t = this.theme;
    const badge = diff.kind === "added" ? "NEW" : diff.kind === "deleted" ? "DEL" : "MOD";
    const actorTag = this.formatActorBadge(diff.actor).trim();
    const hdr = ` ${t.bold(t.fg("accent", `▸ [${badge}] ${diff.path}`))} ${actorTag} ${t.fg("toolDiffAdded", `+${diff.addedLines}`)}/${t.fg("toolDiffRemoved", `-${diff.removedLines}`)} ${t.fg("dim", `(${diff.toolName} · ${fmtTime(diff.ts)})`)}`;
    out.push(truncateToWidth(hdr, width));
    const lines = diff.hunkLines.slice(0, maxLines);
    for (const hl of lines) {
      let styled: string;
      if (hl.startsWith("@@")) styled = t.fg("accent", hl);
      else if (hl.startsWith("+")) styled = t.fg("toolDiffAdded", hl);
      else if (hl.startsWith("-")) styled = t.fg("toolDiffRemoved", hl);
      else styled = t.fg("dim", hl);
      out.push(truncateToWidth(`  ${styled}`, width));
    }
    if (diff.hunkLines.length > maxLines) {
      out.push(truncateToWidth(`  ${t.fg("dim", `… 还有 ${diff.hunkLines.length - maxLines} 行（切到 [3 Diff] 查看完整改动）`)}`, width));
    }
  }

  private renderToolCard(out: string[], item: InspectorToolEntry, width: number, verbose: boolean): void {
    const t = this.theme;
    const statusBadge =
      item.status === "running"
        ? t.fg("warning", "◐ 执行中")
        : item.status === "ok"
          ? t.fg("success", "✓")
          : item.status === "blocked"
            ? t.fg("warning", "⊘ 拦截")
            : t.fg("error", "✗ 错误");
    const dur = item.durationMs !== undefined ? t.fg("dim", ` ${fmtDuration(item.durationMs)}`) : "";
    const actorTag = this.formatActorBadge(item.actor);
    out.push(
      truncateToWidth(
        ` ${statusBadge} ${t.fg("dim", `#${item.seq}`)} ${actorTag}${t.bold(t.fg("text", item.toolName))}${dur} ${t.fg("dim", fmtTime(item.startedAt))}`,
        width,
      ),
    );
    const argLines = formatToolArgsLines(item.toolName, item.args);
    const maxArgLines = verbose ? 14 : 4;
    for (const al of argLines.slice(0, maxArgLines)) {
      this.pushWrapped(out, t.fg("muted", al), width, "   ");
    }
    if (argLines.length > maxArgLines) {
      out.push(truncateToWidth(`   ${t.fg("dim", `… +${argLines.length - maxArgLines} 参数项`)}`, width));
    }
    if (item.blockReason) {
      this.pushWrapped(out, t.fg("warning", `原因: ${item.blockReason}`), width, "   ");
    }
    if (verbose && item.resultSummary) {
      const color = item.status === "error" ? "error" : "dim";
      this.pushWrapped(out, t.fg(color, `↳ ${item.resultSummary}`), width, "   ");
    }
  }

  private renderRuntimeParamsSection(out: string[], width: number): void {
    const t = this.theme;
    const cfg = this.store.config;
    out.push(truncateToWidth(` ${t.bold(t.fg("accent", "⚙ 运行参数与引擎配置"))}`, width));
    const kv: Array<[string, string]> = [
      ["model / backend", `${cfg.modelId} (${cfg.backend})`],
      ["edit / format", `text / ${cfg.toolFormat} (tolerance=${cfg.toolTolerance ? "on" : "off"})`],
      ["history", cfg.historyMode === "epoch"
        ? `epoch (budget=${cfg.epochBudgetTokens}, keep=${cfg.epochKeepRecentPairs}, maxRes=${cfg.epochMaxResultTokens})`
        : cfg.historyMode === "auto-fold"
          ? "auto-fold (v2: 13500->9000 in-place, hardCap=14500, prior<=2000)"
          : cfg.historyMode],
      ["guards", `identical=${cfg.identicalCallLimit}, targetFail=${cfg.targetFailureLimit}, repeatFail=${cfg.repeatFailureLimit}`],
      ["sandbox / ctx", `${this.store.sandboxMode} / ctx=${fmtTok(cfg.contextWindow)} maxOut=${fmtTok(cfg.maxTokens)}`],
    ];
    if (cfg.sampling) {
      const parts = Object.entries(cfg.sampling).map(([k, v]) => `${k}=${v}`);
      if (parts.length) kv.push(["sampling", parts.join(" ")]);
    }
    if (cfg.adapterId) {
      kv.push(["adapter", `${cfg.adapterId}${cfg.adapterVersion ? `@${cfg.adapterVersion}` : ""}${cfg.adapterScale !== undefined ? ` scale=${cfg.adapterScale}` : ""}`]);
    }
    if (this.store.payload) {
      kv.push([
        "last payload",
        `${this.store.payload.msgCount} msgs · ~${fmtTok(Math.round(this.store.payload.estPromptChars / 3.5))} tok${this.store.payload.foldedLedger ? " · State Ledger 已折叠" : ""}`,
      ]);
    }
    for (const [k, v] of kv) {
      this.pushWrapped(out, `${t.fg("dim", `${k}:`)} ${t.fg("text", v)}`, width, "   ");
    }
  }

  render(width: number): string[] {
    const w = Math.max(16, width);
    const t = this.theme;
    const out: string[] = [];
    const tab = this.store.getTab();

    if (tab === "all") {
      if (this.store.liveThinking) {
        out.push(truncateToWidth(` ${t.bold(t.fg("accent", "◈ 实时思考 (<think>)"))}`, w));
        const tailLines = this.store.liveThinking.trim().split("\n").slice(-5).join("\n");
        this.pushWrapped(out, t.fg("dim", tailLines), w, "   ");
        out.push("");
      }

      if (this.store.subagents.length > 0) {
        out.push(truncateToWidth(` ${t.bold(t.fg("success", "❖ RWKV 子 Agent（独立沙盒执行）"))}`, w));
        for (const s of this.store.subagents) {
          const icon =
            s.state === "running" ? t.fg("warning", "◐") : s.state === "completed" ? t.fg("success", "✓") : t.fg("error", "✗");
          const editStr = s.write ? ` +${s.addedLines}/-${s.removedLines}${s.applied ? " 已合入" : ""}` : " 只读";
          out.push(
            truncateToWidth(
              `  ${icon} ${t.bold(t.fg("success", `[子Agent·${s.id}]`))} ${t.bold(s.name)} ${t.fg("dim", `(${s.requests}轮 · ${s.toolCalls}工具 · ${s.seconds}s${editStr})`)}`,
              w,
            ),
          );
          if (s.lastTool && s.state === "running") {
            this.pushWrapped(out, t.fg("muted", `→ ${s.lastTool}`), w, "     ");
          } else if (s.recentTools.length > 0) {
            for (const rt of s.recentTools.slice(-2)) {
              const rIcon = rt.isError ? t.fg("error", "✗") : t.fg("dim", "•");
              this.pushWrapped(out, `${rIcon} ${t.fg("text", rt.toolName)} ${t.fg("muted", rt.argsPreview)}`, w, "     ");
            }
          }
        }
        out.push("");
      }

      if (this.store.tools.length === 0 && this.store.diffs.length === 0) {
        this.renderRuntimeParamsSection(out, w);
        out.push("");
        out.push(truncateToWidth(` ${t.fg("dim", "等待 RWKV 执行工具或修改代码…")}`, w));
        out.push(truncateToWidth(` ${t.fg("dim", "这里会实时显示工具参数、耗时、代码 Diff 与子 Agent 过程。")}`, w));
        return out;
      }

      const toolsSectionTitle =
        this.store.activeProvider !== "rwkv"
          ? "▸ 主控调用与 RWKV 批量执行"
          : "▸ RWKV 工具调用与执行过程";
      out.push(truncateToWidth(` ${t.bold(t.fg("accent", toolsSectionTitle))}`, w));
      for (const item of this.store.tools.slice(-24)) {
        this.renderToolCard(out, item, w, false);
      }

      if (this.store.diffs.length > 0) {
        out.push("");
        out.push(truncateToWidth(` ${t.bold(t.fg("accent", "▸ 最新代码改动"))}`, w));
        for (const d of this.store.diffs.slice(-3)) {
          this.renderDiffBlock(out, d, w, 18);
          out.push("");
        }
      }
      return out;
    }

    if (tab === "tools") {
      const subWithTools = this.store.subagents.filter((s) => s.recentTools.length > 0);
      if (this.store.tools.length === 0 && subWithTools.length === 0) {
        out.push(truncateToWidth(` ${t.fg("dim", "尚无工具调用记录。")}`, w));
        out.push("");
        this.renderRuntimeParamsSection(out, w);
        return out;
      }
      const mainCount = this.store.tools.filter((x) => normalizeActorLabel(x.actor).startsWith("主控")).length;
      const batchCount = this.store.tools.filter((x) => normalizeActorLabel(x.actor) === "RWKV·批量").length;
      const rwkvMainCount = this.store.tools.filter((x) => normalizeActorLabel(x.actor) === "RWKV").length;
      const subToolCount = this.store.subagents.reduce((acc, s) => acc + s.toolCalls, 0);
      if (mainCount > 0 || batchCount > 0 || this.store.subagents.length > 0) {
        const parts: string[] = [];
        if (mainCount > 0) parts.push(`${t.fg("warning", "主控")} ${mainCount}`);
        if (rwkvMainCount > 0) parts.push(`${t.fg("accent", "RWKV主")} ${rwkvMainCount}`);
        if (batchCount > 0) parts.push(`${t.bold(t.fg("accent", "RWKV批量"))} ${batchCount}`);
        if (this.store.subagents.length > 0) {
          parts.push(`${t.bold(t.fg("success", "RWKV子Agent"))} ${subToolCount}次/${this.store.subagents.length}个`);
        }
        out.push(truncateToWidth(` ${t.fg("dim", "角色分流:")} ${parts.join(t.fg("dim", " · "))}`, w));
        out.push("");
      }
      for (const item of this.store.tools) {
        this.renderToolCard(out, item, w, true);
        out.push("");
      }
      if (subWithTools.length > 0) {
        out.push(truncateToWidth(` ${t.bold(t.fg("success", "❖ RWKV 子 Agent 内部工具调用"))}`, w));
        for (const s of subWithTools) {
          for (const rt of s.recentTools) {
            const icon = rt.isError ? t.fg("error", "✗") : t.fg("success", "✓");
            const dur = rt.durationMs !== undefined ? t.fg("dim", ` ${fmtDuration(rt.durationMs)}`) : "";
            this.pushWrapped(
              out,
              `${icon} ${t.bold(t.fg("success", `[子Agent·${s.id}]`))} ${t.bold(t.fg("text", rt.toolName))}${dur} ${t.fg("muted", rt.argsPreview)}`,
              w,
              " ",
            );
          }
        }
        out.push("");
      }
      return out;
    }

    if (tab === "diff") {
      const subDiffs = this.store.subagents.filter((s) => s.diffText && s.addedLines + s.removedLines > 0);
      if (this.store.diffs.length === 0 && subDiffs.length === 0) {
        out.push(truncateToWidth(` ${t.fg("dim", "RWKV 尚未对工作区文件产生代码修改。")}`, w));
        out.push(truncateToWidth(` ${t.fg("dim", "每次 edit / write 或子 Agent 改动会自动在此展示彩色 unified diff。")}`, w));
        return out;
      }
      for (const d of this.store.diffs) {
        this.renderDiffBlock(out, d, w, MAX_HUNK_LINES);
        out.push("");
      }
      for (const s of subDiffs) {
        const tag = s.applied ? t.fg("success", "已合入") : t.fg("warning", "沙盒待合入");
        out.push(
          truncateToWidth(
            ` ${t.bold(t.fg("accent", `▸ [子Agent ${s.id} · ${s.name}]`))} ${tag} ${t.fg("toolDiffAdded", `+${s.addedLines}`)}/${t.fg("toolDiffRemoved", `-${s.removedLines}`)}`,
            w,
          ),
        );
        for (const line of (s.diffText ?? "").split("\n").slice(0, MAX_HUNK_LINES)) {
          const styled = line.startsWith("@@")
            ? t.fg("accent", line)
            : line.startsWith("+") && !line.startsWith("+++")
              ? t.fg("toolDiffAdded", line)
              : line.startsWith("-") && !line.startsWith("---")
                ? t.fg("toolDiffRemoved", line)
                : t.fg("dim", line);
          out.push(truncateToWidth(`  ${styled}`, w));
        }
        out.push("");
      }
      return out;
    }

    // tab === "subagents"
    this.renderRuntimeParamsSection(out, w);
    out.push("");
    if (this.store.subagents.length === 0) {
      out.push(truncateToWidth(` ${t.fg("dim", "当前未运行 RWKV 子 Agent。")}`, w));
      out.push(truncateToWidth(` ${t.fg("dim", "输入 /rwkv-subagent 开启协同多 Agent 后，这里会透视每个子 Agent 的内部工具链与参数。")}`, w));
      return out;
    }
    if (this.store.subagentModeLabel) {
      out.push(truncateToWidth(` ${t.fg("accent", this.store.subagentModeLabel)}`, w));
    }
    for (const s of this.store.subagents) {
      const stateColor = s.state === "completed" ? "success" : s.state === "running" ? "warning" : "error";
      out.push(
        truncateToWidth(
          ` ${t.bold(t.fg(stateColor, `[${s.state}]`))} ${t.bold(s.name)} ${t.fg("dim", `(${s.id} · ${s.write ? "写" : "只读"} · ${s.requests}轮 · ${s.toolCalls}工具 · ${fmtTok(s.inputTokens)}/${fmtTok(s.outputTokens)}tok · ${s.seconds}s)`)}`,
          w,
        ),
      );
      if (s.changedFiles.length) {
        out.push(
          truncateToWidth(
            `   ${t.fg("dim", "文件:")} ${s.changedFiles.join(", ")} (${t.fg("toolDiffAdded", `+${s.addedLines}`)}/${t.fg("toolDiffRemoved", `-${s.removedLines}`)}${s.applied ? " ✓已合入" : ""})`,
            w,
          ),
        );
      }
      if (s.error) {
        this.pushWrapped(out, t.fg("error", `错误: ${s.error}`), w, "   ");
      }
      for (const rt of s.recentTools) {
        const icon = rt.isError ? t.fg("error", "✗") : t.fg("dim", "•");
        const dur = rt.durationMs !== undefined ? ` ${fmtDuration(rt.durationMs)}` : "";
        this.pushWrapped(out, `${icon} ${t.fg("text", rt.toolName)}${t.fg("dim", dur)} ${t.fg("muted", rt.argsPreview)}`, w, "   ");
      }
      out.push("");
    }
    return out;
  }
}

class InspectorFooterComponent implements Component {
  constructor(private readonly theme: Theme) {}
  invalidate(): void {}
  render(width: number): string[] {
    const w = Math.max(10, width);
    return [
      this.theme.fg("borderMuted", "─".repeat(w)),
      truncateToWidth(` ${this.theme.fg("dim", "Ctrl+\\ 开关 · Alt+1..4 切页 · /rwkv-panel · 滚轮")}`, w),
    ];
  }
}

export interface InstallRwkvInspectorOptions {
  hostCwd: string;
  sandboxMode: "bwrap" | "host";
}

export function installRwkvInspector(
  pi: ExtensionAPI,
  config: RwkvConfig,
  options: InstallRwkvInspectorOptions,
): RwkvInspectorStore {
  const defaultOpen = process.env.RWKV_INSPECTOR?.trim() !== "0";
  const store = new RwkvInspectorStore(config, {
    hostCwd: options.hostCwd,
    sandboxMode: options.sandboxMode,
    defaultOpen,
  });

  // Never mount interactive TUI layout inside child subagents
  if (process.env.RWKV_IS_CHILD_SUBAGENT === "1") {
    return store;
  }

  let mountedTui: TUI | undefined;
  let originalLayoutRoot: Component | undefined;
  let splitRoot: HStack | undefined;
  let splitDivider: DividerComponent | undefined;
  let splitRightPane: VStack | undefined;
  let splitVisibleFn: ((vp: { width: number; height: number }) => boolean) | undefined;
  let appliedRightPct: number | undefined;
  let bodyScroll: ScrollView | undefined;
  let unsubscribeStore: (() => void) | undefined;
  let probeInstalled = false;

  const updateSplitWidths = () => {
    const rp = store.getRightPct();
    if (!splitRoot || !originalLayoutRoot || !splitDivider || !splitRightPane || !splitVisibleFn) return;
    if (appliedRightPct === rp) return;
    appliedRightPct = rp;
    // HStack.addChild clones entry options internally, so update weights by rebuilding children.
    splitRoot.clear();
    splitRoot.addChild(originalLayoutRoot, { basis: 0, grow: 100 - rp, shrink: 1, minSize: 48 });
    splitRoot.addChild(splitDivider, { basis: 1, grow: 0, shrink: 0, visible: splitVisibleFn });
    splitRoot.addChild(splitRightPane, { basis: 0, grow: rp, shrink: 1, minSize: 34, visible: splitVisibleFn });
  };

  const attachSplitPane = (tui: TUI, theme: Theme): boolean => {
    if (!isViewportTUI(tui)) return false;
    const rawTui = tui as TUI & { layoutRoot?: Component; setLayoutRoot(c: Component | undefined): void };
    if (splitRoot && rawTui.layoutRoot === splitRoot) {
      updateSplitWidths();
      tui.requestRender(true);
      return true;
    }
    const baseRoot = rawTui.layoutRoot;
    if (!baseRoot) return false;

    originalLayoutRoot = baseRoot;
    mountedTui = tui;

    const bodyComp = new InspectorBodyComponent(store, theme);
    const scroll = new ScrollView(bodyComp, {
      follow: "end",
      primary: false,
      overscroll: "contain",
      scrollbar: "auto",
      scrollbarTrackStyle: (text) => theme.fg("scrollbarTrack", text),
      scrollbarThumbStyle: (text) => theme.fg("scrollbarThumb", text),
    });
    bodyScroll = scroll;

    const headerComp = new InspectorHeaderComponent(store, theme, () => {
      scroll.scrollToEnd();
      tui.requestRender(true);
    });
    const footerComp = new InspectorFooterComponent(theme);
    const rightPane = new VStack([
      { component: headerComp, basis: "auto", grow: 0, shrink: 0, minSize: 4 },
      { component: scroll, basis: 0, grow: 1, shrink: 1, minSize: 1 },
      { component: footerComp, basis: "auto", grow: 0, shrink: 0, minSize: 2 },
    ]);
    const divider = new DividerComponent(tui, theme);

    const isSplitVisible = (vp: { width: number; height: number }) =>
      store.isOpen() && vp.width >= MIN_SPLIT_WIDTH;

    splitDivider = divider;
    splitRightPane = rightPane;
    splitVisibleFn = isSplitVisible;
    appliedRightPct = undefined;

    splitRoot = new HStack([], { align: "stretch" });
    updateSplitWidths();

    rawTui.setLayoutRoot(splitRoot);
    unsubscribeStore?.();
    unsubscribeStore = store.subscribe(() => {
      updateSplitWidths();
      bodyComp.invalidate();
      headerComp.invalidate();
      tui.requestRender();
    });
    return true;
  };

  const ensureMounted = (ctx: ExtensionContext) => {
    if (!ctx.hasUI || ctx.mode !== "tui") return;
    const liveMounted = mountedTui as (TUI & { layoutRoot?: Component }) | undefined;
    if (probeInstalled && liveMounted && splitRoot && liveMounted.layoutRoot === splitRoot) return;
    probeInstalled = true;
    // Register a zero-height probe widget once to receive the live TUI + Theme instance cleanly.
    const probeKey = "__rwkv_inspector_mount__";
    ctx.ui.setWidget(
      probeKey,
      (tui, theme) => {
        attachSplitPane(tui, theme);
        // Remove the empty probe widget on next tick so no extra layout row is consumed.
        queueMicrotask(() => ctx.ui.setWidget(probeKey, undefined));
        return { invalidate() {}, render: () => [] };
      },
      { placement: "belowEditor" },
    );
  };

  const refreshAndNotify = (ctx: ExtensionContext, msg?: string) => {
    ensureMounted(ctx);
    if (mountedTui) {
      updateSplitWidths();
      mountedTui.requestRender(true);
    } else if (ctx.hasUI && ctx.mode === "tui" && store.isOpen()) {
      ctx.ui.notify("右侧分屏需要 fullscreen TUI 模式（默认模式，或使用 --tui-mode fullscreen）。", "warning");
      return;
    }
    if (msg && ctx.hasUI) ctx.ui.notify(msg, "info");
  };

  pi.registerCommand("rwkv-panel", {
    description: "控制右侧 RWKV Inspector 面板 (on|off|toggle|all|tools|diff|subagents|width <25-60>|clear)",
    handler: async (rawArgs, ctx) => {
      const parts = (rawArgs ?? "").trim().toLowerCase().split(/\s+/).filter(Boolean);
      const cmd = parts[0] ?? "toggle";
      if (cmd === "on" || cmd === "open" || cmd === "show") {
        store.setOpen(true);
        refreshAndNotify(ctx, `已打开右侧 RWKV Inspector（宽屏 >=${MIN_SPLIT_WIDTH} 列自动并排显示）。`);
      } else if (cmd === "off" || cmd === "close" || cmd === "hide") {
        store.setOpen(false);
        refreshAndNotify(ctx, "已折叠右侧 RWKV Inspector（输入 /rwkv-panel 或按 Ctrl+\\ 重新打开）。");
      } else if (cmd === "toggle") {
        const nowOpen = store.toggleOpen();
        refreshAndNotify(ctx, nowOpen ? "已打开右侧 RWKV Inspector。" : "已折叠右侧 RWKV Inspector。");
      } else if (cmd === "all" || cmd === "1" || cmd === "flow") {
        store.setOpen(true);
        store.setTab("all");
        bodyScroll?.scrollToEnd();
        refreshAndNotify(ctx);
      } else if (cmd === "tools" || cmd === "2" || cmd === "args") {
        store.setOpen(true);
        store.setTab("tools");
        bodyScroll?.scrollToEnd();
        refreshAndNotify(ctx);
      } else if (cmd === "diff" || cmd === "3" || cmd === "changes") {
        store.setOpen(true);
        store.setTab("diff");
        bodyScroll?.scrollToEnd();
        refreshAndNotify(ctx);
      } else if (cmd === "subagents" || cmd === "sub" || cmd === "4") {
        store.setOpen(true);
        store.setTab("subagents");
        bodyScroll?.scrollToEnd();
        refreshAndNotify(ctx);
      } else if (cmd === "width" && parts[1]) {
        const pct = Number(parts[1]);
        if (!Number.isFinite(pct) || pct < 25 || pct > 60) {
          ctx.ui.notify("用法: /rwkv-panel width <25-60>（右侧面板占比百分比）。", "warning");
          return;
        }
        store.setOpen(true);
        store.setRightPct(pct);
        refreshAndNotify(ctx, `右侧 RWKV Inspector 宽度已调整为 ${store.getRightPct()}%。`);
      } else if (cmd === "clear" || cmd === "reset") {
        store.clearHistory();
        refreshAndNotify(ctx, "已清空右侧 RWKV Inspector 历史记录。");
      } else {
        ctx.ui.notify("用法: /rwkv-panel [on|off|toggle|all|tools|diff|subagents|width <25-60>|clear]", "info");
      }
    },
  });

  if (typeof pi.registerShortcut === "function") {
    pi.registerShortcut("ctrl+\\", {
      description: "切换右侧 RWKV Inspector 面板显示/隐藏",
      handler: (ctx) => {
        store.toggleOpen();
        refreshAndNotify(ctx);
      },
    });

    const bindTabShortcut = (key: "alt+1" | "alt+2" | "alt+3" | "alt+4", tab: InspectorTab, label: string) => {
      pi.registerShortcut(key, {
        description: `右侧 RWKV Inspector 切换至 ${label}`,
        handler: (ctx) => {
          store.setOpen(true);
          store.setTab(tab);
          bodyScroll?.scrollToEnd();
          refreshAndNotify(ctx);
        },
      });
    };
    bindTabShortcut("alt+1", "all", "1 过程流");
    bindTabShortcut("alt+2", "tools", "2 工具&参数");
    bindTabShortcut("alt+3", "diff", "3 改动Diff");
    bindTabShortcut("alt+4", "subagents", "4 子Agent");
  }

  pi.on("session_start", (_event, ctx) => {
    if (ctx.model) store.setActiveModel(ctx.model.id, ctx.model.provider);
    ensureMounted(ctx);
  });

  pi.on("model_select", (event, ctx) => {
    const m = (event as { model?: { id?: string; provider?: string } }).model ?? ctx.model;
    if (m?.id) store.setActiveModel(m.id, m.provider);
  });

  pi.on("agent_start", (_event, ctx) => {
    ensureMounted(ctx);
    store.onAgentStart();
  });

  pi.on("agent_end", () => {
    store.onAgentEnd();
  });

  pi.on("message_start", (event) => {
    store.onMessageStart((event.message as any)?.role);
  });

  pi.on("message_update", (event) => {
    const ame = event.assistantMessageEvent as any;
    if (ame?.type === "thinking_delta" && typeof ame.delta === "string") {
      store.onThinkingDelta(ame.delta);
    }
  });

  pi.on("message_end", (event) => {
    store.onMessageEnd(event.message);
  });

  pi.on("tool_call", (event) => {
    store.capturePreEdit(event.toolCallId, event.toolName, (event as any).input);
  });

  pi.on("tool_execution_start", (event, ctx) => {
    const actor = resolveInspectorActor(ctx.model, event.toolName);
    store.onToolStart(event.toolCallId, event.toolName, event.args, actor);
  });

  pi.on("tool_execution_end", (event, ctx) => {
    const actor = resolveInspectorActor(ctx.model, event.toolName);
    store.onToolEnd(event.toolCallId, event.toolName, event.result, event.isError, event.durationMs, actor);
  });

  pi.on("session_shutdown", () => {
    unsubscribeStore?.();
    unsubscribeStore = undefined;
    if (mountedTui && originalLayoutRoot && isViewportTUI(mountedTui)) {
      const rawTui = mountedTui as TUI & { layoutRoot?: Component; setLayoutRoot(c: Component | undefined): void };
      if (rawTui.layoutRoot === splitRoot) {
        rawTui.setLayoutRoot(originalLayoutRoot);
      }
    }
    mountedTui = undefined;
    splitRoot = undefined;
  });

  return store;
}
