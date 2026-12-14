/**
 * DSH `auto-fold` v2 Context Management & Folded-Read Guard (`RWKV_HISTORY_MODE=auto-fold`, default).
 *
 * Ports `dsh-rwkv-plugin` (`docs/context-modes.md`, `fold-window.ts`, `fold-pairs.ts`,
 * `folded-read-guard.ts`) to Pi's OpenAI message wire while preserving:
 * - 100% untouched single-turn fast-path below `budgetTokens` (13,500 RWKV tokens);
 * - Immediate prior-turn compaction (`backboneMaxTokens = 2,000`) with modified-file & spill summary;
 * - Hysteresis batch in-place observation masking (`13,500 -> 9,000` tokens, `< 250` tok exempt,
 *   keeping the latest `3` tool pairs intact so steps within `9k..13.5k` stay 100% append-only);
 * - `14,500`-token hard-cap safety valve (strip older `<think>`, then stage-archive oldest pairs);
 * - Session/workspace `foldedUnreadPaths` registry connecting `loop-guard.ts` (`isFileUnseen`)
 *   and `tolerant-tools.ts` (`folded-read-guard`).
 */
import { isToolErrorObservation } from "./loop-guard.js";
import { object } from "./tasks.js";
import { estimateRwkvTokens } from "./worklist.js";

export const DEFAULT_AUTOFOLD_BUDGET_TOKENS = 13500;
export const DEFAULT_AUTOFOLD_TARGET_TOKENS = 9000;
export const DEFAULT_AUTOFOLD_HARD_CAP_TOKENS = 14500;
export const DEFAULT_AUTOFOLD_BACKBONE_MAX_TOKENS = 2000;
export const DEFAULT_AUTOFOLD_KEEP_RECENT_PAIRS = 3;
export const DEFAULT_AUTOFOLD_EXEMPT_RESULT_TOKENS = 250;
export const FOLDED_OUTPUT_MARKER = "[Old ";

const MAX_PRIOR_TURN_LAST_RESULT_CHARS = 1500;
const POST_EDIT_WINDOW_RE = /\n(?:\[[^\][\r\n]+? (?:lines? \d+(?:-\d+)?(?:\s+of\s+\d+)?|is now empty)\]|===\s+[^\r\n]+?\s+\(lines \d+-\d+ of \d+\)\s+===)(?:\n[\s\S]*)?$/;

const READ_TOOLS = new Set(["read", "read_file"]);
const WRITE_TOOLS = new Set(["edit", "edit_file", "write", "write_file"]);
const TRACKED_FILE_TOOLS = new Set(["read", "read_file", "edit", "edit_file", "write", "write_file"]);

const SPILL_LOCATOR_PATTERNS: readonly RegExp[] = [
  /Full formatted result stored at:\s*([^\s)\]]+)/,
  /Full output saved at:\s*([^\s)\]]+)/,
  /完整全文已保存至\s*([^\s（)\]]+)/,
  /Saved at:\s*([^\s)\]]+)/,
];

/** Extract a saved spill file path from a tool result text, if present. */
export function extractSpillLocator(text: string): string | undefined {
  for (const re of SPILL_LOCATOR_PATTERNS) {
    const match = re.exec(text);
    if (match?.[1] && match[1].trim() !== "") {
      return match[1].trim().replace(/[.,;:]+$/, "");
    }
  }
  return undefined;
}

type OpenAIMessage = Record<string, any>;

interface ToolCallEntry {
  readonly id: string;
  readonly name: string;
  readonly args: Record<string, unknown>;
}

interface AutoFoldGroup {
  readonly kind: "user" | "final_assistant" | "tool_group";
  readonly messages: OpenAIMessage[];
  readonly calls: ToolCallEntry[];
  readonly ok: boolean;
}

function messageText(content: unknown): string {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => (object(part) && typeof part.text === "string" ? part.text : ""))
      .filter(Boolean)
      .join("\n");
  }
  return "";
}

function isErrorText(text: string): boolean {
  return isToolErrorObservation(text.trim());
}

export function normalizeTrackedPath(raw: unknown, cwd?: string): string | undefined {
  if (typeof raw !== "string") return undefined;
  let clean = raw.trim().replace(/^@/, "").replaceAll("\\", "/");
  if (!clean) return undefined;
  if (cwd) {
    const normCwd = cwd.replaceAll("\\", "/").replace(/\/+$/, "");
    if (normCwd && normCwd !== "/" && clean.startsWith(`${normCwd}/`)) {
      clean = clean.slice(normCwd.length + 1);
    }
  }
  clean = clean.replace(/^\/workspace\//, "").replace(/^\.\//, "").replace(/\/+$/, "");
  return clean || undefined;
}

function pathOfArgs(args: Record<string, unknown>, cwd?: string): string | undefined {
  return normalizeTrackedPath(
    args.path ?? args.file_path ?? args.filepath ?? args.filePath ?? args.filename ?? args.file,
    cwd,
  );
}

function extractToolCalls(msg: OpenAIMessage): ToolCallEntry[] {
  const rawCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
  const out: ToolCallEntry[] = [];
  for (const call of rawCalls) {
    if (!object(call)) continue;
    const fn = object(call.function) ? call.function : call;
    const name = typeof fn.name === "string" ? fn.name : "";
    let args: Record<string, unknown> = {};
    if (typeof fn.arguments === "string") {
      try {
        const parsed = JSON.parse(fn.arguments);
        if (object(parsed)) args = parsed;
      } catch {
        args = {};
      }
    } else if (object(fn.arguments)) {
      args = fn.arguments;
    }
    out.push({ id: typeof call.id === "string" ? call.id : "", name, args });
  }
  return out;
}

function renderSingleMessageEstimate(msg: OpenAIMessage): string {
  if (msg.role === "system") return `System: ${messageText(msg.content)}\n\n`;
  if (msg.role === "user") return `User: ${messageText(msg.content)}\n\n`;
  if (msg.role === "tool") return `User: <tool_response>\n${messageText(msg.content)}\n</tool_response>\n\n`;
  if (msg.role === "assistant") {
    const reasoning = messageText(msg.reasoning_content ?? msg.reasoning);
    const body = messageText(msg.content);
    const calls = extractToolCalls(msg)
      .map((c) => `<tool_call>${JSON.stringify({ name: c.name, arguments: c.args })}</tool_call>`)
      .join("\n");
    return `Assistant: <think>${reasoning}</think>\n${[body, calls].filter(Boolean).join("\n")}\n\n`;
  }
  return "";
}

function parseAutoFoldGroups(slice: readonly OpenAIMessage[]): AutoFoldGroup[] {
  const groups: AutoFoldGroup[] = [];
  let i = 0;
  while (i < slice.length) {
    const msg = slice[i]!;
    if (msg.role === "assistant" && Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
      const calls = extractToolCalls(msg);
      const pending = new Set(calls.map((c) => c.id).filter(Boolean));
      const groupMsgs: OpenAIMessage[] = [msg];
      let j = i + 1;
      let allOk = true;
      while (j < slice.length && slice[j]!.role === "tool") {
        const rawTool = slice[j]!;
        groupMsgs.push(rawTool);
        if (typeof rawTool.tool_call_id === "string") pending.delete(rawTool.tool_call_id);
        if (rawTool.isError === true || isErrorText(messageText(rawTool.content))) allOk = false;
        j++;
        if (pending.size === 0 && (j >= slice.length || slice[j]!.role !== "tool")) break;
      }
      groups.push({ kind: "tool_group", messages: groupMsgs, calls, ok: allOk });
      i = j;
      continue;
    }
    if (msg.role === "assistant") {
      groups.push({ kind: "final_assistant", messages: [msg], calls: [], ok: true });
    } else {
      groups.push({ kind: "user", messages: [msg], calls: [], ok: true });
    }
    i++;
  }
  return groups;
}

function stripMessagesReasoning(messages: readonly OpenAIMessage[]): OpenAIMessage[] {
  return messages.map((msg, idx) => {
    if (idx !== 0 || msg.role !== "assistant") return msg;
    const copy = { ...msg };
    const hadReasoning = copy.reasoning_content !== undefined || copy.reasoning !== undefined;
    delete copy.reasoning;
    if (Array.isArray(copy.tool_calls) && copy.tool_calls.length > 0 && hadReasoning) {
      copy.reasoning_content = "";
    } else {
      delete copy.reasoning_content;
    }
    return copy;
  });
}

function appendNoteToUserMessage(msg: OpenAIMessage, noteText: string): OpenAIMessage {
  const existing = messageText(msg.content).trimEnd();
  return { ...msg, role: "user", content: existing ? `${existing}\n\n${noteText}` : noteText };
}

function collectGroupModifiedFiles(groups: readonly AutoFoldGroup[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const g of groups) {
    if (g.kind !== "tool_group" || !g.ok) continue;
    for (const c of g.calls) {
      if (!WRITE_TOOLS.has(c.name)) continue;
      const fp = pathOfArgs(c.args);
      if (fp && !seen.has(fp)) {
        seen.add(fp);
        out.push(fp);
      }
    }
  }
  return out;
}

export function collectSavedSpillEntries(
  groups: readonly { readonly calls: readonly ToolCallEntry[]; readonly messages: readonly OpenAIMessage[] }[],
  maxEntries = 12,
): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const g of groups) {
    const toolMsgs = g.messages.filter((m) => m.role === "tool");
    const byId = new Map<string, OpenAIMessage>();
    for (const r of toolMsgs) {
      if (typeof r.tool_call_id === "string" && r.tool_call_id) byId.set(r.tool_call_id, r);
    }
    for (let idx = 0; idx < g.calls.length; idx++) {
      const call = g.calls[idx]!;
      const res = (call.id ? byId.get(call.id) : undefined) ?? toolMsgs[idx];
      if (!res) continue;
      const savedAt = extractSpillLocator(messageText(res.content));
      if (!savedAt || seen.has(savedAt)) continue;
      seen.add(savedAt);
      const rawTarget = call.args.url ?? call.args.path ?? call.args.file_path ?? call.args.command;
      const label = typeof rawTarget === "string" && rawTarget.trim() !== ""
        ? rawTarget.trim().replace(/\s+/g, " ").slice(0, 72)
        : "";
      out.push(label ? `${label} -> ${savedAt}` : savedAt);
      if (out.length >= maxEntries) return out;
    }
  }
  return out;
}

function maskToolGroupInPlace(
  group: AutoFoldGroup,
  count: (text: string) => number,
): OpenAIMessage[] {
  const callById = new Map<string, ToolCallEntry>();
  for (const c of group.calls) {
    if (c.id) callById.set(c.id, c);
  }
  let toolIdx = 0;
  return group.messages.map((msg) => {
    if (msg.role !== "tool") return msg;
    const call = (typeof msg.tool_call_id === "string" ? callById.get(msg.tool_call_id) : undefined) ?? group.calls[toolIdx];
    toolIdx++;
    if (!call) return msg;
    const raw = messageText(msg.content);
    if (raw.startsWith(FOLDED_OUTPUT_MARKER)) return msg;
    const lineCount = raw === "" ? 0 : raw.split("\n").length;
    const tokCount = count(raw);
    const rawTarget = call.args.path ?? call.args.file_path ?? call.args.url ?? call.args.pattern ?? call.args.command ?? call.args.query;
    const target = typeof rawTarget === "string" && rawTarget.trim() !== ""
      ? rawTarget.trim().replace(/\s+/g, " ").slice(0, 72)
      : "";
    const failed = msg.isError === true || isErrorText(raw);
    let exitInfo = "";
    if (call.name === "bash") {
      const m = /(?:exit code[:\s]+|exited with code )(\d+)/i.exec(raw);
      if (m) exitInfo = `, exit ${m[1]}`;
      else if (failed) exitInfo = ", error";
    } else if (failed) {
      exitInfo = ", error";
    }
    const savedAt = extractSpillLocator(raw);
    const details = target ? `${target}, ${lineCount} lines, ${tokCount} tokens` : `${lineCount} lines, ${tokCount} tokens`;
    const tailHint = savedAt
      ? `; full output saved at: ${savedAt}]`
      : "; re-read if exact content is needed before edit]";
    return {
      ...msg,
      content: `${FOLDED_OUTPUT_MARKER}${call.name} output omitted (${details})${exitInfo}${tailHint}`,
    };
  });
}

function foldCompletedPriorTurnCompact(
  groups: readonly AutoFoldGroup[],
  supersededPaths: ReadonlySet<string>,
): OpenAIMessage[] {
  const toolGroups = groups.filter((g) => g.kind === "tool_group");
  if (toolGroups.length === 0) {
    return groups.flatMap((g) => (g.kind === "final_assistant" ? stripMessagesReasoning(g.messages) : g.messages));
  }
  const hasFinal = groups.some((g) => g.kind === "final_assistant");
  // Always retain `lastTool` (matching DSH `foldCompletedTurn` & `epoch.ts`) so subsequent turns retain
  // concrete workspace context and tool-calling shape while folding all earlier steps into a 1-line summary.
  const lastTool = [...toolGroups].reverse().find((g) => g.ok) ?? toolGroups.at(-1)!;
  const earlierTools = toolGroups.filter((g) => g !== lastTool);
  const modified = collectGroupModifiedFiles(earlierTools);
  const saved = collectSavedSpillEntries(earlierTools);
  const noteParts: string[] = [];
  if (modified.length > 0) noteParts.push(`modified: ${modified.join(", ")}`);
  if (saved.length > 0) noteParts.push(`saved outputs: ${saved.join(", ")}`);
  const summaryNote = earlierTools.length > 0
    ? (noteParts.length > 0
        ? `[Prior-turn workspace summary (${earlierTools.length} earlier step${earlierTools.length === 1 ? "" : "s"}) — ${noteParts.join("; ")}. Re-read any file before editing.]`
        : `[Prior-turn workspace summary: ${earlierTools.length} earlier tool step${earlierTools.length === 1 ? "" : "s"} folded.]`)
    : undefined;

  const out: OpenAIMessage[] = [];
  let noteMerged = false;
  for (const g of groups) {
    if (g.kind === "user") {
      if (!noteMerged && summaryNote && g.messages.length > 0) {
        out.push(appendNoteToUserMessage(g.messages[0]!, summaryNote), ...g.messages.slice(1));
        noteMerged = true;
      } else {
        out.push(...g.messages);
      }
    } else if (g.kind === "final_assistant") {
      out.push(...stripMessagesReasoning(g.messages));
    } else if (g === lastTool) {
      if (!noteMerged && summaryNote) {
        out.push({ role: "user", content: summaryNote });
        noteMerged = true;
      }
      const callById = new Map(g.calls.filter((c) => c.id).map((c) => [c.id, c]));
      let tIdx = 0;
      const compacted = stripMessagesReasoning(g.messages).map((msg) => {
        if (msg.role !== "tool") return msg;
        const call = (typeof msg.tool_call_id === "string" ? callById.get(msg.tool_call_id) : undefined) ?? g.calls[tIdx++];
        let raw = messageText(msg.content);
        const fp = call ? pathOfArgs(call.args) : undefined;
        if (fp && supersededPaths.has(fp) && call) {
          if (WRITE_TOOLS.has(call.name) && POST_EDIT_WINDOW_RE.test(raw)) {
            raw = `${raw.replace(POST_EDIT_WINDOW_RE, "").trimEnd()} [superseded code window folded]`;
          } else if (READ_TOOLS.has(call.name)) {
            raw = `[Read ${fp} folded: file was modified in a later turn; call read if current lines are needed.]`;
          }
        }
        if (hasFinal && raw.length > MAX_PRIOR_TURN_LAST_RESULT_CHARS && !raw.trim().startsWith("{") && !raw.trim().startsWith("[")) {
          raw = `${raw.slice(0, 1050)}\n...(prior-turn output folded)...\n${raw.slice(raw.length - 380)}`;
        }
        return raw === msg.content ? msg : { ...msg, content: raw };
      });
      out.push(...compacted);
    }
  }
  return out;
}

export interface FoldAutoFoldOptions {
  readonly budgetTokens?: number;
  readonly targetTokens?: number;
  readonly hardCapTokens?: number;
  readonly backboneMaxTokens?: number;
  readonly keepRecentPairs?: number;
  readonly exemptResultTokens?: number;
  readonly countTokens?: (text: string) => number;
}

export interface FoldAutoFoldResult {
  readonly request: Record<string, unknown>;
  readonly promptTokens: number;
  readonly folded: boolean;
  readonly maskedCount: number;
  readonly archivedCount: number;
}

/** Shared by runtime folding and configuration diagnostics. */
export function autoFoldThresholds(options: FoldAutoFoldOptions = {}) {
  const budgetTokens = options.budgetTokens ?? DEFAULT_AUTOFOLD_BUDGET_TOKENS;
  const targetTokens = Math.min(
    budgetTokens,
    options.targetTokens ?? Math.round((budgetTokens * DEFAULT_AUTOFOLD_TARGET_TOKENS) / DEFAULT_AUTOFOLD_BUDGET_TOKENS),
  );
  const hardCapTokens = Math.max(
    budgetTokens,
    options.hardCapTokens ?? (budgetTokens + (DEFAULT_AUTOFOLD_HARD_CAP_TOKENS - DEFAULT_AUTOFOLD_BUDGET_TOKENS)),
  );
  return { budgetTokens, targetTokens, hardCapTokens };
}

export function foldAutoFoldRequest(
  request: Record<string, unknown>,
  options: FoldAutoFoldOptions = {},
): FoldAutoFoldResult {
  const count = options.countTokens ?? estimateRwkvTokens;
  const rawMessages = Array.isArray(request.messages) ? (request.messages as OpenAIMessage[]) : [];
  const rawTools = Array.isArray(request.tools) ? request.tools : [];
  const { budgetTokens, targetTokens, hardCapTokens } = autoFoldThresholds(options);
  const backboneMaxTokens = options.backboneMaxTokens ?? DEFAULT_AUTOFOLD_BACKBONE_MAX_TOKENS;
  const keepRecentPairs = Math.max(1, options.keepRecentPairs ?? DEFAULT_AUTOFOLD_KEEP_RECENT_PAIRS);
  const exemptResultTokens = Math.max(0, options.exemptResultTokens ?? DEFAULT_AUTOFOLD_EXEMPT_RESULT_TOKENS);

  const systemMessages: OpenAIMessage[] = [];
  const conversation: OpenAIMessage[] = [];
  for (const msg of rawMessages) {
    if (msg.role === "system") systemMessages.push(msg);
    else conversation.push(msg);
  }

  const toolsHeaderTokens = rawTools.length > 0 ? count(`Tools:\n${JSON.stringify(rawTools)}\n`) + 45 : 0;
  const tokCache = new WeakMap<OpenAIMessage, number>();
  const msgTokens = (m: OpenAIMessage): number => {
    const hit = tokCache.get(m);
    if (hit !== undefined) return hit;
    const v = count(renderSingleMessageEstimate(m));
    tokCache.set(m, v);
    return v;
  };
  const listTokens = (msgs: readonly OpenAIMessage[]) => msgs.reduce((s, m) => s + msgTokens(m), 0);
  const systemTokens = listTokens(systemMessages) + toolsHeaderTokens;

  const userIndices: number[] = [];
  for (let i = 0; i < conversation.length; i++) {
    if (conversation[i]!.role === "user") userIndices.push(i);
  }
  if (userIndices.length === 0) {
    return { request, promptTokens: systemTokens + listTokens(conversation), folded: false, maskedCount: 0, archivedCount: 0 };
  }

  const parsedPriors: AutoFoldGroup[][] = [];
  const priorModified: Set<string>[] = [];
  for (let t = 0; t < userIndices.length - 1; t++) {
    const from = t === 0 ? 0 : userIndices[t]!;
    const to = userIndices[t + 1]!;
    const groups = parseAutoFoldGroups(conversation.slice(from, to));
    parsedPriors.push(groups);
    priorModified.push(new Set(collectGroupModifiedFiles(groups)));
  }
  const priorTurns: OpenAIMessage[][] = [];
  for (let t = 0; t < parsedPriors.length; t++) {
    const superseded = new Set<string>();
    for (let t2 = t + 1; t2 < priorModified.length; t2++) {
      for (const fp of priorModified[t2]!) superseded.add(fp);
    }
    priorTurns.push(foldCompletedPriorTurnCompact(parsedPriors[t]!, superseded));
  }
  let priorTokens = priorTurns.reduce((s, turn) => s + listTokens(turn), 0);
  while (priorTurns.length > 0 && priorTokens > backboneMaxTokens) {
    const dropped = priorTurns.shift()!;
    priorTokens -= listTokens(dropped);
  }
  const priorFlat = priorTurns.flat();

  const activeStart = userIndices.length === 1 ? 0 : userIndices[userIndices.length - 1]!;
  const activeGroups = parseAutoFoldGroups(conversation.slice(activeStart));
  const toolGroups = activeGroups.filter((g) => g.kind === "tool_group");

  const fullTok = new Map<AutoFoldGroup, number>();
  const resultOnlyTok = new Map<AutoFoldGroup, number>();
  for (const g of activeGroups) {
    fullTok.set(g, listTokens(g.messages));
    if (g.kind === "tool_group") {
      resultOnlyTok.set(
        g,
        g.messages.filter((m) => m.role === "tool").reduce((s, m) => s + count(messageText(m.content)), 0),
      );
    }
  }

  const rawActiveTokens = activeGroups.reduce((s, g) => s + (fullTok.get(g) ?? 0), 0);
  if (userIndices.length === 1 && systemTokens + rawActiveTokens <= budgetTokens) {
    return { request, promptTokens: systemTokens + rawActiveTokens, folded: false, maskedCount: 0, archivedCount: 0 };
  }

  const maskedCache = new Map<AutoFoldGroup, { msgs: OpenAIMessage[]; tok: number }>();
  const getMasked = (g: AutoFoldGroup) => {
    const hit = maskedCache.get(g);
    if (hit) return hit;
    const msgs = maskToolGroupInPlace(g, count);
    const val = { msgs, tok: listTokens(msgs) };
    maskedCache.set(g, val);
    return val;
  };

  const maskedSet = new Set<AutoFoldGroup>();
  const clearedReasoning = new Set<AutoFoldGroup>();
  let archivedCount = 0;

  const assemble = (endToolCount: number, includeFinal: boolean): { messages: OpenAIMessage[]; tokens: number } => {
    const subTools = toolGroups.slice(0, endToolCount);
    const archivedTools = subTools.slice(0, archivedCount);
    const keptToolSet = new Set(subTools.slice(archivedCount));

    let archiveNote: string | undefined;
    if (archivedTools.length > 0) {
      const modFiles = collectGroupModifiedFiles(archivedTools);
      const savedOut = collectSavedSpillEntries(archivedTools);
      const filePart = modFiles.length > 0 ? modFiles.join(", ") : "none";
      const savedPart = savedOut.length > 0 ? `; saved outputs: ${savedOut.join(", ")}` : "";
      archiveNote = `[Stage archive — earlier steps in this turn modified: ${filePart}${savedPart}; ${archivedTools.length} steps archived. Re-read any file before editing.]`;
    }

    const out: OpenAIMessage[] = [];
    let tok = systemTokens + priorTokens;
    let archiveMerged = false;

    for (const g of activeGroups) {
      if (g.kind === "user") {
        if (!archiveMerged && archiveNote && g.messages.length > 0) {
          const mergedFirst = appendNoteToUserMessage(g.messages[0]!, archiveNote);
          const rest = g.messages.slice(1);
          out.push(mergedFirst, ...rest);
          tok += listTokens([mergedFirst, ...rest]);
          archiveMerged = true;
        } else {
          out.push(...g.messages);
          tok += fullTok.get(g) ?? 0;
        }
        continue;
      }
      if (g.kind === "final_assistant") {
        if (includeFinal) {
          out.push(...g.messages);
          tok += fullTok.get(g) ?? 0;
        }
        continue;
      }
      if (!keptToolSet.has(g)) continue;
      if (!archiveMerged && archiveNote) {
        const noteMsg: OpenAIMessage = { role: "user", content: archiveNote };
        out.push(noteMsg);
        tok += msgTokens(noteMsg);
        archiveMerged = true;
      }
      const baseMsgs = maskedSet.has(g) ? getMasked(g).msgs : g.messages;
      const finalMsgs = clearedReasoning.has(g) ? stripMessagesReasoning(baseMsgs) : baseMsgs;
      out.push(...finalMsgs);
      tok += listTokens(finalMsgs);
    }
    return { messages: out, tokens: tok };
  };

  for (let k = 0; k < toolGroups.length; k++) {
    let cur = assemble(k + 1, false);
    if (cur.tokens > budgetTokens) {
      const maskLimit = (k + 1) - keepRecentPairs;
      let changed = false;
      for (let pIdx = archivedCount; pIdx < maskLimit; pIdx++) {
        if (cur.tokens <= targetTokens) break;
        const g = toolGroups[pIdx]!;
        if (maskedSet.has(g)) continue;
        if ((resultOnlyTok.get(g) ?? 0) < exemptResultTokens) continue;
        const saved = (fullTok.get(g) ?? 0) - getMasked(g).tok;
        if (saved <= 0) continue;
        maskedSet.add(g);
        cur.tokens -= saved;
        changed = true;
      }
      if (changed) cur = assemble(k + 1, false);
    }
    if (cur.tokens > hardCapTokens) {
      for (let pIdx = archivedCount; pIdx <= k; pIdx++) {
        if (cur.tokens <= hardCapTokens) break;
        const g = toolGroups[pIdx]!;
        if (!clearedReasoning.has(g) && Boolean(messageText(g.messages[0]?.reasoning_content ?? g.messages[0]?.reasoning))) {
          clearedReasoning.add(g);
          cur = assemble(k + 1, false);
        }
      }
      while (cur.tokens > hardCapTokens && (k + 1 - archivedCount) > 1) {
        const dropped = toolGroups[archivedCount]!;
        archivedCount++;
        maskedSet.delete(dropped);
        cur = assemble(k + 1, false);
      }
    }
  }

  const hasFinal = activeGroups.some((g) => g.kind === "final_assistant");
  const finalBuilt = assemble(toolGroups.length, hasFinal);
  return {
    request: { ...request, messages: [...systemMessages, ...priorFlat, ...finalBuilt.messages] },
    promptTokens: finalBuilt.tokens,
    folded: userIndices.length > 1 || maskedSet.size > 0 || archivedCount > 0 || clearedReasoning.size > 0,
    maskedCount: maskedSet.size,
    archivedCount,
  };
}

// ---------------------------------------------------------------------------------------------
// Folded-Read Guard & Unseen-File Registry (shared across auto-fold, epoch, worklist, working-set)

const MAX_TRACKED_SESSIONS = 512;
const foldedUnreadByKey = new Map<string, Set<string>>();

/**
 * Computes files whose earlier `read` / `write` / `edit` output existed in `rawMessages`,
 * was folded or masked out in `foldedMessages`, and has NO unmasked `read` (or unmasked
 * post-edit code window) remaining in `foldedMessages`.
 */
export function computeFoldedUnreadPaths(
  rawMessages: readonly OpenAIMessage[],
  foldedMessages: readonly OpenAIMessage[],
  cwd?: string,
): string[] {
  if (rawMessages === foldedMessages) return [];

  const collectCallsWithResults = (msgs: readonly OpenAIMessage[]) => {
    const callById = new Map<string, ToolCallEntry>();
    const entries: { call: ToolCallEntry; text: string; failed: boolean }[] = [];
    for (const m of msgs) {
      if (m?.role === "assistant" && Array.isArray(m.tool_calls)) {
        for (const c of extractToolCalls(m)) {
          if (c.id) callById.set(c.id, c);
        }
      } else if (m?.role === "tool" && typeof m.tool_call_id === "string") {
        const call = callById.get(m.tool_call_id);
        if (!call) continue;
        const text = messageText(m.content);
        entries.push({ call, text, failed: m.isError === true || isErrorText(text) });
      }
    }
    return entries;
  };

  const rawEntries = collectCallsWithResults(rawMessages);
  const foldedEntries = collectCallsWithResults(foldedMessages);

  const rawContentByCallId = new Map<string, string>();
  const everObservedPaths = new Set<string>();
  for (const e of rawEntries) {
    if (e.failed || !TRACKED_FILE_TOOLS.has(e.call.name)) continue;
    const fp = pathOfArgs(e.call.args, cwd);
    if (!fp) continue;
    everObservedPaths.add(fp);
    if (e.call.id) rawContentByCallId.set(e.call.id, e.text);
  }
  if (everObservedPaths.size === 0) return [];

  const visibleFreshPaths = new Set<string>();
  const survivedCallIds = new Set<string>();
  for (const e of foldedEntries) {
    if (e.failed || !TRACKED_FILE_TOOLS.has(e.call.name)) continue;
    const fp = pathOfArgs(e.call.args, cwd);
    if (!fp) continue;
    const isMasked = e.text.startsWith(FOLDED_OUTPUT_MARKER)
      || e.text.startsWith("[Earlier read of ")
      || e.text.startsWith("[Read ")
      || e.text.includes("[superseded code window folded]");
    if (!isMasked) {
      if (e.call.id) survivedCallIds.add(e.call.id);
      if (READ_TOOLS.has(e.call.name) || (WRITE_TOOLS.has(e.call.name) && POST_EDIT_WINDOW_RE.test(e.text))) {
        visibleFreshPaths.add(fp);
      }
    }
  }

  const foldedOutPaths = new Set<string>();
  for (const e of rawEntries) {
    if (e.failed || !TRACKED_FILE_TOOLS.has(e.call.name)) continue;
    const fp = pathOfArgs(e.call.args, cwd);
    if (!fp) continue;
    const rawText = e.call.id ? rawContentByCallId.get(e.call.id) : undefined;
    if (!e.call.id || !survivedCallIds.has(e.call.id) || rawText === undefined) {
      foldedOutPaths.add(fp);
    }
  }

  const unread: string[] = [];
  for (const fp of foldedOutPaths) {
    if (!visibleFreshPaths.has(fp)) unread.push(fp);
  }
  return unread;
}

export function setFoldedUnreadPaths(key: string | undefined, paths: readonly string[]): void {
  if (!key) return;
  const cleanKey = key.replaceAll("\\", "/").replace(/\/+$/, "");
  if (!cleanKey) return;
  foldedUnreadByKey.delete(cleanKey);
  if (paths.length === 0) return;
  foldedUnreadByKey.set(cleanKey, new Set(paths));
  while (foldedUnreadByKey.size > MAX_TRACKED_SESSIONS) {
    const oldest = foldedUnreadByKey.keys().next().value;
    if (oldest === undefined) break;
    foldedUnreadByKey.delete(oldest);
  }
}

export function clearFoldedUnreadPath(keys: readonly (string | undefined)[], rawPath: unknown, cwd?: string): void {
  const norm = normalizeTrackedPath(rawPath, cwd);
  if (!norm) return;
  for (const key of keys) {
    if (!key) continue;
    const cleanKey = key.replaceAll("\\", "/").replace(/\/+$/, "");
    const set = foldedUnreadByKey.get(cleanKey);
    if (!set) continue;
    for (const entry of [...set]) {
      if (entry === norm || entry.endsWith(`/${norm}`) || norm.endsWith(`/${entry}`)) {
        set.delete(entry);
      }
    }
    if (set.size === 0) foldedUnreadByKey.delete(cleanKey);
  }
}

export function isFoldedUnreadPath(keys: readonly (string | undefined)[], rawPath: unknown, cwd?: string): boolean {
  const norm = normalizeTrackedPath(rawPath, cwd);
  if (!norm) return false;
  for (const key of keys) {
    if (!key) continue;
    const cleanKey = key.replaceAll("\\", "/").replace(/\/+$/, "");
    const set = foldedUnreadByKey.get(cleanKey);
    if (!set || set.size === 0) continue;
    for (const entry of set) {
      if (entry === norm || entry.endsWith(`/${norm}`) || norm.endsWith(`/${entry}`)) {
        return true;
      }
    }
  }
  return false;
}

export function foldedUnreadErrorMessage(displayPath: string, toolName: "edit" | "write" = "edit"): string {
  return `The earlier read output for ${displayPath} was folded out of the active context window. `
    + `Call read on ${displayPath} again to inspect its current content before calling ${toolName}.`;
}
