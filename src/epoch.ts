import { collectSavedSpillEntries } from "./auto-fold.js";
import { isToolErrorObservation } from "./loop-guard.js";
import { object } from "./tasks.js";
import { estimateRwkvTokens } from "./worklist.js";

export const DEFAULT_EPOCH_BUDGET_TOKENS = 12000;
export const DEFAULT_EPOCH_HARD_SLACK_TOKENS = 2800;
export const DEFAULT_EPOCH_BACKBONE_MAX_TOKENS = 4400;
export const DEFAULT_EPOCH_KEEP_RECENT_PAIRS = 2;
export const DEFAULT_EPOCH_MAX_RESULT_TOKENS = 2400;

const MAX_PINNED_UNEDITED_READ_TOKENS = 2200;
const MAX_PRIOR_TURN_LAST_RESULT_CHARS = 1600;

const READ_NAMES = new Set(["read", "read_file"]);
const SEARCH_NAMES = new Set(["grep", "find", "ls"]);
const WRITE_NAMES = new Set(["edit", "edit_file", "write", "write_file"]);

type OpenAIMessage = Record<string, any>;

interface ToolCallEntry {
  readonly id: string;
  readonly name: string;
  readonly args: Record<string, unknown>;
}

interface EpochGroup {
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

function isErrorResultText(text: string): boolean {
  return isToolErrorObservation(text.trim());
}

function cleanOneLine(text: string, maxLen = 96): string {
  const clean = text.trim().replace(/\s+/g, " ");
  return clean.length > maxLen ? `${clean.slice(0, maxLen - 3)}...` : clean;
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

function slimOversizedToolMessage(
  msg: OpenAIMessage,
  maxResultTokens: number,
  count: (text: string) => number,
): OpenAIMessage {
  if (msg.role !== "tool" || maxResultTokens <= 0) return msg;
  const raw = messageText(msg.content);
  if (!raw) return msg;
  const rawTokens = count(raw);
  if (rawTokens <= maxResultTokens) return msg;
  // Scale char budget by actual chars/token ratio (handles CJK ~1.04 chars/tok and dense JSON/UUIDs accurately).
  const noticeBudget = 48;
  const targetTokens = Math.max(200, maxResultTokens - noticeBudget);
  let maxChars = Math.max(400, Math.min(raw.length - 1, Math.floor(raw.length * (targetTokens / rawTokens))));
  const build = (chars: number): string => {
    const headChars = Math.floor(chars * 0.75);
    const tailChars = Math.max(0, chars - headChars);
    const omitted = raw.length - chars;
    return `${raw.slice(0, headChars)}\n\n[... ${omitted} characters omitted to preserve context sweet spot; use read with offset/limit or grep for specific lines ...]\n\n${raw.slice(raw.length - tailChars)}`;
  };
  let slimmed = build(maxChars);
  for (let iter = 0; iter < 3 && count(slimmed) > maxResultTokens && maxChars > 400; iter++) {
    maxChars = Math.max(400, Math.floor(maxChars * (targetTokens / Math.max(1, count(slimmed)))));
    slimmed = build(maxChars);
  }
  return { ...msg, content: slimmed };
}

function parseEpochGroups(
  slice: readonly OpenAIMessage[],
  maxResultTokens: number,
  count: (text: string) => number,
): EpochGroup[] {
  const groups: EpochGroup[] = [];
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
        const toolMsg = slimOversizedToolMessage(rawTool, maxResultTokens, count);
        groupMsgs.push(toolMsg);
        if (typeof rawTool.tool_call_id === "string") pending.delete(rawTool.tool_call_id);
        if (rawTool.isError === true || isErrorResultText(messageText(rawTool.content))) allOk = false;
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

const POST_EDIT_WINDOW_RE = /\n(?:\[[^\][\r\n]+? (?:lines? \d+(?:-\d+)?(?:\s+of\s+\d+)?|is now empty)\]|===\s+[^\r\n]+?\s+\(lines \d+-\d+ of \d+\)\s+===)(?:\n[\s\S]*)?$/;

function stripSupersededPostEditWindow(raw: string): string {
  if (!POST_EDIT_WINDOW_RE.test(raw)) return raw;
  return `${raw.replace(POST_EDIT_WINDOW_RE, "").trimEnd()} [superseded code window folded]`;
}

function stripMessagesReasoning(messages: readonly OpenAIMessage[]): OpenAIMessage[] {
  return messages.map((msg, idx) => {
    if (idx !== 0 || msg.role !== "assistant") return msg;
    const copy = { ...msg };
    const hadReasoning = copy.reasoning_content !== undefined || copy.reasoning !== undefined;
    delete copy.reasoning;
    // Preserve empty `reasoning_content: ""` on tool-call assistant turns so strict reasoning APIs
    // (e.g. DeepSeek thinking mode) accept the message while `renderPrompt` emits `<think></think>`.
    if (Array.isArray(copy.tool_calls) && copy.tool_calls.length > 0 && hadReasoning) {
      copy.reasoning_content = "";
    } else {
      delete copy.reasoning_content;
    }
    return copy;
  });
}

function stripGroupReasoning(group: EpochGroup): OpenAIMessage[] {
  return stripMessagesReasoning(group.messages);
}

function appendLedgerToUserMessage(msg: OpenAIMessage, ledgerText: string): OpenAIMessage {
  const existing = messageText(msg.content).trimEnd();
  return { ...msg, role: "user", content: existing ? `${existing}\n\n${ledgerText}` : ledgerText };
}

function pathOfArgs(args: Record<string, unknown>): string | undefined {
  const raw = args.path ?? args.file_path;
  return typeof raw === "string" && raw.trim() !== "" ? raw.trim().replace(/^\.\//, "") : undefined;
}

/**
 * Deterministic Ground-Truth State Ledger extracted from folded `(assistant + tool)` groups.
 */
export function buildOpenAIEpochStateLedger(
  groups: readonly EpochGroup[],
  header = "State Ledger (earlier steps folded)",
): OpenAIMessage {
  const modifiedByPath = new Map<string, string>();
  const inspected: string[] = [];
  const inspectedSeen = new Set<string>();
  const subagentSummaries: string[] = [];
  const webSummaries: string[] = [];
  const failedByKey = new Map<string, string>();
  const failedAnonymous: string[] = [];
  const recentBashByCmd = new Map<string, string>();
  let latestBash: string | undefined;
  let latestBashCmdKey: string | undefined;
  let bashRuns = 0;

  for (const group of groups) {
    const toolResults = group.messages.filter((m) => m.role === "tool");
    const resultById = new Map<string, OpenAIMessage>();
    for (const r of toolResults) {
      if (typeof r.tool_call_id === "string" && r.tool_call_id) resultById.set(r.tool_call_id, r);
    }
    for (let idx = 0; idx < group.calls.length; idx++) {
      const call = group.calls[idx]!;
      const resMsg = (call.id ? resultById.get(call.id) : undefined) ?? toolResults[idx];
      const resText = resMsg ? messageText(resMsg.content) : "";
      const callFailed = resMsg
        ? (resMsg.isError === true || isErrorResultText(resText))
        : !group.ok;
      const filePath = pathOfArgs(call.args);

      if (call.name === "bash") {
        bashRuns++;
        const rawCmd = String(call.args.command ?? "");
        const cmdKey = rawCmd.trim();
        const cmd = cleanOneLine(rawCmd, 80);
        const exitMatch = /(?:exit code[:\s]+|exited with code )(\d+)/i.exec(resText);
        const exitCode = exitMatch ? exitMatch[1]! : (callFailed ? "1" : "0");
        const bodyLines = resText
          .split("\n")
          .map((l) => l.trim())
          .filter((l) => l !== "" && !/^(?:\[?exit code|Command exited with code)/i.test(l));
        const diagLine = callFailed
          ? bodyLines.find((l) => /(?:FAIL|ERROR|AssertionError|TypeError|SyntaxError|ReferenceError|Exception|Traceback|at\s+\S+:\d+)/i.test(l))
          : undefined;
        const lastLine = bodyLines.length > 0 ? bodyLines[bodyLines.length - 1]! : undefined;
        const summaryParts: string[] = [];
        if (diagLine && diagLine !== lastLine) summaryParts.push(cleanOneLine(diagLine, 80));
        if (lastLine) summaryParts.push(cleanOneLine(lastLine, 80));
        const tailSummary = summaryParts.length > 0 ? ` (${summaryParts.join(" | ")})` : "";
        latestBash = `${cmd} -> exit ${exitCode}${tailSummary}`;
        latestBashCmdKey = cmdKey;
        recentBashByCmd.delete(cmdKey);
        recentBashByCmd.set(cmdKey, latestBash);
        if (!callFailed) {
          const catMatches = rawCmd.matchAll(/(?:^|[;&|]\s*|\s)(?:cat|sed\s+-n\s+['"][^'"]+['"]|head(?:\s+-\d+|\s+-n\s*\d+)?|tail(?:\s+-\d+|\s+-n\s*\d+)?)\s+([^\s;&|'"]+)/g);
          for (const m of catMatches) {
            const targetFile = m[1]?.trim().replace(/^\.\//, "");
            if (targetFile && !targetFile.startsWith("-") && /[.\w/]/.test(targetFile)) {
              const entry = `bash-read ${targetFile}`;
              if (!inspectedSeen.has(entry)) {
                inspectedSeen.add(entry);
                inspected.push(entry);
              }
            }
          }
        }
      }

      if (call.name.startsWith("subagent_")) {
        if (call.name === "subagent_wait") {
          const firstSummaryLine = resText.split("\n").map((l) => l.trim()).find((l) => l && !l.startsWith("{")) ?? "";
          const note = firstSummaryLine ? ` ${cleanOneLine(firstSummaryLine, 96)}` : "";
          subagentSummaries.push(`subagent_wait (child finished; main workspace read/write/edit/bash unlocked — do NOT call subagent_plan/subagent_start again in this turn${note ? `; ${note}` : ""})`);
        } else {
          subagentSummaries.push(`${call.name} (${callFailed ? "failed" : "ok"})`);
        }
        continue;
      }

      if (call.name === "web_search" || call.name === "web_fetch") {
        const q = cleanOneLine(String(call.args.query ?? call.args.url ?? ""), 72);
        const page = typeof call.args.offset === "number" && call.args.offset > 0 ? ` @${call.args.offset}` : "";
        const sourceRefs = [...resText.matchAll(/\[(S\d+)\]\s*(?:\[([^\]]{1,40})\]\((https?:\/\/[^\s)]+)\))?/g)]
          .slice(0, 3)
          .map((m) => (m[3] ? `${m[1]}:${m[3].slice(0, 48)}` : m[1]!));
        const refPart = sourceRefs.length > 0 ? ` [${sourceRefs.join(", ")}]` : "";
        webSummaries.push(`${call.name} ${JSON.stringify(q)}${page} (${callFailed ? "failed" : "ok"}${refPart})`);
        continue;
      }

      const key = filePath !== undefined ? `${call.name}:${filePath}` : undefined;
      if (callFailed) {
        const target = filePath ?? cleanOneLine(String(call.args.command ?? call.args.pattern ?? ""), 72);
        const firstErr = cleanOneLine(resText.split("\n").find((l) => l.trim() !== "") ?? "failed", 96);
        if (call.name !== "bash") {
          const entry = `${call.name}${target ? ` ${target}` : ""} -> ${firstErr}`;
          if (key) {
            failedByKey.delete(key);
            failedByKey.set(key, entry);
          } else {
            failedAnonymous.push(entry);
          }
        }
        continue;
      }

      // Chronologically clear only earlier failures on the same (tool, path) once a *later* call succeeds.
      if (key) failedByKey.delete(key);

      if (WRITE_NAMES.has(call.name) && filePath !== undefined) {
        modifiedByPath.set(filePath, `${filePath} (${call.name}: ok)`);
        continue;
      }

      if (READ_NAMES.has(call.name) && filePath !== undefined) {
        const offset = call.args.offset;
        const limit = call.args.limit;
        const range = typeof offset === "number"
          ? ` (L${offset}${typeof limit === "number" ? `-${offset + limit - 1}` : "+"})`
          : "";
        const entry = `read ${filePath}${range}`;
        if (!inspectedSeen.has(entry)) {
          inspectedSeen.add(entry);
          inspected.push(entry);
        }
        continue;
      }

      if (SEARCH_NAMES.has(call.name)) {
        const q = cleanOneLine(String(call.args.pattern ?? filePath ?? "."), 64);
        const hitLines = resText.split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("["));
        const sampleHits = hitLines.slice(0, 2).map((l) => cleanOneLine(l, 48)).join("; ");
        const hitSummary = hitLines.length > 0 ? ` (${hitLines.length} hits: ${sampleHits})` : " (0 hits)";
        const entry = `${call.name} ${JSON.stringify(q)}${hitSummary}`;
        if (!inspectedSeen.has(entry)) {
          inspectedSeen.add(entry);
          inspected.push(entry);
        }
        continue;
      }
    }
  }

  const savedSpillOutputs = collectSavedSpillEntries(groups);
  const unresolvedFailed = [...failedByKey.values(), ...failedAnonymous];

  const sections: string[] = [`[${header}:`];
  if (modifiedByPath.size > 0) {
    sections.push(`- Modified files: ${[...modifiedByPath.values()].join("; ")}`);
  }
  if (inspected.length > 0) {
    const shown = inspected.slice(-12);
    const omitted = inspected.length - shown.length;
    sections.push(`- Inspected (content folded; call read with offset/limit before editing): ${shown.join(", ")}${omitted > 0 ? ` (+${omitted} earlier)` : ""}`);
  }
  if (latestBash !== undefined) {
    sections.push(`- Latest command (${bashRuns} run): ${latestBash}`);
    const earlierBash = [...recentBashByCmd.entries()]
      .filter(([cmdKey]) => cmdKey !== latestBashCmdKey)
      .map(([, summary]) => summary)
      .slice(-4);
    if (earlierBash.length > 0) {
      sections.push(`- Earlier commands (already run, do not repeat): ${earlierBash.join("; ")}`);
    }
  }
  if (subagentSummaries.length > 0) {
    sections.push(`- Subagents: ${subagentSummaries.slice(-6).join("; ")}`);
  }
  if (webSummaries.length > 0) {
    sections.push(`- Web queries: ${webSummaries.slice(-6).join("; ")}`);
  }
  if (savedSpillOutputs.length > 0) {
    sections.push(`- Saved outputs (use read/grep to inspect): ${savedSpillOutputs.join("; ")}`);
  }
  if (unresolvedFailed.length > 0) {
    sections.push(`- Failed attempts (do not repeat verbatim): ${unresolvedFailed.slice(-5).join("; ")}`);
  }
  sections[sections.length - 1] = `${sections[sections.length - 1]!}]`;
  return { role: "user", content: sections.join("\n") };
}

function findLatestUneditedReadGroup(
  foldedGroups: readonly EpochGroup[],
  bareGroupTokens: ReadonlyMap<EpochGroup, number>,
  maxPinnedReadTokens = MAX_PINNED_UNEDITED_READ_TOKENS,
): EpochGroup | undefined {
  // Track written paths per file so editing file A never invalidates a pinned read of unrelated file B.
  const writtenPaths = new Set<string>();
  for (let i = foldedGroups.length - 1; i >= 0; i--) {
    const g = foldedGroups[i]!;
    if (g.ok) {
      for (const c of g.calls) {
        if (WRITE_NAMES.has(c.name)) {
          const wp = pathOfArgs(c.args);
          if (wp) writtenPaths.add(wp);
        }
      }
    }
    const readPaths = g.calls
      .filter((c) => READ_NAMES.has(c.name))
      .map((c) => pathOfArgs(c.args))
      .filter((p): p is string => p !== undefined);
    if (g.ok && readPaths.length > 0 && readPaths.length === g.calls.length && readPaths.every((p) => !writtenPaths.has(p))) {
      // Measure against `bareGroupTokens` (pinned reads always have reasoning stripped) and keep scanning if oversized.
      if ((bareGroupTokens.get(g) ?? 0) <= maxPinnedReadTokens) return g;
    }
  }
  return undefined;
}

function sanitizeGroupToolOutputs(
  group: EpochGroup,
  transform: (call: ToolCallEntry, rawText: string, callFailed: boolean) => string,
): OpenAIMessage[] | undefined {
  const callById = new Map<string, ToolCallEntry>();
  for (const c of group.calls) {
    if (c.id) callById.set(c.id, c);
  }
  let toolIdx = 0;
  let changed = false;
  const out = group.messages.map((msg) => {
    if (msg.role !== "tool") return msg;
    const call = (typeof msg.tool_call_id === "string" ? callById.get(msg.tool_call_id) : undefined) ?? group.calls[toolIdx];
    toolIdx++;
    if (!call) return msg;
    const raw = messageText(msg.content);
    const failed = msg.isError === true || isErrorResultText(raw);
    const next = transform(call, raw, failed);
    if (next === raw) return msg;
    changed = true;
    return { ...msg, content: next };
  });
  return changed ? out : undefined;
}

/**
 * Deduplicate superseded post-edit/read windows and resolved verbose errors strictly inside a frozen
 * Epoch seed (`toolGroups.slice(cutIdx, frozenSeedCount)`), keeping all subsequent steps in the Epoch
 * 100% append-only (`p_{t+1}.startsWith(p_t)`).
 */
function sanitizeFrozenEpochSeed(seedTools: readonly EpochGroup[]): Map<EpochGroup, OpenAIMessage[]> {
  const sanitized = new Map<EpochGroup, OpenAIMessage[]>();
  if (seedTools.length < 2) return sanitized;
  for (let idx = 0; idx < seedTools.length - 1; idx++) {
    const g = seedTools[idx]!;
    const later = seedTools.slice(idx + 1);
    const updated = sanitizeGroupToolOutputs(g, (call, raw, failed) => {
      const fp = pathOfArgs(call.args);
      if (!failed && fp !== undefined) {
        const modifiedLater = later.some((lg) =>
          lg.ok && lg.calls.some((lc) => WRITE_NAMES.has(lc.name) && pathOfArgs(lc.args) === fp),
        );
        if (modifiedLater) {
          if (WRITE_NAMES.has(call.name)) return stripSupersededPostEditWindow(raw);
          if (READ_NAMES.has(call.name)) return `[Earlier read of ${fp} superseded by subsequent edit in this epoch.]`;
        }
      }
      if (failed && raw.length > 160) {
        const resolvedOnPath = fp !== undefined && later.some((lg) =>
          lg.ok && lg.calls.some((lc) => (lc.name === call.name || WRITE_NAMES.has(lc.name)) && pathOfArgs(lc.args) === fp),
        );
        const supersededBash = call.name === "bash" && later.some((lg) => lg.calls.some((lc) => lc.name === "bash"));
        if (resolvedOnPath || supersededBash) {
          const firstLine = cleanOneLine(raw.split("\n").find((l) => l.trim() !== "") ?? "failed", 120);
          return `[Earlier failed ${call.name} superseded: ${firstLine}]`;
        }
      }
      return raw;
    });
    if (updated) sanitized.set(g, updated);
  }
  return sanitized;
}

function compactPriorLastToolGroup(group: EpochGroup, supersededPaths?: ReadonlySet<string>): OpenAIMessage[] {
  const preSanitized = supersededPaths && supersededPaths.size > 0
    ? sanitizeGroupToolOutputs(group, (call, raw, failed) => {
        if (failed) return raw;
        const fp = pathOfArgs(call.args);
        if (!fp || !supersededPaths.has(fp)) return raw;
        if (WRITE_NAMES.has(call.name)) return stripSupersededPostEditWindow(raw);
        if (READ_NAMES.has(call.name)) return `[Read ${fp} folded: file was modified in a later turn; call read if current lines are needed.]`;
        return raw;
      })
    : undefined;
  const base = stripMessagesReasoning(preSanitized ?? group.messages);
  return base.map((msg) => {
    if (msg.role !== "tool") return msg;
    const raw = messageText(msg.content);
    if (raw.length <= MAX_PRIOR_TURN_LAST_RESULT_CHARS) return msg;
    const trimmed = raw.trim();
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) return msg;
    const headLen = Math.min(1200, Math.floor(raw.length * 0.6));
    const tailLen = Math.min(450, Math.max(0, raw.length - headLen - 64));
    if (tailLen <= 0 || headLen + tailLen + 36 >= raw.length) return msg;
    return {
      ...msg,
      content: `${raw.slice(0, headLen)}\n...(prior-turn output folded)...\n${raw.slice(raw.length - tailLen)}`,
    };
  });
}

function collectModifiedPathsInGroups(groups: readonly EpochGroup[]): Set<string> {
  const paths = new Set<string>();
  for (const g of groups) {
    if (g.kind !== "tool_group" || !g.ok) continue;
    for (const c of g.calls) {
      if (WRITE_NAMES.has(c.name)) {
        const fp = pathOfArgs(c.args);
        if (fp) paths.add(fp);
      }
    }
  }
  return paths;
}

function foldCompletedPriorOpenAITurn(
  parsedGroups: readonly EpochGroup[],
  supersededPaths?: ReadonlySet<string>,
): OpenAIMessage[] {
  const groups = parsedGroups;
  const toolGroups = groups.filter((g) => g.kind === "tool_group");
  if (toolGroups.length === 0) {
    return groups.flatMap((g) => (g.kind === "final_assistant" ? stripGroupReasoning(g) : g.messages));
  }
  const lastTool = [...toolGroups].reverse().find((g) => g.ok) ?? toolGroups.at(-1)!;
  const earlierTools = toolGroups.filter((g) => g !== lastTool);
  const hasFinal = groups.some((g) => g.kind === "final_assistant");

  const out: OpenAIMessage[] = [];
  const priorLedgerText = earlierTools.length > 0
    ? messageText(buildOpenAIEpochStateLedger(earlierTools, "Prior-turn State Ledger").content)
    : undefined;
  let ledgerMerged = false;
  for (const g of groups) {
    if (g.kind === "user") {
      if (!ledgerMerged && priorLedgerText && g.messages.length > 0) {
        out.push(appendLedgerToUserMessage(g.messages[0]!, priorLedgerText), ...g.messages.slice(1));
        ledgerMerged = true;
      } else {
        out.push(...g.messages);
      }
    } else if (g.kind === "final_assistant") {
      out.push(...stripGroupReasoning(g));
    } else if (g === lastTool) {
      if (!ledgerMerged && priorLedgerText) {
        out.push({ role: "user", content: priorLedgerText });
        ledgerMerged = true;
      }
      if (hasFinal) {
        out.push(...compactPriorLastToolGroup(g, supersededPaths));
      } else {
        const pre = supersededPaths && supersededPaths.size > 0
          ? sanitizeGroupToolOutputs(g, (call, raw, failed) => {
              if (failed) return raw;
              const fp = pathOfArgs(call.args);
              if (!fp || !supersededPaths.has(fp)) return raw;
              if (WRITE_NAMES.has(call.name)) return stripSupersededPostEditWindow(raw);
              if (READ_NAMES.has(call.name)) return `[Read ${fp} folded: file was modified in a later turn; call read if current lines are needed.]`;
              return raw;
            })
          : undefined;
        out.push(...stripMessagesReasoning(pre ?? g.messages));
      }
    }
  }
  return out;
}

export interface FoldOpenAIEpochOptions {
  readonly budgetTokens?: number;
  readonly hardCapTokens?: number;
  readonly backboneMaxTokens?: number;
  readonly keepRecentPairs?: number;
  readonly maxResultTokens?: number;
  readonly maxPinnedReadTokens?: number;
  readonly countTokens?: (text: string) => number;
}

export interface FoldOpenAIEpochResult {
  readonly request: Record<string, unknown>;
  readonly promptTokens: number;
  readonly epochCount: number;
  readonly folded: boolean;
}

export function foldEpochRequest(
  request: Record<string, unknown>,
  options: FoldOpenAIEpochOptions = {},
): FoldOpenAIEpochResult {
  const count = options.countTokens ?? estimateRwkvTokens;
  const rawMessages = Array.isArray(request.messages) ? (request.messages as OpenAIMessage[]) : [];
  const rawTools = Array.isArray(request.tools) ? request.tools : [];
  const budgetTokens = options.budgetTokens ?? DEFAULT_EPOCH_BUDGET_TOKENS;
  const hardCapTokens = options.hardCapTokens ?? (budgetTokens + DEFAULT_EPOCH_HARD_SLACK_TOKENS);
  const backboneMaxTokens = options.backboneMaxTokens ?? DEFAULT_EPOCH_BACKBONE_MAX_TOKENS;
  const keepRecentPairs = Math.max(1, options.keepRecentPairs ?? DEFAULT_EPOCH_KEEP_RECENT_PAIRS);
  const maxResultTokens = options.maxResultTokens ?? DEFAULT_EPOCH_MAX_RESULT_TOKENS;
  const maxPinnedReadTokens = options.maxPinnedReadTokens ?? MAX_PINNED_UNEDITED_READ_TOKENS;

  const systemMessages: OpenAIMessage[] = [];
  const conversation: OpenAIMessage[] = [];
  for (const msg of rawMessages) {
    if (msg.role === "system") systemMessages.push(msg);
    else conversation.push(msg);
  }

  const toolsHeaderTokens = rawTools.length > 0 ? count(`Tools:\n${JSON.stringify(rawTools)}\n`) + 45 : 0;
  const msgTokCache = new WeakMap<OpenAIMessage, number>();
  const singleMsgTokens = (m: OpenAIMessage): number => {
    const hit = msgTokCache.get(m);
    if (hit !== undefined) return hit;
    const val = count(renderSingleMessageEstimate(m));
    msgTokCache.set(m, val);
    return val;
  };
  const turnTokens = (msgs: readonly OpenAIMessage[]) => msgs.reduce((s, m) => s + singleMsgTokens(m), 0);
  const systemTokens = turnTokens(systemMessages) + toolsHeaderTokens;

  const userIndices: number[] = [];
  for (let i = 0; i < conversation.length; i++) {
    if (conversation[i]!.role === "user") userIndices.push(i);
  }
  if (userIndices.length === 0) {
    const tok = systemTokens + turnTokens(conversation);
    return { request, promptTokens: tok, epochCount: 0, folded: false };
  }

  const parsedPriorTurns: EpochGroup[][] = [];
  const priorModifiedByTurn: Set<string>[] = [];
  for (let t = 0; t < userIndices.length - 1; t++) {
    const from = t === 0 ? 0 : userIndices[t]!;
    const to = userIndices[t + 1]!;
    const parsed = parseEpochGroups(conversation.slice(from, to), maxResultTokens, count);
    parsedPriorTurns.push(parsed);
    priorModifiedByTurn.push(collectModifiedPathsInGroups(parsed));
  }
  const priorTurns: OpenAIMessage[][] = [];
  for (let t = 0; t < parsedPriorTurns.length; t++) {
    const supersededPaths = new Set<string>();
    for (let t2 = t + 1; t2 < priorModifiedByTurn.length; t2++) {
      for (const fp of priorModifiedByTurn[t2]!) supersededPaths.add(fp);
    }
    priorTurns.push(foldCompletedPriorOpenAITurn(parsedPriorTurns[t]!, supersededPaths));
  }
  let priorTokens = priorTurns.reduce((s, turn) => s + turnTokens(turn), 0);
  while (priorTurns.length > 0 && priorTokens > backboneMaxTokens) {
    const dropped = priorTurns.shift()!;
    priorTokens -= turnTokens(dropped);
  }
  const priorFlat = priorTurns.flat();

  const activeStart = userIndices.length === 1 ? 0 : userIndices[userIndices.length - 1]!;
  const activeSlice = conversation.slice(activeStart);
  const activeGroups = parseEpochGroups(activeSlice, maxResultTokens, count);
  const toolGroups = activeGroups.filter((g) => g.kind === "tool_group");

  const fullGroupTokens = new Map<EpochGroup, number>();
  const bareGroupTokens = new Map<EpochGroup, number>();
  for (const g of activeGroups) {
    fullGroupTokens.set(g, turnTokens(g.messages));
    bareGroupTokens.set(g, g.kind === "tool_group" ? turnTokens(stripGroupReasoning(g)) : fullGroupTokens.get(g)!);
  }

  // Fast-path: strictly single-turn (`userIndices.length === 1`), no oversized tool message slimmed,
  // and total tokens <= budgetTokens -> return exact untouched `request` reference.
  // Never use `priorTurns.length === 0` because prior turns may have been dropped by `backboneMaxTokens`!
  let anySlimmedInActive = false;
  let rawCursor = 0;
  for (const g of activeGroups) {
    for (let mIdx = 0; mIdx < g.messages.length; mIdx++) {
      if (g.messages[mIdx] !== activeSlice[rawCursor + mIdx]) {
        anySlimmedInActive = true;
        break;
      }
    }
    if (anySlimmedInActive) break;
    rawCursor += g.messages.length;
  }
  const rawActiveTokens = activeGroups.reduce((s, g) => s + (fullGroupTokens.get(g) ?? 0), 0);
  if (userIndices.length === 1 && !anySlimmedInActive && systemTokens + rawActiveTokens <= budgetTokens) {
    return { request, promptTokens: systemTokens + rawActiveTokens, epochCount: 0, folded: false };
  }

  // Select a pinned Working Set read strictly at the moment `cutIdx` is chosen (`cutTriggerCount`),
  // so subsequent steps within the same Epoch never mutate the Epoch prefix (`100%` intra-epoch Append-Only).
  const readRangeOf = (args: Record<string, unknown>): [number, number] | undefined => {
    const off = typeof args.offset === "number" ? args.offset : undefined;
    const lim = typeof args.limit === "number" ? args.limit : undefined;
    if (off === undefined) return undefined;
    return [off, lim !== undefined ? off + lim - 1 : Number.MAX_SAFE_INTEGER];
  };
  const rangesOverlap = (a: [number, number] | undefined, b: [number, number] | undefined): boolean => {
    if (!a || !b) return true;
    return a[0] <= b[1] && b[0] <= a[1];
  };
  const selectFrozenPinnedRead = (cutIdx: number, cutTriggerCount: number): EpochGroup | undefined => {
    if (cutIdx <= 0) return undefined;
    const foldedTools = toolGroups.slice(0, cutIdx);
    const candidate = findLatestUneditedReadGroup(foldedTools, bareGroupTokens, maxPinnedReadTokens);
    if (!candidate) return undefined;
    const candidatePath = pathOfArgs(candidate.calls[0]?.args ?? {});
    const candidateRange = readRangeOf(candidate.calls[0]?.args ?? {});
    const initialActive = toolGroups.slice(cutIdx, cutTriggerCount);
    const superseded = initialActive.some((g) =>
      g.ok && g.calls.some((c) =>
        (READ_NAMES.has(c.name) && candidatePath !== undefined && pathOfArgs(c.args) === candidatePath && rangesOverlap(candidateRange, readRangeOf(c.args)))
        || (WRITE_NAMES.has(c.name) && candidatePath !== undefined && pathOfArgs(c.args) === candidatePath),
      ),
    );
    return superseded ? undefined : candidate;
  };

  const buildWindowForCut = (
    cutIdx: number,
    frozenPinnedRead: EpochGroup | undefined,
    frozenSeedCount: number,
    endToolCount: number,
    includeFinalAssistant: boolean,
    enforceHardCap: boolean,
  ): { messages: OpenAIMessage[]; tokens: number; folded: boolean } => {
    const subTools = toolGroups.slice(0, endToolCount);
    const foldedTools = subTools.slice(0, cutIdx);
    const activeTools = subTools.slice(cutIdx);
    const activeSet = new Set<EpochGroup>(activeTools);
    const sanitizedSeed = cutIdx > 0
      ? sanitizeFrozenEpochSeed(toolGroups.slice(cutIdx, Math.min(endToolCount, frozenSeedCount)))
      : new Map<EpochGroup, OpenAIMessage[]>();

    const pinnedRead = foldedTools.length > 0 ? frozenPinnedRead : undefined;
    const ledgerBase = pinnedRead ? foldedTools.filter((g) => g !== pinnedRead) : foldedTools;

    let keptGroups = activeGroups.filter((g) => {
      if (g.kind === "user") return true;
      if (g.kind === "final_assistant") return includeFinalAssistant;
      return g === pinnedRead || activeSet.has(g);
    });
    const keptSet = new Set<EpochGroup>(keptGroups);
    const clearedReasoning = new Set<EpochGroup>();
    if (pinnedRead) clearedReasoning.add(pinnedRead);
    const extraDropped: EpochGroup[] = [];

    const assemble = (): { messages: OpenAIMessage[]; tokens: number } => {
      const out: OpenAIMessage[] = [];
      let tok = systemTokens + priorTokens;
      let ledgerMerged = false;
      const allFolded = subTools.filter((g) => !keptSet.has(g));
      const ledgerMsg = allFolded.length > 0 ? buildOpenAIEpochStateLedger(allFolded) : undefined;
      const ledgerText = ledgerMsg ? messageText(ledgerMsg.content) : undefined;

      for (const g of keptGroups) {
        if (g.kind === "user") {
          if (!ledgerMerged && ledgerText && g.messages.length > 0) {
            const mergedFirst = appendLedgerToUserMessage(g.messages[0]!, ledgerText);
            const rest = g.messages.slice(1);
            out.push(mergedFirst, ...rest);
            tok += turnTokens([mergedFirst, ...rest]);
            ledgerMerged = true;
          } else {
            out.push(...g.messages);
            tok += fullGroupTokens.get(g) ?? 0;
          }
          continue;
        }
        if (!ledgerMerged && ledgerMsg) {
          out.push(ledgerMsg);
          tok += count(renderSingleMessageEstimate(ledgerMsg));
          ledgerMerged = true;
        }
        const seedOverride = g.kind === "tool_group" ? sanitizedSeed.get(g) : undefined;
        if (seedOverride) {
          const msgs = clearedReasoning.has(g) ? stripMessagesReasoning(seedOverride) : seedOverride;
          out.push(...msgs);
          tok += turnTokens(msgs);
        } else if (g.kind === "tool_group" && clearedReasoning.has(g)) {
          out.push(...stripGroupReasoning(g));
          tok += bareGroupTokens.get(g) ?? 0;
        } else {
          out.push(...g.messages);
          tok += fullGroupTokens.get(g) ?? 0;
        }
      }
      return { messages: out, tokens: tok };
    };

    let built = assemble();

    if (enforceHardCap && built.tokens > hardCapTokens) {
      // Drop pinnedRead first before evicting active tool groups so recent steps stay intact.
      if (pinnedRead && keptSet.has(pinnedRead)) {
        extraDropped.push(pinnedRead);
        keptSet.delete(pinnedRead);
        keptGroups = keptGroups.filter((g) => g !== pinnedRead);
        built = assemble();
      }
      for (const g of keptGroups) {
        if (built.tokens <= hardCapTokens) break;
        if (g.kind === "tool_group" && !clearedReasoning.has(g)) {
          const hasReasoning = Boolean(messageText(g.messages[0]?.reasoning_content ?? g.messages[0]?.reasoning));
          if (hasReasoning) {
            clearedReasoning.add(g);
            built = assemble();
          }
        }
      }
      const droppable = activeTools.filter((g) => keptSet.has(g));
      while (droppable.length > 1 && built.tokens > hardCapTokens) {
        const oldest = droppable.shift()!;
        extraDropped.push(oldest);
        keptSet.delete(oldest);
        keptGroups = keptGroups.filter((g) => g !== oldest);
        built = assemble();
      }
    }

    return {
      messages: built.messages,
      tokens: built.tokens,
      folded: userIndices.length > 1 || cutIdx > 0 || extraDropped.length > 0 || anySlimmedInActive,
    };
  };

  let cutIdx = 0;
  let frozenPinnedRead: EpochGroup | undefined;
  let frozenSeedCount = 0;
  let epochCount = 0;
  for (let k = 0; k < toolGroups.length; k++) {
    let win = buildWindowForCut(cutIdx, frozenPinnedRead, frozenSeedCount, k + 1, false, false);
    if (win.tokens > budgetTokens && (k + 1 - cutIdx) > 1) {
      epochCount++;
      cutIdx = Math.max(cutIdx + 1, (k + 1) - keepRecentPairs);
      frozenSeedCount = k + 1;
      frozenPinnedRead = selectFrozenPinnedRead(cutIdx, frozenSeedCount);
      win = buildWindowForCut(cutIdx, frozenPinnedRead, frozenSeedCount, k + 1, false, false);
      if (frozenPinnedRead && win.tokens > budgetTokens) {
        frozenPinnedRead = undefined;
        win = buildWindowForCut(cutIdx, undefined, frozenSeedCount, k + 1, false, false);
      }
      while (win.tokens > budgetTokens && cutIdx < k) {
        cutIdx++;
        frozenSeedCount = k + 1;
        frozenPinnedRead = selectFrozenPinnedRead(cutIdx, frozenSeedCount);
        win = buildWindowForCut(cutIdx, frozenPinnedRead, frozenSeedCount, k + 1, false, false);
        if (frozenPinnedRead && win.tokens > budgetTokens) {
          frozenPinnedRead = undefined;
          win = buildWindowForCut(cutIdx, undefined, frozenSeedCount, k + 1, false, false);
        }
      }
    }
  }

  const hasFinal = activeGroups.some((g) => g.kind === "final_assistant");
  const finalWin = buildWindowForCut(cutIdx, frozenPinnedRead, frozenSeedCount, toolGroups.length, hasFinal, true);
  return {
    request: { ...request, messages: [...systemMessages, ...priorFlat, ...finalWin.messages] },
    promptTokens: finalWin.tokens,
    epochCount,
    folded: finalWin.folded,
  };
}
