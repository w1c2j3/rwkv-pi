import type { Message } from "@earendil-works/pi-ai";

export function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    return `{${Object.entries(value).sort(([a], [b]) => a.localeCompare(b))
      .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

/**
 * Unified tool error observation classifier shared across `transport.ts`, `epoch.ts`, and `worklist.ts`.
 * Covers Pi native validation errors, `tolerant-tools.ts` edit rejections, and non-zero exits.
 */
export function isToolErrorObservation(trimmed: string): boolean {
  return /^(?:Error:|RWKV_(?:LOOP|TARGET|WORKLIST|REPEAT)_GUARD\b|Tool .* (?:not found|failed)|Validation failed for tool|Invalid arguments for tool|Could not (?:find|apply)|Your (?:edits? in|write to) .* (?:was|were) NOT applied|Refusing to overwrite|The earlier read output for .+? was folded out|Cannot (?:edit|insert)|No edit needed|No changes made|ENOENT:|invalid |unknown )/i.test(trimmed)
    || /(?:^|\n)Command exited with code [1-9]\d*/i.test(trimmed);
}

/** Extract a contiguous `(assistant, toolResult[])` batch ending at `endIndex`, returning the next cursor before the assistant. */
function readToolBatchBackwards(
  messages: readonly Message[],
  endIndex: number,
): { assistant: Extract<Message, { role: "assistant" }>; results: Extract<Message, { role: "toolResult" }>[]; prevIndex: number } | undefined {
  if (endIndex < 1 || messages[endIndex]?.role !== "toolResult") return undefined;
  const results: Extract<Message, { role: "toolResult" }>[] = [];
  let cur = endIndex;
  while (cur >= 0 && messages[cur]?.role === "toolResult") {
    results.unshift(messages[cur] as Extract<Message, { role: "toolResult" }>);
    cur--;
  }
  const assistant = messages[cur];
  if (assistant?.role !== "assistant") return undefined;
  return { assistant, results, prevIndex: cur - 1 };
}

/** Stop unchanged failed turns (single-call or multi-tool batches) and repeated TARGET_GUARD blocks.
 * Read native messages before OpenAI serialization drops toolResult.isError.
 */
export function repeatedToolFailure(messages: readonly Message[], limit = 3): string | undefined {
  if (limit === 0) return;
  let callFingerprint: string | undefined;
  let resultFingerprint: string | undefined;
  let targetGuardKey: string | undefined;
  let targetGuardCount = 0;
  let sameCallCount = 0;
  let toolName = "";
  let cursor = messages.length - 1;

  for (let step = 0; step < limit; step++) {
    const batch = readToolBatchBackwards(messages, cursor);
    if (!batch || batch.assistant.stopReason !== "toolUse") break;
    cursor = batch.prevIndex;
    const calls = batch.assistant.content.filter(block => block.type === "toolCall");
    if (!calls.length || calls.length !== batch.results.length) break;
    if (!batch.results.every(r => r.isError)) break;
    const callById = new Map(calls.map(c => [c.id, c]));
    if (!batch.results.every(r => { const c = callById.get(r.toolCallId); return Boolean(c && c.name === r.toolName); })) break;

    const allTargetGuard = batch.results.every(r => r.content.some(p => p.type === "text" && p.text.startsWith(TARGET_GUARD_PREFIX)));
    if (allTargetGuard && calls.length === 1) {
      const t = targetOf(calls[0]!.arguments);
      const key = `${calls[0]!.name}\0${t ?? ""}`;
      if (targetGuardKey === undefined || targetGuardKey === key) {
        targetGuardKey = key;
        targetGuardCount++;
        toolName = calls[0]!.name;
      } else {
        targetGuardCount = 0;
      }
    } else {
      targetGuardCount = 0;
    }

    const curCall = canonical(calls.map(c => [c.name, c.arguments]));
    const allBlockedByGuard = batch.results.every(r =>
      r.content.some(part => part.type === "text" && (part.text.startsWith(REPEAT_GUARD_PREFIX) || part.text.startsWith(TARGET_GUARD_PREFIX))),
    );
    if (callFingerprint === undefined || curCall === callFingerprint) {
      let resMatches = true;
      if (!allBlockedByGuard) {
        const curRes = canonical(batch.results.map(r => r.content));
        if (resultFingerprint !== undefined && curRes !== resultFingerprint) resMatches = false;
        else resultFingerprint = curRes;
      }
      if (resMatches) {
        callFingerprint = curCall;
        sameCallCount++;
        toolName = calls.map(c => c.name).join("+");
      } else {
        sameCallCount = 0;
      }
    } else {
      sameCallCount = 0;
    }

    if (sameCallCount === 0 && targetGuardCount === 0) break;
  }

  if (sameCallCount >= limit) {
    return `RWKV_TOOL_LOOP: ${toolName} 连续 ${limit} 次以相同参数返回相同错误，已停止本轮。请根据错误更换操作或补充指令后继续。`;
  }
  if (targetGuardCount >= limit) {
    return `RWKV_TOOL_LOOP: ${toolName} 对同一目标连续 ${limit} 次触发目标失败拦截仍未修正，已停止本轮。请先重新读取目标文件或更换策略后继续。`;
  }
  return;
}

/** Block a tool call identical (name + arguments) to the immediately preceding `limit` single-call
 * turns when all of those succeeded with the same result: repeating it cannot produce new information.
 * Returns the reason pi records as the blocked call's tool error result; polling with changing
 * results, different arguments, or multi-call batches never matches.
 */
export const REPEAT_GUARD_PREFIX = "RWKV_REPEAT_GUARD:";
export const TARGET_GUARD_PREFIX = "RWKV_TARGET_GUARD:";
export const WORKLIST_SPIN_PREFIX = "RWKV_WORKLIST_SPIN:";
const WORKLIST_NAMES = new Set(["todo_plan", "todo_update"]);
const MUTATING_FILE_TOOLS = new Set(["edit", "edit_file", "write", "write_file"]);

const targetOf = (args: unknown): string | undefined => {
  const obj = args as Record<string, unknown> | undefined;
  if (!obj || typeof obj !== "object") return undefined;
  const rawPath = obj.path ?? obj.file_path ?? obj.filepath ?? obj.filePath ?? obj.filename ?? obj.file;
  if (typeof rawPath === "string" && rawPath.trim()) {
    return rawPath.trim().replaceAll("\\", "/").replace(/^\/workspace\//, "").replace(/^\.\//, "");
  }
  const url = obj.url;
  if (typeof url === "string" && url.trim()) return url.trim();
  return undefined;
};

/** Block a path-based call after the latest `limit` tool results were all failures of this tool on this
 * same path, whatever the other arguments were. This catches what repeatedToolFailure cannot: an edit
 * retried with slightly different, still wrong oldText each time. Any other tool result (a read of the
 * file, a success, another path) or a user message ends the streak.
 */
export function repeatedTargetFailure(
  messages: readonly Message[],
  name: string,
  args: unknown,
  limit = 3,
): string | undefined {
  const target = targetOf(args);
  if (limit === 0 || !target) return;
  const calls = new Map<string, { name: string; arguments: unknown }>();
  for (const message of messages) if (message.role === "assistant") {
    for (const block of message.content) if (block.type === "toolCall") calls.set(block.id, block);
  }
  let count = 0;
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index]!;
    if (message.role === "assistant") continue;
    if (message.role !== "toolResult") break;
    const call = calls.get(message.toolCallId);
    if (!message.isError || call?.name !== name || targetOf(call.arguments) !== target) break;
    if (++count >= limit) {
      const next = MUTATING_FILE_TOOLS.has(name)
        ? `文件未被修改（NO CHANGE APPLIED，严禁误以为修改已成功）。请先用 read 重新读取 ${target} 原文再精确替换，或改用 write 重写完整文件。`
        : name === "web_fetch"
          ? "该 URL 无法访问（可能不存在或已被目标站点拦截），请改用搜索结果中的其他官方 URL 或结合已有证据作答。"
          : "请先用 ls 或 find 确认路径后再试。";
      return `${TARGET_GUARD_PREFIX} ${name} 对 ${target} 已连续失败 ${count} 次，本次未执行。${next}`;
    }
  }
  return;
}

export function repeatedIdenticalCall(
  messages: readonly Message[],
  name: string,
  args: unknown,
  limit = 2,
  options?: { isFileUnseen?: (path: string) => boolean },
): string | undefined {
  if (limit === 0) return;
  // Never deadlock when Epoch/Worklist folded a file out of active context and the model legitimately re-reads it.
  if ((name === "read" || name === "read_file") && options?.isFileUnseen) {
    const readTarget = targetOf(args);
    if (readTarget && options.isFileUnseen(readTarget)) return;
  }
  const target = canonical([name, args]);
  let index = messages.length - 1;
  // The current assistant turn (containing this call) may already be in the context.
  if (messages[index]?.role === "assistant") index--;

  // Collect recent unblocked tool turns from newest to oldest, supporting both single-tool and multi-tool batches.
  const recent: { callKey: string; resultKey: string; isError: boolean }[] = [];
  let prevWasRepeatGuardBlock = false;
  let cur = index;
  while (cur >= 1 && recent.length < limit * 2) {
    const batch = readToolBatchBackwards(messages, cur);
    if (!batch) break;
    cur = batch.prevIndex;
    const calls = batch.assistant.content.filter(block => block.type === "toolCall");
    if (!calls.length || calls.length !== batch.results.length) break;
    // An earlier block by this guard is neutral: it carries no new observation.
    const blocked = batch.results.every(
      r => r.isError && r.content.some(part => part.type === "text" && part.text.startsWith(REPEAT_GUARD_PREFIX)),
    );
    if (blocked) {
      if (recent.length === 0) prevWasRepeatGuardBlock = true;
      continue;
    }
    if (calls.length === 1) {
      const call = calls[0]!;
      const toolResult = batch.results[0]!;
      if (call.id !== toolResult.toolCallId) break;
      recent.push({
        callKey: canonical([call.name, call.arguments]),
        resultKey: canonical([toolResult.isError, toolResult.content]),
        isError: Boolean(toolResult.isError),
      });
    } else {
      // Multi-tool batch: match if this exact call + result appeared identically in the batch.
      const matchingCall = calls.find(c => canonical([c.name, c.arguments]) === target);
      const matchingRes = matchingCall ? batch.results.find(r => r.toolCallId === matchingCall.id) : undefined;
      if (!matchingCall || !matchingRes) break;
      recent.push({
        callKey: canonical([matchingCall.name, matchingCall.arguments]),
        resultKey: canonical([matchingRes.isError, matchingRes.content]),
        isError: Boolean(matchingRes.isError),
      });
    }
  }

  // 0. Immediate duplicate file mutation (`edit -> [edit]` or `write -> [write]` with identical args after success):
  // an additive edit (`newText` containing `oldText`) grows line counts on every call, changing `resultKey` while
  // corrupting the file on the very first repeat; an identical write with no intervening tool call is a pure no-op.
  if (MUTATING_FILE_TOOLS.has(name) && recent.length >= 1 && !recent[0]!.isError && recent[0]!.callKey === target) {
    return `${REPEAT_GUARD_PREFIX} ${name} 刚刚已以完全相同的参数成功修改过该文件，立即原样重复会导致重复插入或空转，本次未执行。请根据上一步返回的文件片段继续后续修改、运行验证或直接给出最终答案。`;
  }

  // 1. Consecutive identical calls (`A -> A -> [A]`): intercepts both repeated identical successes and
  // a 3rd identical failure before execution so reasoning sanitization can break `<think>` cloning;
  // if the model still repeats 3 blocked calls in a row, repeatedToolFailure terminates the turn cleanly.
  if (recent.length >= limit) {
    const streak = recent.slice(0, limit);
    if (streak.every(entry => !entry.isError && entry.callKey === target && entry.resultKey === streak[0]!.resultKey)) {
      return `${REPEAT_GUARD_PREFIX} ${name} 已连续 ${limit} 次以完全相同的参数调用并得到相同结果，本次未执行。请根据已有结果换一种操作，或给出最终答案。`;
    }
    if (streak.every(entry => entry.isError && entry.callKey === target && entry.resultKey === streak[0]!.resultKey)) {
      const noChangeHint = MUTATING_FILE_TOOLS.has(name)
        ? "文件未被修改（NO CHANGE APPLIED，严禁误以为上次修改已成功）。请先用 read 核对真实原文后再改，或改用 write 重写完整文件，不要原样重试。"
        : "请仔细根据上一条报错修改参数（如先用 read 核对真实内容或更换路径/命令），不要原样重试。";
      return `${REPEAT_GUARD_PREFIX} ${name} 已连续 ${limit} 次以完全相同的参数返回相同错误，本次未执行。${noChangeHint}`;
    }
  }

  // 2. Period-2 ping-pong loop (`A -> B -> A -> B -> [A]` or `[A blocked] -> [B]`): catches alternating read/check loops
  // (including mixed ok/error pairs) when neither operation's arguments nor observations changed across `limit` full cycles,
  // or when an identical successful file mutation repeats across `limit` cycles with shifting post-edit line counts.
  if (limit >= 2 && recent.length >= limit * 2) {
    const window = recent.slice(0, limit * 2); // newest-first: [B2, A2, B1, A1]
    const p0Call = window[0]!.callKey;
    const p0Res = window[0]!.resultKey;
    const p1Call = window[1]!.callKey;
    const p1Res = window[1]!.resultKey;
    if (p0Call !== p1Call) {
      let pingPong = true;
      const mutatingP1 = MUTATING_FILE_TOOLS.has(name) && target === p1Call && !window[1]!.isError;
      for (let i = 0; i < limit * 2; i++) {
        const entry = window[i]!;
        if (i % 2 === 0) {
          if (entry.callKey !== p0Call || (!mutatingP1 && entry.resultKey !== p0Res)) { pingPong = false; break; }
        } else {
          const sameResult = mutatingP1 ? !entry.isError : entry.resultKey === p1Res;
          if (entry.callKey !== p1Call || !sameResult) { pingPong = false; break; }
        }
      }
      if (pingPong && (target === p1Call || (prevWasRepeatGuardBlock && target === p0Call))) {
        const matchedEntry = target === p1Call ? window[1]! : window[0]!;
        if (MUTATING_FILE_TOOLS.has(name) && matchedEntry.isError) {
          return `${REPEAT_GUARD_PREFIX} ${name} 与另一操作已交替重复 ${limit} 轮且参数未变，本次未执行。文件未被修改（NO CHANGE APPLIED，严禁误以为上次修改已成功）；请先根据报错与文件原文修正参数后再修改，不要直接交卷或原样重试。`;
        }
        return `${REPEAT_GUARD_PREFIX} ${name} 与另一操作已交替重复 ${limit} 轮且参数未变，本次未执行。不要再重复同一操作，请直接执行下一步修改或给出最终答案。`;
      }
    }
  }
  return;
}

/** Block a 3rd consecutive worklist bookkeeping call (`todo_plan` / `todo_update`) when no workspace tool executed in between. */
export function repeatedWorklistSpin(messages: readonly Message[], name: string, limit = 2): string | undefined {
  if (limit === 0 || !WORKLIST_NAMES.has(name)) return;
  let index = messages.length - 1;
  if (messages[index]?.role === "assistant") index--;
  let consecutive = 0;
  while (index >= 1 && consecutive < limit) {
    if (messages[index]?.role !== "toolResult") return;
    while (index >= 0 && messages[index]?.role === "toolResult") index--;
    const assistant = messages[index];
    if (assistant?.role !== "assistant") return;
    const calls = assistant.content.filter((block) => block.type === "toolCall");
    if (!calls.length || !calls.every((call) => WORKLIST_NAMES.has(call.name))) return;
    consecutive++;
    index--;
  }
  if (consecutive < limit) return;
  return `${WORKLIST_SPIN_PREFIX} 已连续调用 ${consecutive} 次工单工具而未执行工作区工具，本次未执行。请先使用工作区工具（read/edit/write/bash）推进当前子目标，若全部子目标均已完成请直接作答。`;
}
