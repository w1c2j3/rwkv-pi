import { randomUUID } from "node:crypto";
import { Agent, fetch as undiciFetch } from "undici";
import type { ProviderStreams } from "@earendil-works/pi-ai";
import { isToolErrorObservation, REPEAT_GUARD_PREFIX, repeatedToolFailure, TARGET_GUARD_PREFIX, WORKLIST_SPIN_PREFIX } from "./loop-guard.js";
import { computeFoldedUnreadPaths, foldAutoFoldRequest, setFoldedUnreadPaths } from "./auto-fold.js";
import { isContinuationBackend, type RwkvConfig, type ThinkingHistoryMode } from "./config.js";
import { foldEpochRequest } from "./epoch.js";
import { lightningFetch } from "./lightning.js";
import { countTokensLocal } from "./local-tokenizer.js";
import { object } from "./tasks.js";
import { estimateRwkvTokens, foldWorklistRequest } from "./worklist.js";
import { foldWorkingSetRequest } from "./working-set.js";

export { isToolErrorObservation };

function clearAssistantReasoning(msg: Record<string, any>): Record<string, any> {
  const hasR1 = typeof msg.reasoning_content === "string" && msg.reasoning_content.length > 0;
  const hasR2 = typeof msg.reasoning === "string" && msg.reasoning.length > 0;
  if (!hasR1 && !hasR2 && msg.reasoning === undefined) return msg;
  const copy: Record<string, any> = { ...msg };
  delete copy.reasoning;
  if (Array.isArray(copy.tool_calls) && copy.tool_calls.length > 0) {
    copy.reasoning_content = "";
  } else if (copy.reasoning_content !== undefined) {
    delete copy.reasoning_content;
  }
  return copy;
}

export function applyThinkingHistoryPolicy(
  messages: readonly Record<string, any>[],
  policy: ThinkingHistoryMode,
): { messages: Record<string, any>[]; mutated: boolean } {
  if (policy === "full") return { messages: messages as Record<string, any>[], mutated: false };
  let lastAssistantIdx = -1;
  if (policy === "keep-last-1") {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i]?.role === "assistant") {
        lastAssistantIdx = i;
        break;
      }
    }
  }
  let mutated = false;
  const out = messages.map((msg, idx) => {
    if (msg?.role !== "assistant") return msg;
    if (policy === "keep-last-1" && idx === lastAssistantIdx) return msg;
    const cleared = clearAssistantReasoning(msg);
    if (cleared !== msg) mutated = true;
    return cleared;
  });
  return { messages: out, mutated };
}

export function sanitizeRwkvPayload(
  payload: Record<string, unknown>,
  thinkingHistory: ThinkingHistoryMode = "full",
): Record<string, unknown> {
  const raw = Array.isArray(payload.messages) ? (payload.messages as Record<string, any>[]) : undefined;
  if (!raw || raw.length < 2) return payload;
  const declaredNames = Array.isArray(payload.tools)
    ? payload.tools.map((t: any) => t?.function?.name ?? t?.name).filter((n: unknown): n is string => typeof n === "string" && n.length > 0)
    : [];
  const declaredHint = declaredNames.length > 0
    ? ` Use only the declared tools: ${declaredNames.map((n) => (n === "write" ? "write (creates parent directories automatically)" : n)).join(", ")}.`
    : "";

  const clearAssistantIndices = new Set<number>();
  let mutated = false;
  const markStreak = (toolIdx: number, depth: number) => {
    for (let step = 0, cur = toolIdx - 1; step < depth && cur >= 0; cur--) {
      const m = raw[cur];
      if (m?.role === "user") break;
      if (m?.role === "assistant" && Array.isArray(m.tool_calls)) {
        clearAssistantIndices.add(cur);
        step++;
      }
    }
  };
  const withHints = raw.map((msg, idx) => {
    if (msg?.role === "assistant") {
      const r1 = typeof msg.reasoning_content === "string" ? msg.reasoning_content : undefined;
      const r2 = typeof msg.reasoning === "string" ? msg.reasoning : undefined;
      if ((r1 && /<\/?think>/i.test(r1)) || (r2 && /<\/?think>/i.test(r2))) {
        mutated = true;
        const cleaned: Record<string, any> = { ...msg };
        if (r1 !== undefined) cleaned.reasoning_content = r1.replace(/<\/?think>/gi, "");
        if (r2 !== undefined) cleaned.reasoning = r2.replace(/<\/?think>/gi, "");
        return cleaned;
      }
      return msg;
    }
    if (msg?.role === "system" && typeof msg.content === "string" && /[A-Za-z]:\\/.test(msg.content)) {
      const normalized = msg.content.replace(/[A-Za-z]:\\[^\s<>"'`)]+/g, (m: string) => m.replaceAll("\\", "/"));
      if (normalized !== msg.content) {
        mutated = true;
        return { ...msg, content: normalized };
      }
    }
    if (msg?.role !== "tool" || typeof msg.tool_call_id !== "string") return msg;
    const text = typeof msg.content === "string"
      ? msg.content
      : Array.isArray(msg.content) ? msg.content.map((p: any) => (typeof p?.text === "string" ? p.text : "")).join("\n") : "";
    const trimmed = text.trim();
    if (trimmed.startsWith(REPEAT_GUARD_PREFIX) || trimmed.startsWith(TARGET_GUARD_PREFIX) || trimmed.startsWith(WORKLIST_SPIN_PREFIX)) {
      markStreak(idx, 3);
      return msg;
    }
    // Clear the failed turn's `<think>` right away so RWKV-7 does not clone the same broken plan/command next turn.
    const failedObs = isToolErrorObservation(trimmed);
    if (failedObs) {
      markStreak(idx, 1);
    }
    // Also clear cloned `<think>` after 2 consecutive identical tool-call observations so Request #3 gets a clean recovery shot.
    if (idx >= 3 && raw[idx - 1]?.role === "assistant" && raw[idx - 2]?.role === "tool" && raw[idx - 3]?.role === "assistant") {
      const prevContent = typeof raw[idx - 2]!.content === "string" ? raw[idx - 2]!.content.trim() : "";
      const c1 = JSON.stringify((raw[idx - 1]!.tool_calls ?? []).map((c: any) => [c?.function?.name, c?.function?.arguments]));
      const c0 = JSON.stringify((raw[idx - 3]!.tool_calls ?? []).map((c: any) => [c?.function?.name, c?.function?.arguments]));
      if (c1 !== "[]" && c1 === c0 && trimmed && (trimmed === prevContent || failedObs)) {
        markStreak(idx, 2);
      }
    }
    if (/^Tool \S+ not found\.?$/.test(trimmed) && declaredHint) {
      markStreak(idx, 1);
      mutated = true;
      return { ...msg, content: `${trimmed.replace(/\.$/, "")}.${declaredHint}` };
    }
    return msg;
  });

  const policyApplied = applyThinkingHistoryPolicy(withHints, thinkingHistory);
  if (policyApplied.mutated) mutated = true;
  const afterPolicy = policyApplied.messages;

  if (clearAssistantIndices.size === 0) return mutated ? { ...payload, messages: afterPolicy } : payload;
  const next = afterPolicy.map((msg, idx) => {
    if (!clearAssistantIndices.has(idx)) return msg;
    const cleared = clearAssistantReasoning(msg);
    if (cleared !== msg) mutated = true;
    return cleared;
  });
  return mutated ? { ...payload, messages: next } : payload;
}

export interface HistoryFoldConfig {
  readonly historyMode: RwkvConfig["historyMode"];
  readonly autoFoldBudgetTokens?: number;
  readonly autoFoldTargetTokens?: number;
  readonly autoFoldHardCapTokens?: number;
  readonly autoFoldBackboneMaxTokens?: number;
  readonly epochBudgetTokens: number;
  readonly epochHardSlackTokens?: number;
  readonly epochBackboneMaxTokens?: number;
  readonly epochKeepRecentPairs: number;
  readonly epochMaxResultTokens: number;
  readonly epochPinnedReadTokens?: number;
  readonly worklistBudgetTokens: number;
  readonly worklistKeepRecentPairs: number;
  readonly worklistFoldTriggerTokens: number;
  readonly workingSetBudgetTokens?: number;
  readonly workingSetToolBudgetTokens?: number;
  readonly workingSetDocChars?: number;
  readonly workingSetExternalizeTokens?: number;
  readonly localTokenizer?: boolean;
  readonly vocabPath?: string;
}

/** Shared history folding dispatcher wired with exact local token counting when available. */
export function foldHistoryRequest(
  payload: Record<string, unknown>,
  config: HistoryFoldConfig,
): Record<string, unknown> {
  const countTokens = config.localTokenizer !== false
    ? (text: string) => countTokensLocal(text, config.vocabPath) ?? estimateRwkvTokens(text)
    : undefined;
  if (config.historyMode === "auto-fold") {
    return foldAutoFoldRequest(payload, {
      ...(config.autoFoldBudgetTokens !== undefined ? { budgetTokens: config.autoFoldBudgetTokens } : {}),
      ...(config.autoFoldTargetTokens !== undefined ? { targetTokens: config.autoFoldTargetTokens } : {}),
      ...(config.autoFoldHardCapTokens !== undefined ? { hardCapTokens: config.autoFoldHardCapTokens } : {}),
      ...(config.autoFoldBackboneMaxTokens !== undefined ? { backboneMaxTokens: config.autoFoldBackboneMaxTokens } : {}),
      ...(countTokens ? { countTokens } : {}),
    }).request;
  }
  if (config.historyMode === "epoch") {
    return foldEpochRequest(payload, {
      budgetTokens: config.epochBudgetTokens,
      ...(config.epochHardSlackTokens !== undefined ? { hardCapTokens: config.epochBudgetTokens + config.epochHardSlackTokens } : {}),
      ...(config.epochBackboneMaxTokens !== undefined ? { backboneMaxTokens: config.epochBackboneMaxTokens } : {}),
      keepRecentPairs: config.epochKeepRecentPairs,
      maxResultTokens: config.epochMaxResultTokens,
      ...(config.epochPinnedReadTokens !== undefined ? { maxPinnedReadTokens: config.epochPinnedReadTokens } : {}),
      ...(countTokens ? { countTokens } : {}),
    }).request;
  }
  if (config.historyMode === "worklist") {
    return foldWorklistRequest(payload, {
      budgetTokens: config.worklistBudgetTokens,
      keepRecentPairs: config.worklistKeepRecentPairs,
      foldTriggerTokens: config.worklistFoldTriggerTokens,
      ...(countTokens ? { countTokens } : {}),
    }).request;
  }
  if (config.historyMode === "working-set") {
    return foldWorkingSetRequest(payload, {
      budgetTokens: config.workingSetBudgetTokens,
      ...(config.workingSetToolBudgetTokens !== undefined ? { toolBudgetTokens: config.workingSetToolBudgetTokens } : {}),
      docChars: config.workingSetDocChars,
      ...(config.workingSetExternalizeTokens !== undefined ? { externalizeTokens: config.workingSetExternalizeTokens } : {}),
      keepRecentPairs: config.epochKeepRecentPairs,
      maxResultTokens: config.epochMaxResultTokens,
      ...(countTokens ? { countTokens } : {}),
    }).request;
  }
  return payload;
}

// A long prefill may emit no SSE content. AbortSignal still cancels immediately.
const timeoutMs = 7_200_000;
const dispatcher = new Agent({ headersTimeout: timeoutMs, bodyTimeout: timeoutMs });
// Node's bundled fetch and an independently installed dispatcher can use different protocols.
const fetchWithDispatcher = undiciFetch as unknown as typeof fetch;
export const rwkvFetch: typeof fetch = (input, init) => fetchWithDispatcher(input, { ...init, dispatcher } as RequestInit);

export function withRwkvTransport(
  api: ProviderStreams,
  repeatFailureLimit = 3,
  config?: RwkvConfig,
  onPayloadMessages?: (messages: readonly Record<string, any>[]) => void,
  getHistoryModeOverride?: () => RwkvConfig["historyMode"] | undefined,
  defaultSessionId?: string,
): ProviderStreams {
  const fallbackSessionId = defaultSessionId ?? randomUUID();
  const wrap = (method: "stream" | "streamSimple"): ProviderStreams["stream"] => (model, context, options) => {
    const effectiveSessionId = config?.sessionId ?? options?.sessionId ?? fallbackSessionId;
    const modeOverride = getHistoryModeOverride?.();
    const effectiveConfig = config
      ? { ...config, sessionId: effectiveSessionId, ...(modeOverride ? { historyMode: modeOverride } : {}) }
      : undefined;
    return api[method](model, context, {
      ...options, timeoutMs: options?.timeoutMs ?? timeoutMs,
      fetch: effectiveConfig && isContinuationBackend(effectiveConfig.backend) ? lightningFetch(effectiveConfig, options?.fetch ?? rwkvFetch) : options?.fetch ?? rwkvFetch,
      onPayload: async (payload, requestModel) => {
        const failure = repeatedToolFailure(context.messages, repeatFailureLimit);
        // Throw inside pi-ai's stream error handling, before sending another request.
        if (failure) throw new Error(failure);
        const thinkingHistory = effectiveConfig?.thinkingHistory ?? "full";
        const sanitized = object(payload) ? sanitizeRwkvPayload(payload, thinkingHistory) : payload;
        const nextPayload = object(sanitized) && effectiveConfig
          ? foldHistoryRequest(sanitized, effectiveConfig)
          : sanitized;
        if (object(sanitized) && Array.isArray(sanitized.messages) && object(nextPayload) && Array.isArray(nextPayload.messages)) {
          setFoldedUnreadPaths(
            effectiveSessionId,
            computeFoldedUnreadPaths(sanitized.messages as Record<string, any>[], nextPayload.messages as Record<string, any>[]),
          );
        }
        if (object(nextPayload) && Array.isArray(nextPayload.messages)) {
          onPayloadMessages?.(nextPayload.messages as Record<string, any>[]);
        }
        return options?.onPayload ? options.onPayload(nextPayload, requestModel) : nextPayload;
      },
    });
  };
  return { ...api, stream: wrap("stream"), streamSimple: wrap("streamSimple") };
}
