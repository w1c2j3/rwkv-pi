import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";

export type ThinkingHistoryMode = "strip-all" | "keep-last-1" | "full";
export type ThinkingModeOverride = "auto" | "full" | "off";
export type RwkvBackend = "lightning" | "irwkv" | "openai";

/** True for raw text-continuation RWKV engines that use the shared client renderer and parser. */
export function isContinuationBackend(backend: RwkvBackend): backend is "lightning" | "irwkv" {
  return backend === "lightning" || backend === "irwkv";
}

export interface RwkvSamplingConfig {
  temperature?: number;
  topP?: number;
  topK?: number;
  alphaPresence?: number;
  alphaFrequency?: number;
  alphaDecay?: number;
}

export interface RwkvConfig {
  backend: RwkvBackend;
  baseUrl: string;
  modelId: string;
  apiKey: string;
  contextWindow: number;
  maxTokens: number;
  toolFormat: "xml" | "json" | "native";
  promptTemplate: "xml" | "json" | "g1";
  repeatFailureLimit: number;
  /** Pass envelope-complete but invalid calls to pi's native validation (tool error result) instead of aborting the turn. */
  toolCallRecovery: boolean;
  /** Block an identical tool call after this many identical consecutive calls with identical results (0 disables). */
  identicalCallLimit: number;
  /** Block a path-based call after this many consecutive failures of that tool on that path (0 disables). */
  targetFailureLimit: number;
  /** Recall-tolerant read/edit/write/ls execution (src/tolerant-tools.ts); prompts are unchanged. */
  toolTolerance: boolean;
  /** auto-fold (default, DSH v2): immediate prior-turn compaction + 13.5k->9k batch in-place masking + 14.5k stage archive; full: complete conversation history; epoch: deterministic State Ledger folding at 12k; worklist: Stateful Work List folding (`todo_plan` + `todo_update`); working-set: structure-aware indexed retrieval + sandwich working set. */
  historyMode: "auto-fold" | "full" | "epoch" | "worklist" | "working-set";
  /** How prior assistant `<think>` blocks are replayed (`RWKV_THINKING_HISTORY`, default `full`): `full` keeps past `<think>` in history; `keep-last-1` keeps only the most recent turn's `<think>`; `strip-all` clears completed `<think>` to `<think></think>`. */
  thinkingHistory: ThinkingHistoryMode;
  /** Optional override for turn thinking prefix (`RWKV_THINKING_MODE`: `auto` | `full` | `off`). Unset preserves request `chat_template_kwargs`. */
  thinkingMode?: ThinkingModeOverride;
  /** Exact RWKV token budget per tool result before head/tail truncation + spill (`RWKV_RESULT_TOKEN_BUDGET`, default 3000; 0 disables). */
  resultTokenBudget?: number;
  /** Optional auto-fold token thresholds for long-context models (`RWKV_AUTOFOLD_BUDGET_TOKENS`, `RWKV_AUTOFOLD_TARGET_TOKENS`, `RWKV_AUTOFOLD_HARD_CAP_TOKENS`); unset preserves legacy 13500/9000/14500 defaults. */
  autoFoldBudgetTokens?: number;
  autoFoldTargetTokens?: number;
  autoFoldHardCapTokens?: number;
  /** Combined budget for completed user turns after compaction. Zero drops all prior turns. */
  autoFoldBackboneMaxTokens?: number;
  epochBudgetTokens: number;
  epochHardSlackTokens?: number;
  epochBackboneMaxTokens?: number;
  epochKeepRecentPairs: number;
  epochMaxResultTokens: number;
  epochPinnedReadTokens?: number;
  worklistBudgetTokens: number;
  worklistKeepRecentPairs: number;
  worklistFoldTriggerTokens: number;
  workingSetBudgetTokens?: number;
  workingSetToolBudgetTokens?: number;
  workingSetDocChars?: number;
  workingSetExternalizeTokens?: number;
  sampling?: RwkvSamplingConfig;
  /** Sticky session affinity header (`X-RWKV-Session-Id`) for RWKV_Lightning_CUDA_router prefix caching. */
  sessionId?: string;
  /** Count prompt and completion tokens locally via the pinned in-memory Lightning byte-trie (`RWKV_LOCAL_TOKENIZER`, default true) to avoid 2 remote `/v1/tokens/count` RTTs per step. */
  localTokenizer?: boolean;
  /** Optional explicit path to `rwkv_vocab_v20230424.txt` (`RWKV_VOCAB_PATH`) for local token counting. */
  vocabPath?: string;
  /** Hard token budget for an unclosed `<think>` block (`RWKV_MAX_THINKING_TOKENS`, default 4096; 0 disables). Exceeding it cancels, trims, closes `</think>`, and continues cleanly. */
  maxThinkingTokens?: number;
  /** Max silence between SSE chunks on an open Lightning stream in ms (`RWKV_STREAM_IDLE_TIMEOUT_MS`, default 180000; 0 disables). */
  streamIdleTimeoutMs?: number;
  /** Optional max wait before the first SSE chunk (prefill) in ms (`RWKV_PREFILL_TIMEOUT_MS`; defaults to `streamIdleTimeoutMs`). */
  prefillTimeoutMs?: number;
  adapterId?: string;
  adapterVersion?: string;
  adapterScale?: number;
  /** Optional pre-uploaded Lightning initial state ID (`RWKV_STATE_ID`, from `/v1/state/upload`). */
  stateId?: string;
}

/** Unsigned decimal integer from the environment, at least `min`. */
/** Where traces and participation records go: RWKV_PI_DATA_ROOT, else $XDG_DATA_HOME/rwkv-pi, else ~/.local/share/rwkv-pi. */
export function dataRoot(env: NodeJS.ProcessEnv = process.env): string {
  const explicit = env.RWKV_PI_DATA_ROOT?.trim();
  if (explicit) return resolve(explicit);
  return resolve(env.XDG_DATA_HOME?.trim() || join(homedir(), ".local", "share"), "rwkv-pi");
}

/** The data root, ready for writing. An explicit root must already exist: an unmounted disk never silently falls back. */
export function requireDataRoot(env: NodeJS.ProcessEnv = process.env): string {
  const root = dataRoot(env);
  if (env.RWKV_PI_DATA_ROOT?.trim()) {
    if (!existsSync(root)) throw new Error(`Data root ${root} is not available; mount it or change RWKV_PI_DATA_ROOT.`);
  } else mkdirSync(root, { recursive: true });
  return root;
}

export function envInteger(env: NodeJS.ProcessEnv, name: string, fallback: number, min: number): number {
  const raw = env[name]?.trim();
  if (!raw) return fallback;
  const value = Number(raw);
  if (!/^\d+$/.test(raw) || !Number.isSafeInteger(value) || value < min) {
    throw new Error(`${name} must be ${min === 0 ? "0 (disabled) or " : ""}a positive integer.`);
  }
  return value;
}

function optionalEnvFloat(
  env: NodeJS.ProcessEnv,
  name: string,
  valid: (value: number) => boolean,
  requirement: string,
): number | undefined {
  const raw = env[name]?.trim();
  if (!raw) return undefined;
  const value = Number(raw);
  if (!Number.isFinite(value) || !valid(value)) throw new Error(`${name} ${requirement}`);
  return value;
}

export function readSamplingConfig(env: NodeJS.ProcessEnv = process.env): RwkvSamplingConfig | undefined {
  const temperature = optionalEnvFloat(env, "RWKV_TEMPERATURE", (v) => v >= 0, "must be a finite number >= 0.");
  const topP = optionalEnvFloat(env, "RWKV_TOP_P", (v) => v > 0 && v <= 1, "must be in (0, 1].");
  const topK = env.RWKV_TOP_K?.trim() ? envInteger(env, "RWKV_TOP_K", 1, 1) : undefined;
  const alphaPresence = optionalEnvFloat(env, "RWKV_ALPHA_PRESENCE", (v) => v >= 0, "must be a finite number >= 0.");
  const alphaFrequency = optionalEnvFloat(env, "RWKV_ALPHA_FREQUENCY", (v) => v >= 0, "must be a finite number >= 0.");
  const alphaDecay = optionalEnvFloat(env, "RWKV_ALPHA_DECAY", (v) => v > 0 && v <= 1, "must be in (0, 1].");
  const sampling: RwkvSamplingConfig = {
    ...(temperature !== undefined ? { temperature } : {}),
    ...(topP !== undefined ? { topP } : {}),
    ...(topK !== undefined ? { topK } : {}),
    ...(alphaPresence !== undefined ? { alphaPresence } : {}),
    ...(alphaFrequency !== undefined ? { alphaFrequency } : {}),
    ...(alphaDecay !== undefined ? { alphaDecay } : {}),
  };
  return Object.keys(sampling).length > 0 ? sampling : undefined;
}

export function readConfig(env: NodeJS.ProcessEnv = process.env): RwkvConfig {
  const rawUrl = env.RWKV_BASE_URL?.trim() || "http://127.0.0.1:8000/v1";
  let url: URL;
  try {
    url = new URL(rawUrl);
  } catch {
    throw new Error("RWKV_BASE_URL must be an absolute http(s) API URL, ending in /v1.");
  }
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error("RWKV_BASE_URL must use http(s) without credentials, query parameters, or fragments.");
  }
  const trimmedPath = url.pathname.replace(/\/+$/, "");
  if (trimmedPath.endsWith("/chat/completions") || trimmedPath.endsWith("/completions") || trimmedPath.endsWith("/responses")) {
    throw new Error("RWKV_BASE_URL must point to the API root (for example /v1), not an endpoint path.");
  }

  const positiveInteger = (name: string, fallback: number) => envInteger(env, name, fallback, 1);
  const contextWindow = positiveInteger("RWKV_CONTEXT_WINDOW", 131072);
  const backend = env.RWKV_BACKEND?.trim() || "lightning";
  if (!["lightning", "irwkv", "openai"].includes(backend)) throw new Error("RWKV_BACKEND must be lightning, irwkv, or openai.");
  const continuation = isContinuationBackend(backend as RwkvBackend);
  const toolFormat = env.RWKV_TOOL_FORMAT?.trim() || (continuation ? "xml" : "native");
  if (continuation ? !["xml", "json"].includes(toolFormat) : toolFormat !== "native") throw new Error("Lightning and iRWKV require client XML or JSON parsing; legacy OpenAI requires native tool calls.");
  const promptTemplate = env.RWKV_PROMPT_TEMPLATE?.trim() || (toolFormat === "json" ? "json" : "xml");
  if (!["xml", "json", "g1"].includes(promptTemplate)) throw new Error("RWKV_PROMPT_TEMPLATE must be xml, json or g1.");
  if (continuation && promptTemplate !== toolFormat) throw new Error("Lightning and iRWKV prompt template must match tool format.");
  const maxTokens = positiveInteger("RWKV_MAX_TOKENS", 16384);
  const repeatFailureLimit = envInteger(env, "RWKV_REPEAT_FAILURE_LIMIT", 3, 0);
  if (repeatFailureLimit === 1) throw new Error("RWKV_REPEAT_FAILURE_LIMIT must be 0 (disabled) or an integer >= 2.");
  const recoveryRaw = env.RWKV_TOOL_CALL_RECOVERY?.trim() || "1";
  if (!["0", "1"].includes(recoveryRaw)) throw new Error("RWKV_TOOL_CALL_RECOVERY must be 0 or 1.");
  const identicalCallLimit = envInteger(env, "RWKV_IDENTICAL_CALL_LIMIT", 2, 0);
  const targetFailureLimit = envInteger(env, "RWKV_TARGET_FAILURE_LIMIT", 3, 0);
  if (targetFailureLimit === 1) throw new Error("RWKV_TARGET_FAILURE_LIMIT must be 0 (disabled) or an integer >= 2.");
  const toleranceRaw = env.RWKV_TOOL_TOLERANCE?.trim() || "1";
  if (!["0", "1"].includes(toleranceRaw)) throw new Error("RWKV_TOOL_TOLERANCE must be 0 or 1.");
  const historyMode = env.RWKV_HISTORY_MODE?.trim() || "auto-fold";
  if (!["auto-fold", "full", "epoch", "worklist", "working-set"].includes(historyMode)) throw new Error("RWKV_HISTORY_MODE must be auto-fold, full, epoch, worklist, or working-set.");
  const thinkingHistory = env.RWKV_THINKING_HISTORY?.trim() || "full";
  if (!["strip-all", "keep-last-1", "full"].includes(thinkingHistory)) throw new Error("RWKV_THINKING_HISTORY must be strip-all, keep-last-1, or full.");
  const thinkingModeRaw = env.RWKV_THINKING_MODE?.trim() || undefined;
  if (thinkingModeRaw && !["auto", "full", "off"].includes(thinkingModeRaw)) {
    throw new Error("RWKV_THINKING_MODE must be auto, full, or off.");
  }
  const resultTokenBudget = envInteger(env, "RWKV_RESULT_TOKEN_BUDGET", 3000, 0);
  const autoFoldBudgetTokens = env.RWKV_AUTOFOLD_BUDGET_TOKENS?.trim() ? positiveInteger("RWKV_AUTOFOLD_BUDGET_TOKENS", 13500) : undefined;
  const autoFoldTargetTokens = env.RWKV_AUTOFOLD_TARGET_TOKENS?.trim() ? positiveInteger("RWKV_AUTOFOLD_TARGET_TOKENS", 9000) : undefined;
  const autoFoldHardCapTokens = env.RWKV_AUTOFOLD_HARD_CAP_TOKENS?.trim() ? positiveInteger("RWKV_AUTOFOLD_HARD_CAP_TOKENS", 14500) : undefined;
  const autoFoldBackboneMaxTokens = env.RWKV_AUTOFOLD_BACKBONE_MAX_TOKENS?.trim() ? envInteger(env, "RWKV_AUTOFOLD_BACKBONE_MAX_TOKENS", 2000, 0) : undefined;
  const epochBudgetTokens = positiveInteger("RWKV_EPOCH_BUDGET_TOKENS", 12000);
  const epochHardSlackTokens = env.RWKV_EPOCH_HARD_SLACK_TOKENS?.trim() ? envInteger(env, "RWKV_EPOCH_HARD_SLACK_TOKENS", 2800, 0) : undefined;
  const epochBackboneMaxTokens = env.RWKV_EPOCH_BACKBONE_MAX_TOKENS?.trim() ? envInteger(env, "RWKV_EPOCH_BACKBONE_MAX_TOKENS", 4400, 0) : undefined;
  const epochKeepRecentPairs = envInteger(env, "RWKV_EPOCH_KEEP_RECENT_PAIRS", 2, 1);
  const epochMaxResultTokens = envInteger(env, "RWKV_EPOCH_MAX_RESULT_TOKENS", 2400, 0);
  const epochPinnedReadTokens = env.RWKV_EPOCH_PINNED_READ_TOKENS?.trim() ? envInteger(env, "RWKV_EPOCH_PINNED_READ_TOKENS", 2200, 0) : undefined;
  const worklistBudgetTokens = positiveInteger("RWKV_WORKLIST_BUDGET_TOKENS", 12000);
  const worklistKeepRecentPairs = envInteger(env, "RWKV_WORKLIST_KEEP_RECENT_PAIRS", 2, 0);
  const worklistFoldTriggerTokens = envInteger(env, "RWKV_WORKLIST_FOLD_TRIGGER_TOKENS", 6144, 0);
  const workingSetBudgetTokens = env.RWKV_WORKING_SET_BUDGET_TOKENS?.trim() ? positiveInteger("RWKV_WORKING_SET_BUDGET_TOKENS", 3000) : undefined;
  const workingSetToolBudgetTokens = env.RWKV_WORKING_SET_TOOL_BUDGET_TOKENS?.trim() ? positiveInteger("RWKV_WORKING_SET_TOOL_BUDGET_TOKENS", 12000) : undefined;
  const workingSetDocChars = env.RWKV_WORKING_SET_DOC_CHARS?.trim() ? positiveInteger("RWKV_WORKING_SET_DOC_CHARS", 3200) : undefined;
  const workingSetExternalizeTokens = env.RWKV_WORKING_SET_EXTERNALIZE_TOKENS?.trim() ? positiveInteger("RWKV_WORKING_SET_EXTERNALIZE_TOKENS", 1200) : undefined;
  if (maxTokens >= contextWindow) {
    throw new Error("RWKV_MAX_TOKENS must be smaller than RWKV_CONTEXT_WINDOW to leave room for the prompt.");
  }
  const sampling = readSamplingConfig(env);
  if (backend === "irwkv") {
    if (sampling?.alphaPresence !== undefined && sampling.alphaPresence > 2) throw new Error("RWKV_ALPHA_PRESENCE must be <= 2 for iRWKV.");
    if (sampling?.alphaFrequency !== undefined && sampling.alphaFrequency > 2) throw new Error("RWKV_ALPHA_FREQUENCY must be <= 2 for iRWKV.");
  }
  const sessionId = env.RWKV_SESSION_ID?.trim() || undefined;
  if (sessionId && /[\r\n\0]/.test(sessionId)) throw new Error("RWKV_SESSION_ID must not contain control characters.");
  const localTokRaw = env.RWKV_LOCAL_TOKENIZER?.trim() || "1";
  if (!["0", "1"].includes(localTokRaw)) throw new Error("RWKV_LOCAL_TOKENIZER must be 0 or 1.");
  const vocabPath = env.RWKV_VOCAB_PATH?.trim() || undefined;
  const maxThinkingTokens = envInteger(env, "RWKV_MAX_THINKING_TOKENS", 4096, 0);
  const streamIdleTimeoutMs = envInteger(env, "RWKV_STREAM_IDLE_TIMEOUT_MS", 180_000, 0);
  const prefillTimeoutMs = env.RWKV_PREFILL_TIMEOUT_MS?.trim() ? envInteger(env, "RWKV_PREFILL_TIMEOUT_MS", 180_000, 0) : undefined;
  const adapterId = env.RWKV_ADAPTER_ID?.trim() || undefined;
  const adapterVersion = env.RWKV_ADAPTER_VERSION?.trim() || undefined;
  const adapterScale = env.RWKV_ADAPTER_SCALE?.trim() ? Number(env.RWKV_ADAPTER_SCALE) : undefined;
  if ((adapterVersion || adapterScale !== undefined) && !adapterId) throw new Error("RWKV_ADAPTER_ID is required for adapter version or scale.");
  if (adapterScale !== undefined && !Number.isFinite(adapterScale)) throw new Error("RWKV_ADAPTER_SCALE must be finite.");
  if (adapterId && backend !== "lightning") throw new Error("Adapter selection requires the Lightning backend.");
  const stateId = env.RWKV_STATE_ID?.trim() || undefined;
  if (stateId && /[\r\n\0]/.test(stateId)) throw new Error("RWKV_STATE_ID must not contain control characters.");
  if (stateId && backend !== "lightning") throw new Error("RWKV_STATE_ID requires the Lightning backend.");
  const keyFile = env.RWKV_API_KEY_FILE?.trim();
  const apiKey = env.RWKV_API_KEY?.trim()
    || (keyFile ? readFileSync(keyFile, "utf8").trim() : "rwkv-local");
  if (!apiKey) throw new Error(`RWKV_API_KEY_FILE is empty: ${keyFile}`);
  if (/[\r\n\0]/.test(apiKey)) throw new Error("RWKV_API_KEY must not contain control characters.");
  const normalizedBaseUrl = url.toString().replace(/\/+$/, "");
  const baseUrl = backend === "irwkv" && trimmedPath === "" ? `${normalizedBaseUrl}/v1` : normalizedBaseUrl;
  return {
    backend: backend as RwkvConfig["backend"],
    baseUrl,
    modelId: env.RWKV_MODEL?.trim() || "rwkv7",
    apiKey,
    contextWindow,
    maxTokens,
    repeatFailureLimit,
    toolCallRecovery: recoveryRaw === "1",
    identicalCallLimit,
    targetFailureLimit,
    toolTolerance: toleranceRaw === "1",
    historyMode: historyMode as RwkvConfig["historyMode"],
    thinkingHistory: thinkingHistory as ThinkingHistoryMode,
    ...(thinkingModeRaw ? { thinkingMode: thinkingModeRaw as ThinkingModeOverride } : {}),
    resultTokenBudget,
    ...(autoFoldBudgetTokens !== undefined ? { autoFoldBudgetTokens } : {}),
    ...(autoFoldTargetTokens !== undefined ? { autoFoldTargetTokens } : {}),
    ...(autoFoldHardCapTokens !== undefined ? { autoFoldHardCapTokens } : {}),
    ...(autoFoldBackboneMaxTokens !== undefined ? { autoFoldBackboneMaxTokens } : {}),
    epochBudgetTokens,
    ...(epochHardSlackTokens !== undefined ? { epochHardSlackTokens } : {}),
    ...(epochBackboneMaxTokens !== undefined ? { epochBackboneMaxTokens } : {}),
    epochKeepRecentPairs,
    epochMaxResultTokens,
    ...(epochPinnedReadTokens !== undefined ? { epochPinnedReadTokens } : {}),
    worklistBudgetTokens,
    worklistKeepRecentPairs,
    worklistFoldTriggerTokens,
    ...(workingSetBudgetTokens !== undefined ? { workingSetBudgetTokens } : {}),
    ...(workingSetToolBudgetTokens !== undefined ? { workingSetToolBudgetTokens } : {}),
    ...(workingSetDocChars !== undefined ? { workingSetDocChars } : {}),
    ...(workingSetExternalizeTokens !== undefined ? { workingSetExternalizeTokens } : {}),
    ...(sampling ? { sampling } : {}),
    ...(sessionId ? { sessionId } : {}),
    localTokenizer: localTokRaw === "1",
    ...(vocabPath ? { vocabPath } : {}),
    maxThinkingTokens,
    streamIdleTimeoutMs,
    ...(prefillTimeoutMs !== undefined ? { prefillTimeoutMs } : {}),
    ...(adapterId ? { adapterId } : {}),
    ...(adapterVersion ? { adapterVersion } : {}),
    ...(adapterScale !== undefined ? { adapterScale } : {}),
    ...(stateId ? { stateId } : {}),
    toolFormat: toolFormat as RwkvConfig["toolFormat"],
    promptTemplate: promptTemplate as RwkvConfig["promptTemplate"],
  };
}
