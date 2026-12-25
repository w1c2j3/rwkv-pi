import type { RwkvConfig } from "./config.js";
import { countTokensLocal } from "./local-tokenizer.js";
import { promptForRequest, STOP_TEXTS } from "./prompt.js";
import { findRepeatedProseCutIndex, repeatedProse } from "./stall-detector.js";
import { estimateRwkvTokens } from "./worklist.js";
import { ContinuationParser, parseCalls } from "./xml.js";

const RETRYABLE_HTTP_STATUSES = new Set([429, 502, 503, 504]);
const TRANSIENT_FETCH_ERROR_RE = /ECONNREFUSED|ECONNRESET|EPIPE|socket hang up|fetch failed|UND_ERR_SOCKET|UND_ERR_CONNECT/i;

// One-shot handoff cache: `budgetRwkvRequest` deposits a fresh token count that `lightningFetch`
// consumes once immediately afterward, eliminating duplicate tokenization / `/v1/tokens/count` RTTs
// without ever serving stale counts across independent requests.
const PENDING_COUNT_TTL_MS = 5_000;
const pendingPromptCounts = new Map<string, { count: number; ts: number }>();

export function depositPendingPromptCount(config: RwkvConfig, prompt: string, count: number): void {
  const key = `${config.baseUrl}\0${config.localTokenizer !== false ? "local" : "remote"}\0${prompt}`;
  pendingPromptCounts.set(key, { count, ts: Date.now() });
  if (pendingPromptCounts.size > 64) {
    const oldest = pendingPromptCounts.keys().next().value;
    if (oldest !== undefined) pendingPromptCounts.delete(oldest);
  }
}

function consumePendingPromptCount(config: RwkvConfig, prompt: string): number | undefined {
  const key = `${config.baseUrl}\0${config.localTokenizer !== false ? "local" : "remote"}\0${prompt}`;
  const hit = pendingPromptCounts.get(key);
  if (!hit) return undefined;
  pendingPromptCounts.delete(key);
  if (Date.now() - hit.ts > PENDING_COUNT_TTL_MS) return undefined;
  return hit.count;
}

function parseRetryAfterMs(header: string | null): number | undefined {
  if (!header) return undefined;
  const trimmed = header.trim();
  const secs = Number(trimmed);
  if (Number.isFinite(secs) && secs >= 0) return Math.min(10_000, Math.round(secs * 1000));
  const dateMs = Date.parse(trimmed);
  if (Number.isFinite(dateMs)) return Math.min(10_000, Math.max(0, dateMs - Date.now()));
  return undefined;
}

function isTransientFetchError(error: unknown): boolean {
  const parts: string[] = [];
  if (error instanceof Error) {
    parts.push(error.message);
    const cause = (error as { cause?: unknown }).cause;
    if (cause instanceof Error) parts.push(cause.message, String((cause as { code?: unknown }).code ?? ""));
    else if (cause !== undefined) parts.push(String(cause));
    const code = (error as { code?: unknown }).code;
    if (code !== undefined) parts.push(String(code));
  } else {
    parts.push(String(error));
  }
  return TRANSIENT_FETCH_ERROR_RE.test(parts.join(" "));
}

function sleepAbortable(ms: number, signal?: AbortSignal | null): Promise<void> {
  if (signal?.aborted) return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function fetchWithTransientRetry(
  url: string,
  init: RequestInit,
  fetcher: typeof fetch,
  signal?: AbortSignal | null,
  maxRetries = 3,
): Promise<Response> {
  for (let attempt = 0; ; attempt++) {
    let retryAfterMs: number | undefined;
    try {
      const response = await fetcher(url, init);
      if (!RETRYABLE_HTTP_STATUSES.has(response.status) || attempt >= maxRetries || signal?.aborted) {
        return response;
      }
      retryAfterMs = parseRetryAfterMs(response.headers?.get?.("retry-after") ?? null);
      await response.body?.cancel().catch(() => {});
    } catch (error) {
      if (attempt >= maxRetries || signal?.aborted || !isTransientFetchError(error)) {
        throw error;
      }
    }
    const baseDelayMs = 250 * (2 ** attempt) + Math.floor(Math.random() * 150);
    const delayMs = retryAfterMs !== undefined ? Math.max(baseDelayMs, retryAfterMs) : baseDelayMs;
    await sleepAbortable(delayMs, signal);
  }
}

function mergeHeader(headers: HeadersInit | undefined, name: string, value: string): Record<string, string> {
  const out: Record<string, string> = {};
  if (headers instanceof Headers) headers.forEach((v, k) => { out[k] = v; });
  else if (Array.isArray(headers)) for (const [k, v] of headers) out[k] = v;
  else if (headers) Object.assign(out, headers);
  out[name] = value;
  return out;
}

/** Strips an optional trailing `/v1` from an iRWKV API root so root-level routes like `/tokenize` resolve cleanly. */
export function irwkvOriginUrl(baseUrl: string): string {
  return baseUrl.replace(/\/+$/, "").replace(/\/v1$/, "");
}

export async function countPrompt(prompt: string, config: RwkvConfig, fetcher: typeof fetch, signal?: AbortSignal | null): Promise<number> {
  const reqSignal = signal ? AbortSignal.any([signal, AbortSignal.timeout(120000)]) : AbortSignal.timeout(120000);
  const isIrwkv = config.backend === "irwkv";
  const url = isIrwkv ? irwkvOriginUrl(config.baseUrl) + "/tokenize" : config.baseUrl + "/tokens/count";
  const payload = isIrwkv
    ? { model: config.modelId, prompt, add_special_tokens: false }
    : { text: prompt };
  const label = isIrwkv ? "iRWKV" : "Lightning";
  const response = await fetchWithTransientRetry(
    url,
    { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${config.apiKey}` }, body: JSON.stringify(payload), signal: reqSignal },
    fetcher,
    reqSignal,
  );
  if (!response.ok) throw new Error(`${label} tokenizer returned HTTP ${response.status}.`);
  const data = await response.json() as any;
  const count = data.count ?? data.token_count ?? (Array.isArray(data.tokens) ? data.tokens.length : data.tokens);
  if (!Number.isSafeInteger(count) || count < 1) throw new Error(`Invalid ${label} token count.`);
  return count;
}

export async function countFast(text: string, config: RwkvConfig, fetcher: typeof fetch, signal?: AbortSignal | null): Promise<number> {
  if (config.localTokenizer !== false) {
    const local = countTokensLocal(text, config.vocabPath);
    if (local !== undefined && local >= 1) return local;
  }
  return countPrompt(text, config, fetcher, signal);
}

/** Trims a looping `<think>` body back before the repeated tail so a bounded `</think>` continuation stays coherent. */
export function trimRepeatedThinking(thinkBody: string): string {
  const safe = thinkBody.replace(/<\/?think>/gi, "");
  let cut = safe.slice(0, 1600);
  // Use the exact same normalized width 8..512 loop matcher as `repeatedProse` so detected loops are always excised.
  const normCutIdx = findRepeatedProseCutIndex(safe);
  if (normCutIdx !== undefined && normCutIdx > 0) {
    cut = safe.slice(0, Math.min(1600, normCutIdx));
  } else {
    for (let width = 8; width <= Math.min(512, Math.floor(safe.length / 3)); width++) {
      const unit = safe.slice(-width);
      if (!/[\p{L}\p{N}]/u.test(unit)) continue;
      let count = 1;
      while (count * width < safe.length && safe.slice(-(count + 1) * width, -count * width) === unit) count++;
      if (count >= 3 && count * width >= 192) {
        cut = safe.slice(0, Math.min(1600, safe.length - (count - 1) * width));
        break;
      }
    }
  }
  const trimmed = cut.trimEnd();
  if (trimmed.length >= 1600) {
    const lastNl = trimmed.lastIndexOf("\n");
    if (lastNl >= 400) return trimmed.slice(0, lastNl).trimEnd();
  }
  return trimmed;
}

/** Trims a non-repeating runaway `<think>` body by keeping both the initial plan and latest reasoning tail. */
export function trimLongThinking(thinkBody: string, maxChars = 2400): string {
  const safe = thinkBody.replace(/<\/?think>/gi, "").trim();
  if (safe.length <= maxChars) return safe;
  const half = Math.max(400, Math.floor(maxChars / 2));
  let head = safe.slice(0, half);
  const headNl = head.lastIndexOf("\n");
  if (headNl >= Math.floor(half * 0.4)) head = head.slice(0, headNl);
  let tail = safe.slice(-half);
  const tailNl = tail.indexOf("\n");
  if (tailNl >= 0 && tailNl <= Math.floor(half * 0.6)) tail = tail.slice(tailNl + 1);
  return `${head.trimEnd()}\n...\n${tail.trimStart()}`.trim();
}

// iRWKV accepts at most 4 server-side stop strings; scan the remainder locally with a lookbehind buffer.
const IRWKV_SERVER_STOPS: readonly string[] = STOP_TEXTS.slice(0, 4);
const IRWKV_STOP_HOLD = Math.max(...STOP_TEXTS.map(stop => stop.length)) - 1;

interface SseStreamOutcome {
  abortedForLoop: boolean;
  abortReason?: "loop" | "budget" | "prose_loop";
  localStopAborted?: boolean;
  requestId?: string;
  finish?: string;
  matchedStop?: string;
  thinkBody?: string;
  bufferedReasoning: string;
  reasoningFlushed: boolean;
  usage?: { promptTokens?: number; completionTokens?: number };
}

interface SseStreamOptions {
  detectThinkingLoop: boolean;
  detectProseLoop: boolean;
  bufferThinking: boolean;
  maxThinkingTokens: number;
  vocabPath?: string;
  streamIdleTimeoutMs: number;
  prefillTimeoutMs?: number;
  engineLabel?: "Lightning" | "iRWKV";
}

interface LoopCheckState {
  lastLoopCheckLen: number;
  lastBudgetCheckLen: number;
  lastProseLoopCheckLen: number;
}

function salvageCompleteXmlToolCalls(
  raw: string,
  tools: any[],
  choice: any,
  recover: boolean,
): Record<string, unknown>[] | undefined {
  const closeThink = raw.indexOf("</think>");
  const visible = closeThink >= 0 ? raw.slice(closeThink + "</think>".length) : raw;
  const firstOpen = visible.search(/<tool_calls?>/);
  if (firstOpen < 0) return undefined;
  const lastCloseMatch = Math.max(visible.lastIndexOf("</tool_call>"), visible.lastIndexOf("</tool_calls>"));
  if (lastCloseMatch < firstOpen) return undefined;
  const closeLen = visible.startsWith("</tool_calls>", lastCloseMatch) ? "</tool_calls>".length : "</tool_call>".length;
  const slice = visible.slice(firstOpen, lastCloseMatch + closeLen);
  try {
    const calls = parseCalls(slice, tools, choice, recover);
    return calls.length > 0 ? calls : undefined;
  } catch {
    return undefined;
  }
}

function checkStreamLoopOrBudget(
  parser: ContinuationParser,
  options: SseStreamOptions,
  state: LoopCheckState,
): { abortReason: "loop" | "budget" | "prose_loop"; thinkBody?: string } | undefined {
  if (options.detectThinkingLoop && parser.inThinking) {
    const thinkBody = parser.raw.replace(/^\s*>/, "");
    if (thinkBody.length >= 768 && thinkBody.length - state.lastLoopCheckLen >= 256) {
      state.lastLoopCheckLen = thinkBody.length;
      if (repeatedProse(thinkBody)) {
        return { abortReason: "loop", thinkBody };
      }
    }
    // Use a UTF-8-safe char floor (~1/3 of maxThinkingTokens) so CJK / 3-byte chars never overshoot by 2-3x.
    const budgetCharFloor = Math.floor(options.maxThinkingTokens / 3);
    if (options.maxThinkingTokens > 0 && thinkBody.length >= budgetCharFloor && thinkBody.length - state.lastBudgetCheckLen >= 256) {
      state.lastBudgetCheckLen = thinkBody.length;
      const thinkTokens = countTokensLocal(thinkBody, options.vocabPath) ?? estimateRwkvTokens(thinkBody);
      if (thinkTokens >= options.maxThinkingTokens) {
        return { abortReason: "budget", thinkBody };
      }
    }
  } else if (options.detectProseLoop && !parser.inThinking) {
    const closeIdx = parser.raw.indexOf("</think>");
    const bodyText = closeIdx >= 0 ? parser.raw.slice(closeIdx + 8) : parser.raw;
    if (bodyText.length >= 1024 && bodyText.length - state.lastProseLoopCheckLen >= 512) {
      state.lastProseLoopCheckLen = bodyText.length;
      if (repeatedProse(bodyText)) {
        return { abortReason: "prose_loop" };
      }
    }
  }
  return undefined;
}

async function readChunkWithIdleTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  timeoutMs: number,
  engineLabel = "Lightning",
): Promise<ReadableStreamReadResult<Uint8Array>> {
  if (timeoutMs <= 0) return reader.read();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      reader.read(),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`${engineLabel} stream idle timeout after ${timeoutMs}ms; incomplete stream.`)), timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

async function consumeLightningSseStream(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  parser: ContinuationParser,
  options: SseStreamOptions,
  onDelta: (delta: Record<string, unknown>) => void,
  onRequestId: (id: string) => void,
): Promise<SseStreamOutcome> {
  const decoder = new TextDecoder();
  let buffer = "", requestId: string | undefined, finish: string | undefined, matchedStop: string | undefined, done = false;
  const loopState: LoopCheckState = { lastLoopCheckLen: 0, lastBudgetCheckLen: 0, lastProseLoopCheckLen: 0 };
  let receivedAnyChunk = false;
  let bufferedReasoning = "";
  let reasoningFlushed = !options.bufferThinking;
  const flushBufferedReasoning = () => {
    if (!reasoningFlushed) {
      reasoningFlushed = true;
      if (bufferedReasoning) {
        onDelta({ reasoning_content: bufferedReasoning });
        bufferedReasoning = "";
      }
    }
  };
  const emitDelta = (delta: Record<string, unknown>) => {
    if (options.bufferThinking && !reasoningFlushed) {
      if (typeof delta.reasoning_content === "string") {
        bufferedReasoning += delta.reasoning_content;
        // Flush immediately once `</think>` has closed so visible content follows finalized reasoning in order.
        if (!parser.inThinking) flushBufferedReasoning();
        return;
      }
      if (!parser.inThinking) flushBufferedReasoning();
    }
    onDelta(delta);
  };
  while (true) {
    const idleMs = receivedAnyChunk
      ? options.streamIdleTimeoutMs
      : (options.prefillTimeoutMs ?? options.streamIdleTimeoutMs);
    const next = await readChunkWithIdleTimeout(reader, idleMs, "Lightning");
    if (next.done) break;
    receivedAnyChunk = true;
    buffer = (buffer + decoder.decode(next.value, { stream: true })).replaceAll("\r\n", "\n");
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2);
      const data = frame.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trimStart()).join("\n");
      if (!data) continue;
      if (data === "[DONE]") { done = true; continue; }
      let event: any;
      try {
        event = JSON.parse(data);
      } catch {
        throw new Error("Incomplete Lightning stream; malformed SSE frame.");
      }
      if (event.error) throw new Error(typeof event.error === "string" ? event.error : event.error.message ?? "Lightning generation error.");
      if (done || finish) throw new Error("Unexpected content after generation finished.");
      if (event.id) { requestId = event.id; onRequestId(event.id); }
      for (const choice of event.choices ?? []) {
        if (choice.index !== 0 || choice.delta?.tool_calls) throw new Error("Expected one raw text continuation.");
        if (choice.delta?.content) for (const delta of parser.push(choice.delta.content)) emitDelta(delta);
        if (choice.finish_reason) { finish = choice.finish_reason; matchedStop = choice.matched_stop; }
      }
      if (!parser.inThinking && !reasoningFlushed) flushBufferedReasoning();
      if (!done && !finish) {
        const hit = checkStreamLoopOrBudget(parser, options, loopState);
        if (hit) {
          return { abortedForLoop: true, abortReason: hit.abortReason, requestId, thinkBody: hit.thinkBody, bufferedReasoning, reasoningFlushed };
        }
      }
    }
  }
  if (!done || !finish || buffer.trim()) throw new Error("Incomplete Lightning stream; tool execution refused.");
  // We always request text stops. Native cancellation also reports
  // 'stop', but without matched_stop; it must not authorize tools.
  if (finish === "stop" && matchedStop === undefined) throw new Error("Lightning stopped without a configured text boundary; tool execution refused.");
  return { abortedForLoop: false, requestId, finish, matchedStop, bufferedReasoning, reasoningFlushed };
}

async function consumeIrwkvSseStream(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  parser: ContinuationParser,
  options: SseStreamOptions,
  onDelta: (delta: Record<string, unknown>) => void,
  onRequestId: (id: string) => void,
): Promise<SseStreamOutcome> {
  const decoder = new TextDecoder();
  let buffer = "", requestId: string | undefined, finish: string | undefined, matchedStop: string | undefined, done = false;
  let pending = "";
  let usage: { promptTokens?: number; completionTokens?: number } | undefined;
  const loopState: LoopCheckState = { lastLoopCheckLen: 0, lastBudgetCheckLen: 0, lastProseLoopCheckLen: 0 };
  let receivedAnyChunk = false;
  let bufferedReasoning = "";
  let reasoningFlushed = !options.bufferThinking;
  const flushBufferedReasoning = () => {
    if (!reasoningFlushed) {
      reasoningFlushed = true;
      if (bufferedReasoning) {
        onDelta({ reasoning_content: bufferedReasoning });
        bufferedReasoning = "";
      }
    }
  };
  const emitDelta = (delta: Record<string, unknown>) => {
    if (options.bufferThinking && !reasoningFlushed) {
      if (typeof delta.reasoning_content === "string") {
        bufferedReasoning += delta.reasoning_content;
        if (!parser.inThinking) flushBufferedReasoning();
        return;
      }
      if (!parser.inThinking) flushBufferedReasoning();
    }
    onDelta(delta);
  };
  while (true) {
    const idleMs = receivedAnyChunk
      ? options.streamIdleTimeoutMs
      : (options.prefillTimeoutMs ?? options.streamIdleTimeoutMs);
    const next = await readChunkWithIdleTimeout(reader, idleMs, "iRWKV");
    if (next.done) break;
    receivedAnyChunk = true;
    buffer = (buffer + decoder.decode(next.value, { stream: true })).replaceAll("\r\n", "\n");
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2);
      const data = frame.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trimStart()).join("\n");
      if (!data) continue;
      if (data === "[DONE]") { done = true; continue; }
      let event: any;
      try {
        event = JSON.parse(data);
      } catch {
        throw new Error("Incomplete iRWKV stream; malformed SSE frame.");
      }
      if (event.error) throw new Error(typeof event.error === "string" ? event.error : event.error.message ?? "iRWKV generation error.");
      if (done) throw new Error("Unexpected content after generation finished.");
      if (event.id) { requestId = event.id; onRequestId(event.id); }
      if (event.usage && typeof event.usage === "object") {
        const promptTokens = Number.isSafeInteger(event.usage.prompt_tokens) && event.usage.prompt_tokens >= 0 ? event.usage.prompt_tokens : undefined;
        const completionTokens = Number.isSafeInteger(event.usage.completion_tokens) && event.usage.completion_tokens >= 0 ? event.usage.completion_tokens : undefined;
        if (promptTokens !== undefined || completionTokens !== undefined) usage = { promptTokens, completionTokens };
      }
      const choices = event.choices ?? [];
      if (finish && choices.length > 0) throw new Error("Unexpected content after generation finished.");
      for (const choice of choices) {
        if (choice.index !== 0 || choice.delta?.tool_calls) throw new Error("Expected one raw text continuation.");
        if (matchedStop === undefined && typeof choice.text === "string" && choice.text.length > 0) {
          pending += choice.text;
          let stopBoundary = pending.length;
          for (const stop of STOP_TEXTS) {
            const idx = pending.indexOf(stop);
            if (idx >= 0 && idx < stopBoundary) {
              stopBoundary = idx;
              matchedStop = stop;
            }
          }
          if (matchedStop !== undefined) {
            pending = pending.slice(0, stopBoundary);
            if (!IRWKV_SERVER_STOPS.includes(matchedStop)) {
              for (const delta of parser.push(pending + matchedStop)) emitDelta(delta);
              pending = "";
              if (!parser.inThinking && !reasoningFlushed) flushBufferedReasoning();
              return {
                abortedForLoop: false,
                localStopAborted: true,
                requestId,
                finish: "stop",
                matchedStop,
                bufferedReasoning,
                reasoningFlushed,
              };
            }
          }
        }
        if (choice.finish_reason) {
          finish = choice.finish_reason;
          if (choice.stop_reason === 0) matchedStop ??= "<EOD>";
          else if (typeof choice.stop_reason === "string" && STOP_TEXTS.includes(choice.stop_reason)) matchedStop ??= choice.stop_reason;
        }
        if (!finish && matchedStop === undefined && pending.length > IRWKV_STOP_HOLD) {
          const safe = pending.slice(0, -IRWKV_STOP_HOLD);
          pending = pending.slice(-IRWKV_STOP_HOLD);
          for (const delta of parser.push(safe)) emitDelta(delta);
        } else if (!finish && matchedStop === undefined && parser.inThinking) {
          const closeIdx = pending.indexOf("</think>");
          if (closeIdx >= 0) {
            const flushUpTo = closeIdx + "</think>".length;
            const safe = pending.slice(0, flushUpTo);
            pending = pending.slice(flushUpTo);
            for (const delta of parser.push(safe)) emitDelta(delta);
          }
        }
      }
      if (!parser.inThinking && !reasoningFlushed) flushBufferedReasoning();
      if (!done && !finish) {
        const hit = checkStreamLoopOrBudget(parser, options, loopState);
        if (hit) {
          return { abortedForLoop: true, abortReason: hit.abortReason, requestId, thinkBody: hit.thinkBody, bufferedReasoning, reasoningFlushed };
        }
      }
    }
  }
  if (!done || !finish || buffer.trim()) throw new Error("Incomplete iRWKV stream; tool execution refused.");
  if (finish === "length" && matchedStop !== undefined) finish = "stop";
  const validFinish = finish === "stop" ? matchedStop !== undefined : finish === "length";
  if (!validFinish) throw new Error("iRWKV stopped without a configured text boundary; tool execution refused.");
  const tail = pending + (matchedStop ?? "");
  if (tail) for (const delta of parser.push(tail)) emitDelta(delta);
  if (!parser.inThinking && !reasoningFlushed) flushBufferedReasoning();
  return { abortedForLoop: false, requestId, finish, matchedStop, bufferedReasoning, reasoningFlushed, usage };
}

function buildContinuationRequest(
  config: RwkvConfig,
  promptText: string,
  maxTokens: number,
  wire: Record<string, unknown>,
): { url: string; body: Record<string, unknown> } {
  if (config.backend === "irwkv") {
    const presence = Number(wire.alpha_presence ?? 0);
    const frequency = Number(wire.alpha_frequency ?? 0);
    if (presence < -2 || presence > 2) throw new Error(`iRWKV presence_penalty must be in [-2, 2], got ${presence}.`);
    if (frequency < -2 || frequency > 2) throw new Error(`iRWKV frequency_penalty must be in [-2, 2], got ${frequency}.`);
    return {
      url: config.baseUrl + "/completions",
      body: {
        model: config.modelId,
        prompt: promptText,
        stream: true,
        stream_options: { include_usage: true },
        max_tokens: maxTokens,
        stop: IRWKV_SERVER_STOPS,
        include_stop_str_in_output: true,
        ignore_eos: true,
        stop_token_ids: [0],
        add_special_tokens: false,
        temperature: wire.temperature,
        top_p: wire.top_p,
        top_k: wire.top_k,
        presence_penalty: presence,
        frequency_penalty: frequency,
        penalty_decay: wire.alpha_decay,
        ...(config.sessionId ? { session_id: config.sessionId } : {}),
      },
    };
  }
  return {
    url: config.baseUrl + "/batch/completions",
    body: {
      ...wire,
      contents: [promptText],
      max_tokens: maxTokens,
    },
  };
}

/** Local fetch adapter: the remote server receives only raw continuation text. */
export function lightningFetch(config: RwkvConfig, fetcher: typeof fetch): typeof fetch {
  return async (_input, init) => {
    if (typeof init?.body !== "string") throw new Error("Expected serialized chat request.");
    const chat = JSON.parse(init.body);
    const format = config.toolFormat === "json" ? "json" : "xml";
    const thinkingOverride = config.thinkingMode === "auto"
      ? "auto"
      : config.thinkingMode === "full"
        ? true
        : config.thinkingMode === "off"
          ? false
          : undefined;
    const { prompt, thinking } = promptForRequest(chat, format, thinkingOverride);
    const count = consumePendingPromptCount(config, prompt) ?? await countFast(prompt, config, fetcher, init.signal);
    const max = Math.min(chat.max_tokens ?? config.maxTokens, config.maxTokens, config.contextWindow - count);
    if (!Number.isSafeInteger(max) || max < 1) throw new Error("RWKV context exhausted; input truncation is disabled.");
    const hasTools = Array.isArray(chat.tools) && chat.tools.length > 0;
    const wire: Record<string, unknown> = {
      model: config.modelId, contents: [prompt], stream: true, max_tokens: max,
      // A raw continuation must hand control back before a generated User turn.
      // This server includes matched text stops; the client removes that suffix.
      stop: STOP_TEXTS, force_reasoning: false, chunk_size: 1, metrics: false,
      // DSH/AGENT_FAST tool-calling profile (`T=0.3, top_p=0.5, presence=0.5, freq=0.1, decay=0.996`):
      // sharper top_p truncation with moderate penalties preserves verbatim code/JSON accuracy on RWKV-7.
      // When thinking is disabled, drop heavy anti-`<think>`-loop penalties so structured code/JSON is clean.
      temperature: hasTools ? 0.3 : thinking ? 0.96 : 1.0,
      top_p: hasTools ? 0.5 : thinking ? 0.76 : 0.28,
      top_k: hasTools ? 65536 : 32,
      alpha_presence: hasTools ? (thinking ? 0.5 : 0.1) : thinking ? 1 : 0,
      alpha_frequency: hasTools ? (thinking ? 0.1 : 0) : thinking ? 0.1 : 0,
      alpha_decay: hasTools ? 0.996 : thinking ? 0.988 : 0.996,
    };
    if (config.sampling) {
      const s = config.sampling;
      if (s.temperature !== undefined) wire.temperature = s.temperature;
      if (s.topP !== undefined) wire.top_p = s.topP;
      if (s.topK !== undefined) wire.top_k = s.topK;
      if (s.alphaPresence !== undefined) wire.alpha_presence = s.alphaPresence;
      if (s.alphaFrequency !== undefined) wire.alpha_frequency = s.alphaFrequency;
      if (s.alphaDecay !== undefined) wire.alpha_decay = s.alphaDecay;
    }
    if (config.stateId !== undefined) wire.state_id = config.stateId;
    for (const key of ["temperature", "top_p", "top_k", "alpha_presence", "alpha_frequency", "alpha_decay", "adapter_id", "adapter_version", "adapter_scale", "state_id"]) if (chat[key] !== undefined) wire[key] = chat[key];
    // OpenAI-style temperature zero means greedy; native Lightning requires > 0, and penalties must be zeroed for true greedy.
    if (wire.temperature === 0) { wire.temperature = 1; wire.top_k = 1; wire.top_p = 1; wire.alpha_presence = 0; wire.alpha_frequency = 0; }
    let controller = new AbortController();
    let signal = init.signal ? AbortSignal.any([init.signal, controller.signal]) : controller.signal;
    const isIrwkv = config.backend === "irwkv";
    const engineLabel: "Lightning" | "iRWKV" = isIrwkv ? "iRWKV" : "Lightning";
    if (isIrwkv && ["adapter_id", "adapter_version", "adapter_scale", "state_id"].some(k => wire[k] !== undefined)) {
      throw new Error("iRWKV does not support Lightning adapter or state IDs.");
    }
    const headers = !isIrwkv && config.sessionId ? mergeHeader(init.headers, "X-RWKV-Session-Id", config.sessionId) : init.headers;
    const consumeSse = isIrwkv ? consumeIrwkvSseStream : consumeLightningSseStream;
    // Lightning's batch route enables the native prefix cache even for a single prompt;
    // iRWKV uses OpenAI-style raw `/v1/completions` with `add_special_tokens: false`.
    const initialReq = buildContinuationRequest(config, prompt, max, wire);
    const response = await fetchWithTransientRetry(
      initialReq.url,
      { ...init, headers, body: JSON.stringify(initialReq.body), signal },
      fetcher,
      signal,
    );
    if (!response.ok || !response.body) return response;
    let activeParser = new ContinuationParser(thinking, chat.tools ?? [], chat.tool_choice ?? "auto", format, config.toolCallRecovery);
    let requestId: string | undefined, finished = false, stopSent = false, cancelled = false;
    const encoder = new TextEncoder();
    let activeReader = response.body.getReader();
    async function cancelNative() {
      controller.abort();
      // Never issue the server's global stop; cancel this request ID only (Lightning only; iRWKV aborts on socket close).
      if (!isIrwkv && requestId && !finished && !stopSent) {
        stopSent = true;
        await fetcher(config.baseUrl + "/server/stop", { method: "POST", headers, body: JSON.stringify({ request_id: requestId }), signal: AbortSignal.timeout(5000) }).catch(() => {});
      }
    }
    const maxThinkingTokens = config.maxThinkingTokens ?? 4096;
    const streamIdleTimeoutMs = config.streamIdleTimeoutMs ?? 180_000;
    const prefillTimeoutMs = config.prefillTimeoutMs;
    const body = new ReadableStream<Uint8Array>({
      async start(output) {
        const send = (value: unknown) => {
          if (cancelled) return;
          output.enqueue(encoder.encode(`data: ${JSON.stringify(value)}\n\n`));
        };
        const chunk = (delta: Record<string, unknown>, reason: string | null = null) => ({ id: requestId ?? "rwkv-continuation", object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: config.modelId, choices: [{ index: 0, delta, finish_reason: reason }] });
        try {
          let emittedToolCalls = false;
          const emitStreamDelta = (delta: Record<string, unknown>) => {
            if (Array.isArray(delta.tool_calls) && delta.tool_calls.length > 0) emittedToolCalls = true;
            send(chunk(delta));
          };
          let outcome = await consumeSse(
            activeReader,
            activeParser,
            {
              detectThinkingLoop: Boolean(thinking),
              detectProseLoop: true,
              bufferThinking: Boolean(thinking),
              maxThinkingTokens,
              vocabPath: config.vocabPath,
              streamIdleTimeoutMs,
              prefillTimeoutMs,
              engineLabel,
            },
            emitStreamDelta,
            id => { requestId = id; },
          );
          if (cancelled) return;
          if (outcome.localStopAborted) {
            controller.abort();
            await activeReader.cancel().catch(() => {});
          }
          let closedThink = "";
          let closedThinkTokens = 0;
          let salvagedProseLoop = false;
          let salvagedCalls: Record<string, unknown>[] | undefined;
          if (outcome.abortedForLoop && outcome.abortReason === "prose_loop") {
            await cancelNative();
            await activeReader.cancel().catch(() => {});
            salvagedCalls = format === "xml"
              ? salvageCompleteXmlToolCalls(activeParser.raw, chat.tools ?? [], chat.tool_choice ?? "auto", config.toolCallRecovery)
              : undefined;
            if (emittedToolCalls || salvagedCalls) {
              salvagedProseLoop = true;
            } else {
              throw new Error(`${engineLabel} prose repetition loop aborted.`);
            }
          }
          if (!salvagedProseLoop && outcome.abortedForLoop) {
            await cancelNative();
            await activeReader.cancel().catch(() => {});
            activeReader.releaseLock();
            if (cancelled || init.signal?.aborted) throw new Error("Request aborted.");
            // On a non-looping budget hit, close in-place to preserve 100% of prefix cache;
            // on a repetition loop, excise the repeated tail so continuation does not re-enter the loop.
            const trimmedThink = outcome.abortReason === "budget"
              ? (outcome.thinkBody ?? "").replace(/<\/?think>/gi, "").trimEnd()
              : trimRepeatedThinking(outcome.thinkBody ?? "");
            // Emit ONLY the finalized thinking so pi-ai history, StallDetector, and prefix cache stay byte-identical.
            if (trimmedThink) send(chunk({ reasoning_content: trimmedThink }));
            closedThink = thinking === "auto"
              ? ` <think>${trimmedThink}</think>\n`
              : `>${trimmedThink}</think>\n`;
            const [thinkTok, combinedPrefill] = await Promise.all([
              countFast(closedThink, config, fetcher, init.signal),
              countFast(prompt + closedThink, config, fetcher, init.signal),
            ]);
            closedThinkTokens = thinkTok;
            if (cancelled || init.signal?.aborted) throw new Error("Request aborted.");
            const remainingCtx = config.contextWindow - Math.max(combinedPrefill, count + closedThinkTokens);
            if (!Number.isSafeInteger(remainingCtx) || remainingCtx < 1) {
              throw new Error("RWKV context exhausted; input truncation is disabled.");
            }
            const contMax = Math.min(Math.max(1, max - closedThinkTokens), remainingCtx);
            controller = new AbortController();
            signal = init.signal ? AbortSignal.any([init.signal, controller.signal]) : controller.signal;
            requestId = undefined;
            stopSent = false;
            // Post-</think> continuation generates structured actions/answers; lower repetition penalties to protect JSON/code verbatim accuracy.
            const contWire: Record<string, unknown> = {
              ...wire,
              alpha_presence: Math.min(Number(wire.alpha_presence ?? 0), 0.1),
              alpha_frequency: 0,
            };
            const contReq = buildContinuationRequest(config, prompt + closedThink, contMax, contWire);
            const contResp = await fetchWithTransientRetry(
              contReq.url,
              { ...init, headers, body: JSON.stringify(contReq.body), signal },
              fetcher,
              signal,
            );
            if (cancelled || init.signal?.aborted) {
              await contResp.body?.cancel().catch(() => {});
              throw new Error("Request aborted.");
            }
            if (!contResp.ok || !contResp.body) throw new Error(`${engineLabel} continuation returned HTTP ${contResp.status}.`);
            activeReader = contResp.body.getReader();
            activeParser = new ContinuationParser(false, chat.tools ?? [], chat.tool_choice ?? "auto", format, config.toolCallRecovery);
            outcome = await consumeSse(
              activeReader,
              activeParser,
              {
                detectThinkingLoop: false,
                detectProseLoop: true,
                bufferThinking: false,
                maxThinkingTokens: 0,
                vocabPath: config.vocabPath,
                streamIdleTimeoutMs,
                prefillTimeoutMs,
                engineLabel,
              },
              emitStreamDelta,
              id => { requestId = id; },
            );
            if (cancelled) return;
            if (outcome.localStopAborted) {
              controller.abort();
              await activeReader.cancel().catch(() => {});
            }
            if (outcome.abortedForLoop && outcome.abortReason === "prose_loop") {
              await cancelNative();
              await activeReader.cancel().catch(() => {});
              salvagedCalls = format === "xml"
                ? salvageCompleteXmlToolCalls(activeParser.raw, chat.tools ?? [], chat.tool_choice ?? "auto", config.toolCallRecovery)
                : undefined;
              if (emittedToolCalls || salvagedCalls) {
                salvagedProseLoop = true;
              } else {
                throw new Error(`${engineLabel} prose repetition loop aborted.`);
              }
            }
          } else if (!salvagedProseLoop && !outcome.reasoningFlushed && outcome.bufferedReasoning) {
            send(chunk({ reasoning_content: outcome.bufferedReasoning }));
          }
          const generated = activeParser.raw;
          const parsed = salvagedProseLoop
            ? { deltas: salvagedCalls ? [{ tool_calls: salvagedCalls } as Record<string, unknown>] : ([] as Record<string, unknown>[]), reason: "tool_calls" as const }
            : activeParser.finish(outcome.finish!, outcome.matchedStop);
          // Text-stop tokens were generated and consumed by the native model,
          // even though their display suffix is removed by the client parser.
          const tailTokens = outcome.usage?.completionTokens !== undefined
            ? outcome.usage.completionTokens
            : (generated ? await countFast(generated, config, fetcher, init.signal) : 0);
          if (cancelled) return;
          const completionTokens = closedThinkTokens + tailTokens;
          for (const delta of parsed.deltas) send(chunk(delta));
          send(chunk({}, parsed.reason));
          send({ ...chunk({}), choices: [], usage: { prompt_tokens: count, completion_tokens: completionTokens, total_tokens: count + completionTokens } });
          output.enqueue(encoder.encode("data: [DONE]\n\n"));
          finished = true;
          output.close();
        } catch (error) {
          await cancelNative();
          await activeReader.cancel().catch(() => {});
          if (!cancelled) output.error(error);
        } finally {
          try { activeReader.releaseLock(); } catch { /* already released before continuation */ }
        }
      },
      async cancel() {
        cancelled = true;
        await cancelNative();
        await activeReader.cancel().catch(() => {});
      },
    });
    return new Response(body, { status: response.status, headers: { "content-type": "text/event-stream", "cache-control": "no-cache" } });
  };
}
