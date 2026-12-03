import type { RwkvConfig } from "./config.js";
import { countTokensLocal } from "./local-tokenizer.js";
import { promptForRequest, STOP_TEXTS } from "./prompt.js";
import { repeatedProse } from "./stall-detector.js";
import { estimateRwkvTokens } from "./worklist.js";
import { ContinuationParser } from "./xml.js";

const RETRYABLE_HTTP_STATUSES = new Set([429, 502, 503, 504]);
const TRANSIENT_FETCH_ERROR_RE = /ECONNREFUSED|ECONNRESET|EPIPE|socket hang up|fetch failed|UND_ERR_SOCKET|UND_ERR_CONNECT/i;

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
    try {
      const response = await fetcher(url, init);
      if (!RETRYABLE_HTTP_STATUSES.has(response.status) || attempt >= maxRetries || signal?.aborted) {
        return response;
      }
      await response.body?.cancel().catch(() => {});
    } catch (error) {
      if (attempt >= maxRetries || signal?.aborted || !isTransientFetchError(error)) {
        throw error;
      }
    }
    const delayMs = 250 * (2 ** attempt) + Math.floor(Math.random() * 150);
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

export async function countPrompt(prompt: string, config: RwkvConfig, fetcher: typeof fetch, signal?: AbortSignal | null): Promise<number> {
  const reqSignal = signal ? AbortSignal.any([signal, AbortSignal.timeout(120000)]) : AbortSignal.timeout(120000);
  const response = await fetchWithTransientRetry(
    config.baseUrl + "/tokens/count",
    { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${config.apiKey}` }, body: JSON.stringify({ text: prompt }), signal: reqSignal },
    fetcher,
    reqSignal,
  );
  if (!response.ok) throw new Error(`Lightning tokenizer returned HTTP ${response.status}.`);
  const data = await response.json() as any;
  const count = data.count ?? data.token_count ?? data.tokens;
  if (!Number.isSafeInteger(count) || count < 1) throw new Error("Invalid Lightning token count.");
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
  for (let width = 16; width <= Math.min(512, Math.floor(safe.length / 3)); width++) {
    const unit = safe.slice(-width);
    if (!/[\p{L}\p{N}]/u.test(unit)) continue;
    let count = 1;
    while (count * width < safe.length && safe.slice(-(count + 1) * width, -count * width) === unit) count++;
    if (count >= 3 && count * width >= 192) {
      cut = safe.slice(0, Math.min(1600, safe.length - (count - 1) * width));
      break;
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

interface SseStreamOutcome {
  abortedForLoop: boolean;
  abortReason?: "loop" | "budget";
  requestId?: string;
  finish?: string;
  matchedStop?: string;
  thinkBody?: string;
}

interface SseStreamOptions {
  detectThinkingLoop: boolean;
  maxThinkingTokens: number;
  vocabPath?: string;
  streamIdleTimeoutMs: number;
}

async function readChunkWithIdleTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  timeoutMs: number,
): Promise<ReadableStreamReadResult<Uint8Array>> {
  if (timeoutMs <= 0) return reader.read();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      reader.read(),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`Lightning stream idle timeout after ${timeoutMs}ms; incomplete stream.`)), timeoutMs);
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
  let lastLoopCheckLen = 0;
  let lastBudgetCheckLen = 0;
  let receivedAnyChunk = false;
  while (true) {
    const idleMs = options.streamIdleTimeoutMs > 0
      ? (receivedAnyChunk ? options.streamIdleTimeoutMs : Math.max(options.streamIdleTimeoutMs, 300_000))
      : 0;
    const next = await readChunkWithIdleTimeout(reader, idleMs);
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
        if (choice.delta?.content) for (const delta of parser.push(choice.delta.content)) onDelta(delta);
        if (choice.finish_reason) { finish = choice.finish_reason; matchedStop = choice.matched_stop; }
      }
      if (options.detectThinkingLoop && !done && !finish && parser.inThinking) {
        const thinkBody = parser.raw.startsWith(">") ? parser.raw.slice(1) : parser.raw;
        if (thinkBody.length >= 768 && thinkBody.length - lastLoopCheckLen >= 256) {
          lastLoopCheckLen = thinkBody.length;
          if (repeatedProse(thinkBody)) {
            return { abortedForLoop: true, abortReason: "loop", requestId, thinkBody };
          }
        }
        const budgetCharFloor = Math.floor(options.maxThinkingTokens * 0.75);
        if (options.maxThinkingTokens > 0 && thinkBody.length >= budgetCharFloor && thinkBody.length - lastBudgetCheckLen >= 256) {
          lastBudgetCheckLen = thinkBody.length;
          const thinkTokens = countTokensLocal(thinkBody, options.vocabPath) ?? estimateRwkvTokens(thinkBody);
          if (thinkTokens >= options.maxThinkingTokens) {
            return { abortedForLoop: true, abortReason: "budget", requestId, thinkBody };
          }
        }
      }
    }
  }
  if (!done || !finish || buffer.trim()) throw new Error("Incomplete Lightning stream; tool execution refused.");
  // We always request text stops. Native cancellation also reports
  // 'stop', but without matched_stop; it must not authorize tools.
  if (finish === "stop" && matchedStop === undefined) throw new Error("Lightning stopped without a configured text boundary; tool execution refused.");
  return { abortedForLoop: false, requestId, finish, matchedStop };
}

/** Local fetch adapter: the remote server receives only raw continuation text. */
export function lightningFetch(config: RwkvConfig, fetcher: typeof fetch): typeof fetch {
  return async (_input, init) => {
    if (typeof init?.body !== "string") throw new Error("Expected serialized chat request.");
    const chat = JSON.parse(init.body);
    const format = config.toolFormat === "json" ? "json" : "xml";
    const { prompt, thinking } = promptForRequest(chat, format);
    const count = await countFast(prompt, config, fetcher, init.signal);
    const max = Math.min(chat.max_tokens ?? config.maxTokens, config.maxTokens, config.contextWindow - count);
    if (!Number.isSafeInteger(max) || max < 1) throw new Error("RWKV context exhausted; input truncation is disabled.");
    const hasTools = Array.isArray(chat.tools) && chat.tools.length > 0;
    const wire: Record<string, unknown> = {
      model: config.modelId, contents: [prompt], stream: true, max_tokens: max,
      // A raw continuation must hand control back before a generated User turn.
      // This server includes matched text stops; the client removes that suffix.
      stop: STOP_TEXTS, force_reasoning: false, chunk_size: 4, metrics: false,
      // Stabilized tool-calling profile aligned with AGENT_FAST (`T=0.5, top_p=0.7`): avoids
      // post-temperature `top_p=0.5` greedy collapse and cross-turn `<think>` cloning on RWKV-7.
      temperature: hasTools ? 0.5 : thinking ? 0.96 : 1.0,
      top_p: hasTools ? 0.7 : thinking ? 0.76 : 0.28,
      top_k: hasTools ? 65536 : 32,
      alpha_presence: hasTools ? 0.8 : thinking ? 1 : 0,
      alpha_frequency: hasTools ? 0.2 : thinking ? 0.1 : 0,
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
    // OpenAI-style temperature zero means greedy; native Lightning requires > 0.
    if (wire.temperature === 0) { wire.temperature = 1; wire.top_k = 1; wire.top_p = 1; }
    let controller = new AbortController();
    let signal = init.signal ? AbortSignal.any([init.signal, controller.signal]) : controller.signal;
    const headers = config.sessionId ? mergeHeader(init.headers, "X-RWKV-Session-Id", config.sessionId) : init.headers;
    // The pinned batch route enables the engine's native prefix cache, including
    // for one prompt. Send full history: the engine restores a matching snapshot
    // and prefills only its token suffix. Chat's compatibility route bypasses it.
    const response = await fetchWithTransientRetry(
      config.baseUrl + "/batch/completions",
      { ...init, headers, body: JSON.stringify(wire), signal },
      fetcher,
      signal,
    );
    if (!response.ok || !response.body) return response;
    let activeParser = new ContinuationParser(thinking, chat.tools ?? [], chat.tool_choice ?? "auto", format, config.toolCallRecovery);
    let requestId: string | undefined, finished = false, stopSent = false;
    const encoder = new TextEncoder();
    let activeReader = response.body.getReader();
    async function cancelNative() {
      controller.abort();
      // Never issue the server's global stop; cancel this request ID only.
      if (requestId && !finished && !stopSent) {
        stopSent = true;
        await fetcher(config.baseUrl + "/server/stop", { method: "POST", headers, body: JSON.stringify({ request_id: requestId }), signal: AbortSignal.timeout(5000) }).catch(() => {});
      }
    }
    const maxThinkingTokens = config.maxThinkingTokens ?? 4096;
    const streamIdleTimeoutMs = config.streamIdleTimeoutMs ?? 180_000;
    const body = new ReadableStream<Uint8Array>({
      async start(output) {
        const send = (value: unknown) => output.enqueue(encoder.encode(`data: ${JSON.stringify(value)}\n\n`));
        const chunk = (delta: Record<string, unknown>, reason: string | null = null) => ({ id: requestId ?? "rwkv-continuation", object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: config.modelId, choices: [{ index: 0, delta, finish_reason: reason }] });
        try {
          let outcome = await consumeLightningSseStream(
            activeReader,
            activeParser,
            { detectThinkingLoop: thinking, maxThinkingTokens, vocabPath: config.vocabPath, streamIdleTimeoutMs },
            delta => send(chunk(delta)),
            id => { requestId = id; },
          );
          let closedThink = "";
          let closedThinkTokens = 0;
          if (outcome.abortedForLoop) {
            await cancelNative();
            await activeReader.cancel().catch(() => {});
            activeReader.releaseLock();
            if (init.signal?.aborted) throw new Error("Request aborted.");
            const trimmedThink = outcome.abortReason === "budget"
              ? trimLongThinking(outcome.thinkBody ?? "")
              : trimRepeatedThinking(outcome.thinkBody ?? "");
            closedThink = `>${trimmedThink}</think>\n`;
            closedThinkTokens = await countFast(closedThink, config, fetcher, init.signal);
            const remainingCtx = config.contextWindow - count - closedThinkTokens;
            if (!Number.isSafeInteger(remainingCtx) || remainingCtx < 1) {
              throw new Error("RWKV context exhausted; input truncation is disabled.");
            }
            const contMax = Math.min(max, 4096, remainingCtx);
            controller = new AbortController();
            signal = init.signal ? AbortSignal.any([init.signal, controller.signal]) : controller.signal;
            requestId = undefined;
            stopSent = false;
            const contResp = await fetchWithTransientRetry(
              config.baseUrl + "/batch/completions",
              { ...init, headers, body: JSON.stringify({ ...wire, contents: [prompt + closedThink], max_tokens: contMax }), signal },
              fetcher,
              signal,
            );
            if (!contResp.ok || !contResp.body) throw new Error(`Lightning continuation returned HTTP ${contResp.status}.`);
            activeReader = contResp.body.getReader();
            activeParser = new ContinuationParser(false, chat.tools ?? [], chat.tool_choice ?? "auto", format, config.toolCallRecovery);
            outcome = await consumeLightningSseStream(
              activeReader,
              activeParser,
              { detectThinkingLoop: false, maxThinkingTokens: 0, vocabPath: config.vocabPath, streamIdleTimeoutMs },
              delta => send(chunk(delta)),
              id => { requestId = id; },
            );
          }
          const generated = activeParser.raw;
          const parsed = activeParser.finish(outcome.finish!, outcome.matchedStop);
          // Text-stop tokens were generated and consumed by the native model,
          // even though their display suffix is removed by the client parser.
          const tailTokens = generated ? await countFast(generated, config, fetcher, signal) : 0;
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
          output.error(error);
        } finally {
          try { activeReader.releaseLock(); } catch { /* already released before continuation */ }
        }
      },
      async cancel() { await cancelNative(); await activeReader.cancel().catch(() => {}); },
    });
    return new Response(body, { status: response.status, headers: { "content-type": "text/event-stream", "cache-control": "no-cache" } });
  };
}
