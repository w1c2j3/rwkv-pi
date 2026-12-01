import type { RwkvConfig } from "./config.js";
import { countTokensLocal } from "./local-tokenizer.js";
import { promptForRequest, STOP_TEXTS } from "./prompt.js";
import { repeatedProse } from "./stall-detector.js";
import { ContinuationParser } from "./xml.js";

function mergeHeader(headers: HeadersInit | undefined, name: string, value: string): Record<string, string> {
  const out: Record<string, string> = {};
  if (headers instanceof Headers) headers.forEach((v, k) => { out[k] = v; });
  else if (Array.isArray(headers)) for (const [k, v] of headers) out[k] = v;
  else if (headers) Object.assign(out, headers);
  out[name] = value;
  return out;
}

export async function countPrompt(prompt: string, config: RwkvConfig, fetcher: typeof fetch, signal?: AbortSignal | null): Promise<number> {
  const response = await fetcher(config.baseUrl + "/tokens/count", { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${config.apiKey}` }, body: JSON.stringify({ text: prompt }), signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(120000)]) : AbortSignal.timeout(120000) });
  if (!response.ok) throw new Error(`Lightning tokenizer returned HTTP ${response.status}.`);
  const data = await response.json() as any;
  const count = data.count ?? data.token_count ?? data.tokens;
  if (!Number.isSafeInteger(count) || count < 1) throw new Error("Invalid Lightning token count.");
  return count;
}

async function countFast(text: string, config: RwkvConfig, fetcher: typeof fetch, signal?: AbortSignal | null): Promise<number> {
  if (config.localTokenizer !== false) {
    const local = countTokensLocal(text);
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

interface SseStreamOutcome {
  abortedForLoop: boolean;
  requestId?: string;
  finish?: string;
  matchedStop?: string;
  thinkBody?: string;
}

async function consumeLightningSseStream(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  parser: ContinuationParser,
  detectThinkingLoop: boolean,
  onDelta: (delta: Record<string, unknown>) => void,
  onRequestId: (id: string) => void,
): Promise<SseStreamOutcome> {
  const decoder = new TextDecoder();
  let buffer = "", requestId: string | undefined, finish: string | undefined, matchedStop: string | undefined, done = false;
  let lastLoopCheckLen = 0;
  while (true) {
    const next = await reader.read();
    if (next.done) break;
    buffer = (buffer + decoder.decode(next.value, { stream: true })).replaceAll("\r\n", "\n");
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2);
      const data = frame.split("\n").filter(l => l.startsWith("data:")).map(l => l.slice(5).trimStart()).join("\n");
      if (!data) continue;
      if (data === "[DONE]") { done = true; continue; }
      const event = JSON.parse(data);
      if (event.error) throw new Error(typeof event.error === "string" ? event.error : event.error.message ?? "Lightning generation error.");
      if (done || finish) throw new Error("Unexpected content after generation finished.");
      if (event.id) { requestId = event.id; onRequestId(event.id); }
      for (const choice of event.choices ?? []) {
        if (choice.index !== 0 || choice.delta?.tool_calls) throw new Error("Expected one raw text continuation.");
        if (choice.delta?.content) for (const delta of parser.push(choice.delta.content)) onDelta(delta);
        if (choice.finish_reason) { finish = choice.finish_reason; matchedStop = choice.matched_stop; }
      }
      if (detectThinkingLoop && !done && !finish && !parser.raw.includes("</think>")) {
        const thinkBody = parser.raw.startsWith(">") ? parser.raw.slice(1) : parser.raw;
        if (thinkBody.length >= 768 && thinkBody.length - lastLoopCheckLen >= 256) {
          lastLoopCheckLen = thinkBody.length;
          if (repeatedProse(thinkBody)) {
            return { abortedForLoop: true, requestId, thinkBody };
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
    const response = await fetcher(config.baseUrl + "/batch/completions", { ...init, headers, body: JSON.stringify(wire), signal });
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
    const body = new ReadableStream<Uint8Array>({
      async start(output) {
        const send = (value: unknown) => output.enqueue(encoder.encode(`data: ${JSON.stringify(value)}\n\n`));
        const chunk = (delta: Record<string, unknown>, reason: string | null = null) => ({ id: requestId ?? "rwkv-continuation", object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: config.modelId, choices: [{ index: 0, delta, finish_reason: reason }] });
        try {
          let outcome = await consumeLightningSseStream(activeReader, activeParser, thinking, delta => send(chunk(delta)), id => { requestId = id; });
          let closedThink = "";
          let closedThinkTokens = 0;
          if (outcome.abortedForLoop) {
            await cancelNative();
            await activeReader.cancel().catch(() => {});
            activeReader.releaseLock();
            if (init.signal?.aborted) throw new Error("Request aborted.");
            closedThink = `>${trimRepeatedThinking(outcome.thinkBody ?? "")}</think>\n`;
            closedThinkTokens = await countFast(closedThink, config, fetcher, init.signal);
            const contMax = Math.min(max, 2048, Math.max(1, config.contextWindow - count - closedThinkTokens));
            controller = new AbortController();
            signal = init.signal ? AbortSignal.any([init.signal, controller.signal]) : controller.signal;
            requestId = undefined;
            stopSent = false;
            const contResp = await fetcher(config.baseUrl + "/batch/completions", {
              ...init, headers, body: JSON.stringify({ ...wire, contents: [prompt + closedThink], max_tokens: contMax }), signal,
            });
            if (!contResp.ok || !contResp.body) throw new Error(`Lightning continuation returned HTTP ${contResp.status}.`);
            activeReader = contResp.body.getReader();
            activeParser = new ContinuationParser(false, chat.tools ?? [], chat.tool_choice ?? "auto", format, config.toolCallRecovery);
            outcome = await consumeLightningSseStream(activeReader, activeParser, false, delta => send(chunk(delta)), id => { requestId = id; });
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
