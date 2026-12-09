import assert from "node:assert/strict";
import { once } from "node:events";
import { copyFile, mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createModels } from "@earendil-works/pi-ai";
import { readConfig } from "../dist/config.js";
import { PACKAGE_ROOT, runDoctor } from "../dist/doctor.js";
import { runTask } from "../dist/harness.js";
import { irwkvOriginUrl } from "../dist/lightning.js";
import { applyProfile, decodeToken, encodeToken } from "../dist/profile.js";
import { createRwkvProvider } from "../dist/provider.js";
import { PROMPT_VERSION, renderPrompt } from "../dist/prompt.js";
import { budgetRwkvRequest } from "../dist/token-budget.js";

const tools = [{
  type: "function",
  function: {
    name: "read",
    parameters: {
      type: "object",
      properties: { path: { type: "string" } },
      required: ["path"],
      additionalProperties: false,
    },
  },
}];
const xmlCall = '<tool_call>{"name":"read","arguments":{"path":"input.txt"}}</tool_call>';

async function mockIrwkvServer(t, handlers) {
  const requests = [];
  const tokenizeCalls = [];
  const otherPaths = [];
  let abortedStreams = 0;

  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const raw = Buffer.concat(chunks).toString("utf8");
    const body = raw ? JSON.parse(raw) : undefined;

    if (req.method === "GET" && req.url === "/v1/models") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ data: [{ id: "rwkv7-g1m-7.2b", max_model_len: 32768 }] }));
      return;
    }
    if (req.method === "POST" && req.url === "/tokenize") {
      tokenizeCalls.push(body);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ count: 100, max_model_len: 32768, tokens: Array(100).fill(1) }));
      return;
    }
    if (req.method !== "POST" || req.url !== "/v1/completions") {
      otherPaths.push(`${req.method} ${req.url}`);
      res.writeHead(404, { "content-type": "application/json" });
      res.end('{"error":"not found"}');
      return;
    }

    requests.push({ body, headers: req.headers });
    const spec = handlers[requests.length - 1];
    res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
    res.on("close", () => { if (!res.writableEnded) abortedStreams++; });
    const emit = (payload) => res.write(`data: ${JSON.stringify(payload)}\n\n`);
    const emitChoice = (text, finish_reason = null, stop_reason = null) => emit({
      id: `cmpl-${requests.length}`,
      object: "text_completion",
      model: body.model,
      choices: [{ index: 0, text, finish_reason, stop_reason }],
    });

    if (spec.chunks) {
      for (const piece of spec.chunks) emitChoice(piece);
    } else if (spec.text) {
      for (const piece of spec.text.match(/[\s\S]{1,4}/g) ?? []) emitChoice(piece);
    }
    if (spec.hold) return;
    if (spec.finish !== null) {
      emitChoice(spec.finalText ?? "", spec.finish ?? "stop", spec.stopReason !== undefined ? spec.stopReason : 0);
    }
    if (spec.usage) {
      emit({ id: `cmpl-${requests.length}`, object: "text_completion", model: body.model, choices: [], usage: spec.usage });
    }
    if (!spec.incomplete) res.write("data: [DONE]\n\n");
    res.end();
  });

  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise(resolve => { server.close(resolve); server.closeAllConnections(); }));
  const origin = `http://127.0.0.1:${server.address().port}`;
  return {
    origin,
    baseUrl: `${origin}/v1`,
    requests,
    tokenizeCalls,
    otherPaths,
    get abortedStreams() { return abortedStreams; },
  };
}

test("iRWKV config validates endpoints, penalties, tool formats, and connection profiles", () => {
  const bare = readConfig({ RWKV_BACKEND: "irwkv", RWKV_BASE_URL: "http://192.168.0.115:8103", RWKV_MODEL: "rwkv7-g1m-7.2b" });
  assert.equal(bare.backend, "irwkv");
  assert.equal(bare.baseUrl, "http://192.168.0.115:8103/v1");
  assert.equal(bare.toolFormat, "xml");
  assert.equal(bare.promptTemplate, "xml");

  const withV1 = readConfig({ RWKV_BACKEND: "irwkv", RWKV_BASE_URL: "http://192.168.0.115:8104/v1/", RWKV_TOOL_FORMAT: "json", RWKV_PROMPT_TEMPLATE: "json" });
  assert.equal(withV1.baseUrl, "http://192.168.0.115:8104/v1");
  assert.equal(withV1.toolFormat, "json");

  assert.equal(irwkvOriginUrl("http://192.168.0.115:8103/v1"), "http://192.168.0.115:8103");
  assert.equal(irwkvOriginUrl("http://proxy.local/irwkv/v1/"), "http://proxy.local/irwkv");

  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_BASE_URL: "http://192.168.0.115:8103/v1/completions" }), /endpoint path/);
  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_BASE_URL: "http://192.168.0.115:8103/v1/responses" }), /endpoint path/);
  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_TOOL_FORMAT: "native" }), /Lightning and iRWKV/);
  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_ADAPTER_ID: "a" }), /Lightning backend/);
  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_STATE_ID: "s" }), /Lightning backend/);
  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_ALPHA_PRESENCE: "2.5" }), /<= 2/);
  assert.throws(() => readConfig({ RWKV_BACKEND: "irwkv", RWKV_ALPHA_FREQUENCY: "2.1" }), /<= 2/);

  const tok = encodeToken({ url: "http://192.168.0.115:8103/v1", key: "rwkv-local", backend: "irwkv", model: "rwkv7-g1m-7.2b", contextWindow: 32768 });
  const decoded = decodeToken(tok);
  assert.equal(decoded.backend, "irwkv");
  const env = {};
  applyProfile(decoded, env);
  assert.equal(env.RWKV_BACKEND, "irwkv");
  assert.equal(env.RWKV_BASE_URL, "http://192.168.0.115:8103/v1");
  assert.equal(env.RWKV_MODEL, "rwkv7-g1m-7.2b");
});

test("doctor checks iRWKV /v1/models, warns on contextWindow > max_model_len, and verifies /tokenize parity", async t => {
  const root = await mkdtemp(join(tmpdir(), "rwkv-pi-irwkv-doctor-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  for (const lock of ["pi-source.lock.json", "lightning-source.lock.json"]) {
    await copyFile(join(PACKAGE_ROOT, lock), join(root, lock));
  }
  const seen = [];
  const fetcher = async (url, init) => {
    seen.push({ url: String(url), body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (String(url).endsWith("/v1/models")) {
      return Response.json({ data: [{ id: "rwkv7-g1m-7.2b", max_model_len: 32768 }] });
    }
    return Response.json({ count: 38, max_model_len: 32768, tokens: Array(38).fill(1) });
  };
  const checks = Object.fromEntries((await runDoctor({
    root,
    fetch: fetcher,
    env: {
      RWKV_BACKEND: "irwkv",
      RWKV_BASE_URL: "http://192.168.0.115:8103",
      RWKV_MODEL: "rwkv7-g1m-7.2b",
      RWKV_CONTEXT_WINDOW: "65536",
      RWKV_PI_DATA_ROOT: root,
    },
  })).map(c => [c.name, c]));

  assert.equal(checks.config.status, "ok");
  assert.match(checks.config.detail, /^irwkv:/);
  assert.equal(checks.engine.status, "ok");
  assert.equal(checks["context window"].status, "warn");
  assert.match(checks["context window"].detail, /32768/);
  assert.equal(checks["tokenizer parity"].status, "ok");
  assert.match(checks["tokenizer parity"].detail, /\/tokenize = 38/);
  assert.deepEqual(seen.map(s => s.url), ["http://192.168.0.115:8103/v1/models", "http://192.168.0.115:8103/tokenize"]);
  assert.equal(seen[1].body.model, "rwkv7-g1m-7.2b");
  assert.equal(seen[1].body.add_special_tokens, false);
});

test("iRWKV token budgeting uses /tokenize when local tokenizer is disabled and zero RTTs by default", async t => {
  const srv = await mockIrwkvServer(t, []);
  const req = {
    model: "rwkv7-g1m-7.2b",
    messages: [{ role: "user", content: "测试 iRWKV 分词" }],
    max_tokens: 16384,
    stream: true,
  };
  const remoteCfg = readConfig({
    RWKV_BACKEND: "irwkv",
    RWKV_BASE_URL: srv.origin,
    RWKV_MODEL: "rwkv7-g1m-7.2b",
    RWKV_CONTEXT_WINDOW: "32768",
    RWKV_LOCAL_TOKENIZER: "0",
  });
  const budgeted = await budgetRwkvRequest(req, remoteCfg, new AbortController().signal);
  assert.equal(budgeted.budget.inputTokens, 100);
  assert.equal(budgeted.budget.outputTokens, 16384);
  assert.equal(srv.tokenizeCalls.length, 1);
  assert.equal(srv.tokenizeCalls[0].model, "rwkv7-g1m-7.2b");
  assert.equal(srv.tokenizeCalls[0].add_special_tokens, false);

  const localCfg = { ...remoteCfg, localTokenizer: true };
  const localBudget = await budgetRwkvRequest(req, localCfg, new AbortController().signal);
  assert.ok(localBudget.budget.inputTokens >= 1);
  assert.equal(srv.tokenizeCalls.length, 1, "local tokenizer should make zero additional /tokenize calls");
});

test("iRWKV streams completions, maps sampling/stops, handles local stops, and rejects unverified boundaries", async t => {
  const srv = await mockIrwkvServer(t, [
    // 1. Normal EOS stop (stop_reason: 0) with server-reported usage
    { text: ">想一下</think>\nOK", finish: "stop", stopReason: 0, usage: { prompt_tokens: 20, completion_tokens: 7 } },
    // 2. Server string stop with trailing text in same chunk
    { chunks: ["hello\nUs", "er: ignored tail"], finish: "stop", stopReason: "\nUser:" },
    // 3. Local-only stop ("\nSystem:") split across chunks while upstream stays open
    { chunks: ["answer line\nSys", "tem: hallucinated"], hold: true },
    // 4. Length stop
    { text: "partial answer", finish: "length", stopReason: null },
    // 5. Incomplete stream (no [DONE]) — must fail without authorizing tool calls
    { text: xmlCall, finish: "stop", stopReason: 0, incomplete: true },
    // 6. Unverified stop (stop_reason: null) — must fail without authorizing tool calls
    { text: xmlCall, finish: "stop", stopReason: null },
  ]);

  const cfg = readConfig({
    RWKV_BACKEND: "irwkv",
    RWKV_BASE_URL: srv.origin,
    RWKV_MODEL: "rwkv7-g1m-7.2b",
    RWKV_CONTEXT_WINDOW: "32768",
    RWKV_SESSION_ID: "irwkv-sess-1",
    RWKV_LOCAL_TOKENIZER: "0",
  });
  const models = createModels();
  const provider = createRwkvProvider(cfg);
  models.setProvider(provider);
  const model = provider.getModels()[0];
  const toolDef = [{ name: "read", description: "read", parameters: tools[0].function.parameters }];
  const userMsg = [{ role: "user", content: "Hi", timestamp: 1 }];

  // 1. EOS stop + exact server usage + mapped payload fields
  const r1 = await models.completeSimple(model, { messages: userMsg, tools: toolDef }, { reasoning: "high" });
  assert.equal(r1.stopReason, "stop", r1.errorMessage);
  assert.equal(r1.content.find(c => c.type === "thinking").thinking, "想一下");
  assert.equal(r1.content.find(c => c.type === "text").text, "\nOK");
  assert.equal(r1.usage.output, 7, "should use server stream_options completion_tokens directly");
  const wire1 = srv.requests[0].body;
  assert.equal(wire1.model, "rwkv7-g1m-7.2b");
  assert.equal(wire1.stream, true);
  assert.deepEqual(wire1.stream_options, { include_usage: true });
  assert.deepEqual(wire1.stop, ["<EOD>", "✿", "\nUser:", "\n### User"]);
  assert.equal(wire1.include_stop_str_in_output, true);
  assert.equal(wire1.ignore_eos, true);
  assert.deepEqual(wire1.stop_token_ids, [0]);
  assert.equal(wire1.add_special_tokens, false);
  assert.equal(wire1.temperature, 0.3);
  assert.equal(wire1.top_p, 0.5);
  assert.equal(wire1.top_k, 65536);
  assert.equal(wire1.presence_penalty, 0.5);
  assert.equal(wire1.frequency_penalty, 0.1);
  assert.equal(wire1.penalty_decay, 0.996);
  assert.equal(wire1.session_id, "irwkv-sess-1");
  assert.equal(srv.requests[0].headers["x-rwkv-session-id"], undefined);

  // 2. Server string stop with trailing chunk text trimmed cleanly
  const r2 = await models.completeSimple(model, { messages: userMsg }, { reasoning: "off" });
  assert.equal(r2.stopReason, "stop", r2.errorMessage);
  assert.equal(r2.content.find(c => c.type === "text").text, "hello");

  // 3. Local-only stop ("\nSystem:") terminates cleanly and aborts upstream stream
  const r3 = await models.completeSimple(model, { messages: userMsg }, { reasoning: "off" });
  assert.equal(r3.stopReason, "stop", r3.errorMessage);
  assert.equal(r3.content.find(c => c.type === "text").text, "answer line");
  for (let i = 0; i < 40 && srv.abortedStreams < 1; i++) await new Promise(r => setTimeout(r, 15));
  assert.ok(srv.abortedStreams >= 1, "local-only stop should abort the upstream iRWKV stream");

  // 4. Length stop
  const r4 = await models.completeSimple(model, { messages: userMsg }, { reasoning: "off" });
  assert.equal(r4.stopReason, "length", r4.errorMessage);
  assert.equal(r4.content.find(c => c.type === "text").text, "partial answer");

  // 5. Incomplete stream cannot authorize tool calls
  const r5 = await models.completeSimple(model, { messages: userMsg, tools: toolDef }, { reasoning: "off" });
  assert.equal(r5.stopReason, "error");
  assert.match(r5.errorMessage, /Incomplete iRWKV stream/);
  assert.ok(r5.content.every(c => c.type !== "toolCall"));

  // 6. Unverified stop cannot authorize tool calls
  const r6 = await models.completeSimple(model, { messages: userMsg, tools: toolDef }, { reasoning: "off" });
  assert.equal(r6.stopReason, "error");
  assert.match(r6.errorMessage, /without a configured text boundary/);
  assert.ok(r6.content.every(c => c.type !== "toolCall"));
  assert.deepEqual(srv.otherPaths, []);
});

test("real Pi harness runs multi-turn XML tool calls and runaway <think> recovery natively on iRWKV", async t => {
  let ramble = ">Step 0: initial plan.\n";
  for (let i = 1; i <= 140; i++) ramble += `Step ${i}: analyzing unique module_${i} dep_${i * 7} val_${i * 13}.\n`;
  const srv = await mockIrwkvServer(t, [
    // Turn 1 attempt 1: runaway <think> exceeding budget -> cancelled and forced closed
    { text: ramble, finish: "length", stopReason: null },
    // Turn 1 continuation after forced </think>\n -> emits read tool call
    { text: xmlCall + "\n\nUser:", finish: "stop", stopReason: "\nUser:" },
    // Turn 2 after <tool_response> -> final answer
    { text: ">Verified sentinel.</think>\nRead IRWKV_OK.", finish: "stop", stopReason: 0 },
  ]);
  const outputDir = await mkdtemp(join(tmpdir(), "rwkv-irwkv-harness-"));
  t.after(() => rm(outputDir, { recursive: true, force: true }));
  const cfg = readConfig({
    RWKV_BACKEND: "irwkv",
    RWKV_BASE_URL: srv.baseUrl,
    RWKV_MODEL: "rwkv7-g1m-7.2b",
    RWKV_CONTEXT_WINDOW: "32768",
    RWKV_MAX_THINKING_TOKENS: "400",
  });

  const { record } = await runTask({
    schemaVersion: 1,
    id: "irwkv-e2e-fixture",
    family: "irwkv-e2e-fixture",
    split: "smoke",
    source: "mock iRWKV protocol fixture only",
    prompt: "Read input.txt and report what you see.",
    tools: ["read"],
    files: { "input.txt": "IRWKV_OK\n" },
    checks: [{ type: "file_equals", path: "input.txt", expected: "IRWKV_OK\n" }],
  }, {
    provider: createRwkvProvider(cfg),
    role: "smoke",
    outputDir,
    maxRequests: 3,
    timeoutMs: 15000,
    sandbox: "none",
    thinkingLevel: "high",
    contextBudget: cfg,
  });

  assert.equal(record.status, "passed", record.error);
  assert.equal(record.promptVersion, PROMPT_VERSION);
  assert.equal(srv.requests.length, 3);
  assert.match(srv.requests[1].body.prompt, /<\/think>\n$/, "forced-close continuation should end with </think>\\n");
  assert.equal(srv.requests[1].body.presence_penalty, 0.1, "continuation should lower repetition penalty");
  assert.equal(srv.requests[1].body.frequency_penalty, 0);
  assert.equal(srv.requests[0].body.prompt, renderPrompt(record.steps[0].request.messages, record.steps[0].request.tools, true));
  assert.match(srv.requests[2].body.prompt, /<tool_response>\n.*IRWKV_OK/s);
  assert.deepEqual(srv.otherPaths, [], "iRWKV must never call /v1/server/stop or /v1/batch/completions");
});

test("client abort on iRWKV cancels the HTTP stream cleanly without calling /v1/server/stop", async t => {
  const srv = await mockIrwkvServer(t, [
    { text: "Generating a long answer. ".repeat(16), hold: true },
  ]);
  const cfg = readConfig({
    RWKV_BACKEND: "irwkv",
    RWKV_BASE_URL: srv.baseUrl,
    RWKV_MODEL: "rwkv7-g1m-7.2b",
    RWKV_CONTEXT_WINDOW: "32768",
  });
  const models = createModels();
  const provider = createRwkvProvider(cfg);
  models.setProvider(provider);
  const controller = new AbortController();
  const stream = models.streamSimple(
    provider.getModels()[0],
    { messages: [{ role: "user", content: "Hi", timestamp: 1 }] },
    { signal: controller.signal, reasoning: "off" },
  );
  for await (const event of stream) {
    if (event.type === "text_delta") {
      controller.abort();
      break;
    }
  }
  const result = await stream.result();
  assert.equal(result.stopReason, "aborted");
  for (let i = 0; i < 40 && srv.abortedStreams < 1; i++) await new Promise(r => setTimeout(r, 15));
  assert.ok(srv.abortedStreams >= 1, "client abort should close the upstream iRWKV stream");
  assert.deepEqual(srv.otherPaths, [], "iRWKV abort must not call /v1/server/stop");
});
