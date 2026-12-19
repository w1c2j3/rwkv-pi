import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createModels } from "@earendil-works/pi-ai";
import { readConfig } from "../dist/config.js";
import { buildDataset } from "../dist/dataset.js";
import { foldEpochRequest } from "../dist/epoch.js";
import { EndpointPool } from "../dist/harbor.js";
import { trimRepeatedThinking } from "../dist/lightning.js";
import { repeatedIdenticalCall, repeatedToolFailure, TARGET_GUARD_PREFIX } from "../dist/loop-guard.js";
import { createRwkvProvider } from "../dist/provider.js";
import { digest } from "../dist/provenance.js";
import { repeatedProse } from "../dist/stall-detector.js";
import { SubagentPlan } from "../dist/subagent-plan.js";
import { sanitizeRwkvPayload } from "../dist/transport.js";
import { foldWorkingSetRequest } from "../dist/working-set.js";
import { callStart, jsonCallStart, parseCalls } from "../dist/xml.js";
import { packTrajectory } from "../pipeline/trajectory-packing.mjs";

const readTool = [{ type: "function", function: { name: "read", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } }];

test("RWKV_THINKING_HISTORY defaults to full and supports strip-all and keep-last-1", () => {
  assert.equal(readConfig({}).thinkingHistory, "full");
  assert.equal(readConfig({ RWKV_BACKEND: "openai" }).thinkingHistory, "full");
  assert.equal(readConfig({ RWKV_THINKING_HISTORY: "strip-all" }).thinkingHistory, "strip-all");
  assert.equal(readConfig({ RWKV_THINKING_HISTORY: "keep-last-1" }).thinkingHistory, "keep-last-1");
  assert.throws(() => readConfig({ RWKV_THINKING_HISTORY: "invalid" }), /RWKV_THINKING_HISTORY/);

  const payload = {
    messages: [
      { role: "user", content: "Fix bug" },
      { role: "assistant", content: null, reasoning_content: "Step 1 thought", tool_calls: [{ id: "c1", type: "function", function: { name: "read", arguments: '{"path":"a.ts"}' } }] },
      { role: "tool", tool_call_id: "c1", content: "1: ok" },
      { role: "assistant", content: null, reasoning_content: "Step 2 thought", tool_calls: [{ id: "c2", type: "function", function: { name: "read", arguments: '{"path":"b.ts"}' } }] },
      { role: "tool", tool_call_id: "c2", content: "1: ok" },
    ],
    tools: readTool,
  };

  const stripped = sanitizeRwkvPayload(payload, "strip-all");
  assert.deepEqual(
    stripped.messages.filter((m) => m.role === "assistant").map((m) => m.reasoning_content),
    ["", ""],
  );

  const keepLast = sanitizeRwkvPayload(payload, "keep-last-1");
  assert.deepEqual(
    keepLast.messages.filter((m) => m.role === "assistant").map((m) => m.reasoning_content),
    ["", "Step 2 thought"],
  );

  const full = sanitizeRwkvPayload(payload, "full");
  assert.deepEqual(
    full.messages.filter((m) => m.role === "assistant").map((m) => m.reasoning_content),
    ["Step 1 thought", "Step 2 thought"],
  );
});

test("lightningFetch buffers runaway <think> so pi-ai stores ONLY trimmedThink and lowers continuation penalties", async (t) => {
  const requests = [];
  const headersSeen = [];
  const server = createServer(async (req, res) => {
    if (req.method !== "POST") { res.writeHead(404); res.end(); return; }
    let raw = ""; for await (const chunk of req) raw += chunk;
    if (req.url === "/v1/tokens/count") { res.end('{"tokens":100}'); return; }
    if (req.url === "/v1/server/stop") { res.end("{}"); return; }
    headersSeen.push(req.headers);
    requests.push(JSON.parse(raw));
    res.writeHead(200, { "content-type": "text/event-stream" });
    const emit = (delta, finish_reason = null, matched_stop = undefined) =>
      res.write(`data: ${JSON.stringify({ id: `req-${requests.length}`, object: "chat.completion.chunk", choices: [{ index: 0, delta, finish_reason, ...(matched_stop ? { matched_stop } : {}) }] })}\n\n`);
    if (requests.length === 1) {
      let ramble = ">Initial plan.\n";
      for (let i = 1; i <= 160; i++) ramble += `Step ${i}: analyzing unique_symbol_${i} value_${i * 19}.\n`;
      for (let i = 0; i < ramble.length; i += 64) emit({ content: ramble.slice(i, i + 64) });
      emit({}, "length");
      res.end("data: [DONE]\n\n");
    } else {
      emit({ content: '<tool_call>{"name":"read","arguments":{"path":"a.ts"}}</tool_call><EOD>' });
      emit({}, "stop", "<EOD>");
      res.end("data: [DONE]\n\n");
    }
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise((r) => { server.close(r); server.closeAllConnections(); }));

  const cfg = readConfig({
    RWKV_BASE_URL: `http://127.0.0.1:${server.address().port}/v1`,
    RWKV_MAX_THINKING_TOKENS: "350",
  });
  const models = createModels();
  const provider = createRwkvProvider(cfg);
  models.setProvider(provider);
  const res = await models.completeSimple(
    provider.getModels()[0],
    { messages: [{ role: "user", content: "Read a.ts", timestamp: 1 }], tools: [{ name: "read", description: "read", parameters: readTool[0].function.parameters }] },
    { reasoning: "high", sessionId: "session-alpha-1" },
  );
  assert.equal(res.stopReason, "toolUse", res.errorMessage);
  assert.equal(requests.length, 2);
  // Stored thinking must match the trimmed thinking sent in continuation (NOT the full 8000+ char ramble).
  const storedThinking = res.content.find((b) => b.type === "thinking")?.thinking ?? "";
  assert.ok(storedThinking.length > 0 && storedThinking.length <= 2500, `expected trimmed thinking <= 2500 chars, got ${storedThinking.length}`);
  assert.ok(requests[1].contents[0].includes(`>${storedThinking}</think>\n`), "pi-ai history must be byte-identical to continuation closedThink");
  // Continuation lowers anti-loop penalties so JSON/code is not corrupted, and propagates per-call sessionId.
  assert.ok(requests[1].alpha_presence <= 0.1);
  assert.equal(requests[1].alpha_frequency, 0);
  assert.equal(headersSeen[0]["x-rwkv-session-id"], "session-alpha-1");
  assert.equal(headersSeen[1]["x-rwkv-session-id"], "session-alpha-1");
});

test("epoch.ts fixes multi-turn fast-path bypass, rejected-edit ledger corruption, batch contagion, and per-file pinnedRead", () => {
  const bigTurn1 = "turn one payload line ".repeat(600);
  const multiTurn = {
    messages: [
      { role: "system", content: "You are pi." },
      { role: "user", content: bigTurn1 },
      { role: "assistant", content: "Done with turn 1." },
      { role: "user", content: "Short turn 2 question." },
    ],
    tools: readTool,
  };
  const foldedMulti = foldEpochRequest(multiTurn, { budgetTokens: 12000, backboneMaxTokens: 500 });
  assert.equal(foldedMulti.folded, true, "multi-turn with dropped Turn 1 must never hit single-turn fast-path");
  assert.ok(!JSON.stringify(foldedMulti.request.messages).includes("turn one payload line"));

  // Rejected edit must NOT appear under Modified files; batch success on a.ts must not be poisoned by failure on b.ts;
  // writing a.ts must NOT invalidate pinned read of unrelated c.ts.
  const pad = "export const padding = 123456;\n".repeat(120);
  const res = foldEpochRequest({
    messages: [
      { role: "system", content: "You are pi." },
      { role: "user", content: "Patch files." },
      { role: "assistant", content: null, tool_calls: [
        { id: "c1", type: "function", function: { name: "edit", arguments: JSON.stringify({ path: "bad.ts", edits: [] }) } },
        { id: "c2", type: "function", function: { name: "edit", arguments: JSON.stringify({ path: "good.ts", edits: [] }) } },
      ] },
      { role: "tool", tool_call_id: "c1", content: "Your edit in bad.ts was NOT applied: anchor mismatch." },
      { role: "tool", tool_call_id: "c2", content: "Edited good.ts cleanly." },
      { role: "assistant", content: null, tool_calls: [{ id: "c3", type: "function", function: { name: "read", arguments: JSON.stringify({ path: "unrelated.ts" }) } }] },
      { role: "tool", tool_call_id: "c3", content: "1: export const UNRELATED_PINNED = true;" },
      { role: "assistant", content: null, tool_calls: [{ id: "c4", type: "function", function: { name: "write", arguments: JSON.stringify({ path: "other.ts", content: pad }) } }] },
      { role: "tool", tool_call_id: "c4", content: "Successfully wrote to other.ts" },
      { role: "assistant", content: null, tool_calls: [{ id: "c5", type: "function", function: { name: "bash", arguments: JSON.stringify({ command: "echo step5" }) } }] },
      { role: "tool", tool_call_id: "c5", content: `${pad}\nstep5` },
      { role: "assistant", content: null, tool_calls: [{ id: "c6", type: "function", function: { name: "bash", arguments: JSON.stringify({ command: "echo step6" }) } }] },
      { role: "tool", tool_call_id: "c6", content: "step6" },
    ],
    tools: readTool,
  }, { budgetTokens: 1200, keepRecentPairs: 1 });
  const text = JSON.stringify(res.request.messages);
  assert.match(text, /good\.ts \(edit: ok\)/);
  assert.doesNotMatch(text, /bad\.ts \(edit: ok\)/);
  assert.match(text, /UNRELATED_PINNED/, "writing other.ts must not invalidate pinned read of unrelated.ts");
});

test("working-set routes Step 0 coding turns to Branch A and keeps earlier slimmed outputs immutable across steps", () => {
  const longSpec = "Requirement line for service refactor.\n".repeat(250);
  const step0 = foldWorkingSetRequest({
    messages: [
      { role: "system", content: "You are pi." },
      { role: "user", content: longSpec },
    ],
    tools: readTool,
  }, { budgetTokens: 1000, toolBudgetTokens: 12000 });
  assert.equal(step0.folded, false, "Step 0 with declared tools must stay in Branch A instead of flipping from Branch B");

  const bigOut = Array.from({ length: 240 }, (_, i) => `line ${i + 1}: alpha_target=${i === 120 ? "HIT" : "no"} beta_later=${i === 200 ? "LATER" : "no"}`).join("\n");
  const base = [
    { role: "user", content: "Check alpha_target." },
    { role: "assistant", content: null, tool_calls: [{ id: "t1", type: "function", function: { name: "bash", arguments: '{"command":"cat log"}' } }] },
    { role: "tool", tool_call_id: "t1", content: bigOut },
  ];
  const r1 = foldWorkingSetRequest({ messages: base, tools: readTool }, { toolBudgetTokens: 12000, maxResultTokens: 600 });
  const r2 = foldWorkingSetRequest({
    messages: [
      ...base,
      { role: "assistant", content: null, tool_calls: [{ id: "t2", type: "function", function: { name: "bash", arguments: '{"command":"echo beta_later"}' } }] },
      { role: "tool", tool_call_id: "t2", content: "FAIL: beta_later mismatch" },
    ],
    tools: readTool,
  }, { toolBudgetTokens: 12000, maxResultTokens: 600 });
  const slim1 = r1.request.messages.find((m) => m.tool_call_id === "t1").content;
  const slim2 = r2.request.messages.find((m) => m.tool_call_id === "t1").content;
  assert.equal(slim1, slim2, "earlier slimmed tool output must remain byte-identical when later symbols arrive");
});

test("xml.ts fixes CommonMark fences, Markdown jsonCallStart false positives, and quote-aware recovery", () => {
  // Inline code backticks on one line must NOT open a fence and swallow a following real <tool_call>.
  const inlineText = "Use ```foo``` here.\n<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a.ts\"}}</tool_call>";
  assert.ok(callStart(inlineText) !== undefined);

  // 4-backtick outer fence containing a 3-backtick inner fence must NOT execute an example <tool_call>.
  const nestedFence = "````md\n```xml\n<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a.ts\"}}</tool_call>\n```\n````\nDone.";
  assert.equal(callStart(nestedFence), undefined);

  // Markdown lists/notes/links must NOT trigger jsonCallStart.
  assert.equal(jsonCallStart("[1] First point\n[NOTE] Important\n[docs](https://example.com)"), undefined);

  // Quote-aware recovery must not slice at literal </tool_call> inside a string argument.
  const brokenWithEmbeddedTag = '<tool_call>{"name":"read","arguments":{"path":"</tool_call>"}}}</tool_call>';
  const recovered = parseCalls(brokenWithEmbeddedTag, readTool, "auto", true);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].function.name, "read");
  assert.match(recovered[0].function.arguments, /<\/tool_call>/);

  // Unclosed code fence inside thinking must not blind repeatedProse or trimRepeatedThinking.
  const loopingCode = "Plan:\n```python\n" + "x = compute_value(123)\n".repeat(30);
  assert.ok(repeatedProse(loopingCode), "unclosed code fence repetition must still be detected");
  const trimmed = trimRepeatedThinking(loopingCode);
  assert.ok(trimmed.length < loopingCode.length / 2, "trimRepeatedThinking must excise the detected repetition");
});

test("EndpointPool circuit breaker avoids black-holing a dead endpoint and recovers on success", () => {
  const pool = new EndpointPool(["http://127.0.0.1:9001/v1", "http://127.0.0.1:9002/v1"]);
  const l1 = pool.acquire("t1");
  const deadUrl = l1.endpoint;
  l1.reportFailure();
  l1.release();
  // Trip circuit breaker with 2nd consecutive failure on deadUrl.
  pool.reportFailure(deadUrl);
  // Even when healthy endpoint has active load, acquisitions route to healthy endpoint while deadUrl is in cooldown.
  const l2 = pool.acquire("t2");
  const l3 = pool.acquire("t3");
  assert.notEqual(l2.endpoint, deadUrl);
  assert.notEqual(l3.endpoint, deadUrl);
  l2.release();
  l3.release();
  pool.reportSuccess(deadUrl);
  const seen = new Set([pool.acquire("t4").endpoint, pool.acquire("t5").endpoint]);
  assert.ok(seen.has(deadUrl), "endpoint should re-enter rotation after reportSuccess");
});

test("loop-guard exempts folded unseen reads, catches multi-tool failure batches, and terminates TARGET_GUARD spin", () => {
  const msgs = [
    { role: "user", content: "Read a.ts" },
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "1", name: "read", arguments: { path: "a.ts" } }] },
    { role: "toolResult", toolCallId: "1", toolName: "read", isError: false, content: [{ type: "text", text: "1: hi" }] },
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "2", name: "read", arguments: { path: "a.ts" } }] },
    { role: "toolResult", toolCallId: "2", toolName: "read", isError: false, content: [{ type: "text", text: "1: hi" }] },
  ];
  assert.ok(repeatedIdenticalCall(msgs, "read", { path: "a.ts" }, 2));
  assert.equal(repeatedIdenticalCall(msgs, "read", { path: "a.ts" }, 2, { isFileUnseen: () => true }), undefined);

  const targetSpin = [
    { role: "user", content: "Fix a.ts" },
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "e1", name: "edit", arguments: { path: "a.ts", oldText: "x1" } }] },
    { role: "toolResult", toolCallId: "e1", toolName: "edit", isError: true, content: [{ type: "text", text: `${TARGET_GUARD_PREFIX} blocked 1` }] },
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "e2", name: "edit", arguments: { path: "a.ts", oldText: "x2" } }] },
    { role: "toolResult", toolCallId: "e2", toolName: "edit", isError: true, content: [{ type: "text", text: `${TARGET_GUARD_PREFIX} blocked 2` }] },
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "e3", name: "edit", arguments: { path: "a.ts", oldText: "x3" } }] },
    { role: "toolResult", toolCallId: "e3", toolName: "edit", isError: true, content: [{ type: "text", text: `${TARGET_GUARD_PREFIX} blocked 3` }] },
  ];
  assert.match(repeatedToolFailure(targetSpin, 3) ?? "", /RWKV_TOOL_LOOP/);
});

test("SubagentPlan.reject unlocks completed-unapplied write retry without breaking prepare guard", () => {
  const plan = new SubagentPlan();
  plan.set("Fix module", [{ name: "fix", task: "edit a.py", write: true }], []);
  const steps = plan.prepare(undefined, []);
  const agent = { id: "a1", write: true, state: "completed", finishedAt: 1, changes: [{ path: "a.py" }], applied: false };
  plan.started(steps, [agent]);
  assert.throws(() => plan.prepare(["fix"], [agent]), /ready/);
  plan.reject("fix");
  assert.deepEqual(plan.prepare(undefined, [agent]).map((s) => s.name), ["fix"]);
});

test("packTrajectory respects thinkingLevel=off and rejects non-monotonic steps; buildDataset rejects embedded <EOD>", () => {
  const sampleOff = {
    id: "s1",
    runId: "r1",
    step: 0,
    generation: { thinkingLevel: "off" },
    tools: [],
    messages: [
      { role: "user", content: "Hi" },
      { role: "assistant", content: "Hello" },
    ],
  };
  const spans = packTrajectory([sampleOff], "xml");
  assert.match(spans[0].segments[0].text, /Assistant: <think><\/think>\n$/);
  assert.throws(() => packTrajectory([sampleOff, { ...sampleOff, step: 0 }], "xml"), /Non-monotonic/);
  assert.throws(() => packTrajectory([sampleOff, { ...sampleOff, runId: "r2", step: 1 }], "xml"), /Mixed runId/);

  // Guard against embedded <EOD> in buildDataset.
  const taskDef = { schemaVersion: 1, source: "u", prompt: "hi", files: {}, tools: ["read"], checks: [{ type: "file_equals", path: "a", expected: "b" }] };
  const badRun = {
    schemaVersion: 1,
    runId: "bad-eod",
    task: { ...taskDef, id: "t1", family: "f1", split: "train" },
    taskSha256: digest({ ...taskDef, family: "f1" }),
    role: "teacher",
    model: { provider: "teacher", id: "m" },
    provenance: {},
    isolation: "none",
    responseAdapter: "none",
    startedAt: "",
    finishedAt: "",
    budget: { maxRequests: 1, timeoutMs: 1000 },
    status: "passed",
    checks: [{ passed: true, detail: "ok" }],
    steps: [{ request: { messages: [{ role: "user", content: "contains <EOD> inside" }], tools: readTool }, response: { stopReason: "stop", content: [{ type: "text", text: "ok" }] } }],
    messages: [],
  };
  const res = buildDataset([badRun]);
  assert.equal(res.samples.length, 0);
  assert.equal(res.rejected.length, 1);
  assert.match(res.rejected[0].reason, /Embedded <EOD>/);
});

test("result-budget bounds read and bash outputs cleanly; prompt collapses internal blank lines; guard ignores normal RWKV_ text", async () => {
  const { capReadOutput, boundToolOutput, withResultBudget } = await import("../dist/result-budget.js");
  const { renderPrompt } = await import("../dist/prompt.js");
  const { isToolErrorObservation } = await import("../dist/loop-guard.js");

  assert.equal(isToolErrorObservation("RWKV_PI_TOOL_ROUNDTRIP_OK"), false);
  assert.equal(isToolErrorObservation("RWKV_TARGET_GUARD edit failed"), true);

  const rendered = renderPrompt([
    { role: "system", content: "Para 1.\n\nPara 2." },
    { role: "user", content: "Line A\n\nLine B" },
    { role: "assistant", reasoning_content: "Think 1\n\nThink 2", content: "Ans 1\n\nAns 2" },
  ], [], true);
  assert.ok(!rendered.includes("Para 1.\n\nPara 2."));
  assert.ok(!rendered.includes("Line A\n\nLine B"));
  assert.ok(!rendered.includes("Think 1\n\nThink 2"));
  assert.ok(!rendered.includes("Ans 1\n\nAns 2"));

  const longFile = Array.from({ length: 400 }, (_, i) => `line_${i + 1}: const value = ${i * 17};`).join("\n");
  const capped = capReadOutput(longFile, 300, 10);
  assert.ok(capped && capped.includes("Showing lines 10-") && capped.includes("offset="));

  const spillDir = await mkdtemp(join(tmpdir(), "rwkv-budget-test-"));
  try {
    const bashDef = {
      name: "bash",
      label: "bash",
      description: "run bash",
      parameters: {},
      execute: async () => ({ content: [{ type: "text", text: longFile }] }),
    };
    const wrapped = withResultBudget(bashDef, { budgetTokens: 300, spillHostDir: spillDir, spillDisplayDir: "/tmp/dsh-spill" });
    const out = await wrapped.execute("c1", { command: "cat big.txt" });
    const txt = out.content[0].text;
    assert.match(txt, /Full output saved at: \/tmp\/dsh-spill\/bash-\d+\.txt/);
    assert.ok(boundToolOutput("short text", 300) === "short text");
  } finally {
    await rm(spillDir, { recursive: true, force: true });
  }
});

test("Audit batch regressions: spill traversal, anchored edit indent/mixed oldText, auto-fold isolation, read budget, security verifier, DAgger, stall-detector, XML, CJK working-set", async () => {
  const { mkdir, readFile, writeFile } = await import("node:fs/promises");
  const { createEditToolDefinition } = await import("@earendil-works/pi-coding-agent");
  const { hostFs, repairSpillPath, prepareTolerantArguments, withTolerance } = await import("../dist/tolerant-tools.js");
  const { computeFoldedUnreadPaths, isFoldedUnreadPath, setFoldedUnreadPaths } = await import("../dist/auto-fold.js");
  const { capReadOutput, withResultBudget } = await import("../dist/result-budget.js");
  const { StallDetector } = await import("../dist/stall-detector.js");
  const { verifySecurityAuditReport } = await import("../data_pipeline/security_audit_verifier.mjs");
  const { prepareDaggerScene } = await import("../data_pipeline/dagger_rollout.mjs");

  const tmp = await mkdtemp(join(tmpdir(), "rwkv-audit-reg-"));
  try {
    // 1. repairSpillPath must reject path traversal (`..`) out of spillHostDir
    const spillHost = join(tmp, "spill");
    await mkdir(spillHost, { recursive: true });
    await writeFile(join(tmp, "secret.txt"), "TOP_SECRET", "utf8");
    await writeFile(join(spillHost, "ok.txt"), "ALLOWED", "utf8");
    assert.equal(repairSpillPath("/tmp/dsh-spill/a/../../secret.txt", spillHost, tmp), undefined);
    assert.equal(repairSpillPath("/tmp/dsh-spill/ok.txt", spillHost, tmp), join(spillHost, "ok.txt"));

    // 2. Anchored line edit must not double-indent already-indented newText when start_text omits indent
    const editWs = join(tmp, "edit-ws");
    await mkdir(editWs, { recursive: true });
    await writeFile(join(editWs, "app.py"), "def f():\n    x = 1\n    return x\n", "utf8");
    const wrappedEdit = withTolerance(createEditToolDefinition(editWs), editWs, hostFs);
    const preparedAnchored = wrappedEdit.prepareArguments({
      path: "app.py",
      edits: [{ start_line: 2, end_line: 2, start_text: "x = 1", newText: "    x = 2" }],
    });
    await wrappedEdit.execute("c-anch", preparedAnchored, undefined, undefined, { cwd: editWs });
    assert.equal(await readFile(join(editWs, "app.py"), "utf8"), "def f():\n    x = 2\n    return x\n");

    // 3. Mixed { start_line, oldText, newText } preserves text-mode oldText verification instead of line-mode bypass
    const mixedPrepared = prepareTolerantArguments("edit", {
      path: "app.py",
      edits: [{ start_line: 2, oldText: "x = 1", newText: "x = 2" }],
    });
    assert.deepEqual(mixedPrepared.edits[0], { oldText: "x = 1", newText: "x = 2" });

    // 4. auto-fold exact normalized path isolation & no false fold match on "[Read " file content
    setFoldedUnreadPaths("reg-sess", ["src/index.ts"]);
    assert.equal(isFoldedUnreadPath(["reg-sess"], "index.ts"), false);
    assert.equal(isFoldedUnreadPath(["reg-sess"], "src/index.ts"), true);
    setFoldedUnreadPaths("reg-sess", []);
    const rawMsgs = [
      { role: "assistant", tool_calls: [{ id: "c1", function: { name: "read", arguments: JSON.stringify({ path: "notes.txt" }) } }] },
      { role: "tool", tool_call_id: "c1", content: "[Read me first]\nline 2" },
    ];
    assert.deepEqual(computeFoldedUnreadPaths(rawMsgs, [...rawMsgs]), []);

    // 5. capReadOutput caps single oversized line in a multi-line file; withResultBudget preserves line numbering after path repair
    const giantLineFile = "x".repeat(4000) + "\nline2\n";
    const capped = capReadOutput(giantLineFile, 120, 1);
    assert.ok(capped && capped.length < 1500);
    const fakeRead = withResultBudget({
      name: "read",
      description: "read",
      parameters: {},
      async execute() {
        const body = Array.from({ length: 120 }, (_, i) => `line ${i + 1}: ` + "abc ".repeat(10)).join("\n");
        return { content: [{ type: "text", text: `[old.txt does not exist; used new.txt instead.]\n${body}` }] };
      },
    }, { budgetTokens: 150 });
    const readOut = (await fakeRead.execute("id", { path: "old.txt", offset: 1 })).content[0].text;
    assert.ok(readOut.startsWith("[old.txt does not exist; used new.txt instead.]\nline 1:"));
    const shownMatch = readOut.match(/Showing lines 1-(\d+)/);
    assert.ok(shownMatch);
    const lastLineShown = Number(shownMatch[1]);
    assert.ok(readOut.includes(`line ${lastLineShown}:`), `expected line ${lastLineShown} in output`);
    assert.ok(!readOut.includes(`line ${lastLineShown + 1}:`), `should not include line ${lastLineShown + 1}`);

    // 6. buildDataset rejects <EOD> in reasoning, array content, and tool_calls arguments
    const baseTask = {
      schemaVersion: 1, id: "reg-eod-nested", family: "reg-eod-nested", split: "train", source: "unit",
      prompt: "ok", files: { "a.txt": "1" }, tools: ["read"], checks: [{ type: "file_equals", path: "a.txt", expected: "1" }],
    };
    const { id: _i, split: _s, ...def } = baseTask;
    const makeRun = (stepMsg) => ({
      schemaVersion: 1, runId: "r-eod", task: baseTask, taskSha256: digest(def), role: "teacher",
      model: { provider: "t", id: "m" }, provenance: {}, isolation: "none", status: "passed",
      checks: [{ passed: true, detail: "ok" }], messages: [],
      steps: [{
        request: { messages: [{ role: "user", content: [{ type: "text", text: "ok" }] }, ...stepMsg], tools: readTool },
        response: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "done" }] },
      }],
    });
    const resArr = buildDataset([makeRun([{ role: "user", content: [{ type: "text", text: "bad <EOD> text" }] }])]);
    assert.equal(resArr.samples.length, 0);
    assert.match(resArr.rejected[0].reason, /Embedded <EOD>/);
    const resArg = buildDataset([makeRun([
      { role: "assistant", content: null, tool_calls: [{ id: "tc1", type: "function", function: { name: "read", arguments: JSON.stringify({ path: "a<EOD>.txt" }) } }] },
      { role: "tool", tool_call_id: "tc1", content: "ok" },
    ])]);
    assert.equal(resArg.samples.length, 0);
    assert.match(resArg.rejected[0].reason, /Embedded <EOD>/);

    // 7. security_audit_verifier: clean control NOT bypassed by citing vulnerable file first; fenced code p1=1 ignored; uncited sub-finding caught
    const secWs = join(tmp, "sec-ws");
    await mkdir(secWs, { recursive: true });
    await writeFile(join(secWs, "vuln.py"), "def run(cmd):\n    os.system(cmd)\n", "utf8");
    await writeFile(join(secWs, "clean.py"), "def safe(x):\n    return int(x)\n", "utf8");
    const bypassReport = [
      "## P0 漏洞清单",
      "### 1. 命令注入",
      "根因：vuln.py:2 直接拼接命令并同时影响 clean.py:2 导致执行。",
      "修复建议：使用参数化调用。",
      "```python",
      "p1 = 123",
      "```",
    ].join("\n");
    const secRes = verifySecurityAuditReport({
      workspaceDir: secWs,
      reportText: bypassReport,
      spec: { cleanControlFiles: ["workspace/clean.py"] },
    });
    assert.equal(secRes.passed, false);
    assert.ok(secRes.cleanFalsePositives.length >= 1, "clean-control accusation must not be bypassed by first citation");
    assert.equal(secRes.severityCounts.P1, 0, "p1 = 123 inside code fence must not create phantom P1 finding");

    // 8. prepareDaggerScene places synthetic toolResult immediately after its issuing assistant turn
    const scene = prepareDaggerScene({
      task: { prompt: "fix" },
      messages: [
        { role: "user", content: [{ type: "text", text: "fix" }] },
        { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "a.py" } }] },
        { role: "user", content: [{ type: "text", text: "followup" }] },
      ],
      steps: [],
    });
    assert.equal(scene.messages[1].role, "assistant");
    assert.equal(scene.messages[2].role, "toolResult");
    assert.equal(scene.messages[2].toolCallId, "c1");
    assert.equal(scene.messages[3].role, "user");

    // 9. xml.ts rejects empty string type and handles choice: null without TypeError
    assert.throws(() => parseCalls('<tool_call>{"type":"","function":{"name":"read","arguments":{"path":"a"}}}</tool_call>', readTool, "auto", false), /Invalid function wrapper/);
    assert.equal(parseCalls('<tool_call>{"name":"read","arguments":{"path":"a"}}</tool_call>', readTool, null, false).length, 1);

    // 10. StallDetector counts parallel failed tool batch as 1 failed turn, not 3
    const det = new StallDetector({ consecutiveErrors: 3, cycleRepeats: 3, maxCycle: 6, rwkvTurns: 10, teacherTurns: 10, silenceMs: 1000, phaseMs: 1000 });
    const parallelMsg = {
      role: "assistant", stopReason: "toolUse",
      content: [1, 2, 3].map((k) => ({ type: "toolCall", id: `p${k}`, name: "read", arguments: { path: `m${k}.txt` } })),
    };
    const parallelRes = [1, 2, 3].map((k) => ({ role: "toolResult", toolCallId: `p${k}`, content: [{ type: "text", text: "ENOENT" }], isError: true }));
    assert.equal(det.turn(parallelMsg, parallelRes), undefined);

    // 11. epoch.ts does not overlap head/tail on 1620-char prior-turn tool output
    const prior1620 = "A".repeat(810) + "B".repeat(810);
    const epRes = foldEpochRequest({
      messages: [
        { role: "system", content: "sys" },
        { role: "user", content: "turn 1" },
        { role: "assistant", content: null, tool_calls: [{ id: "t1", type: "function", function: { name: "bash", arguments: '{"command":"echo"}' } }] },
        { role: "tool", tool_call_id: "t1", content: prior1620 },
        { role: "assistant", content: "done 1" },
        { role: "user", content: "turn 2" },
      ],
    }, { budgetTokens: 100 });
    const priorToolMsg = epRes.request.messages.find((m) => m.role === "tool");
    assert.ok(priorToolMsg && String(priorToolMsg.content).length <= prior1620.length);

    // 12. working-set slims CJK tool output exceeding token budget even when char length < maxResultTokens * 3
    const cjkOut = Array.from({ length: 120 }, (_, i) => `第${i + 1}行：这是一段很长的中文日志内容用于测试工作集压缩。`).join("\n");
    const wsRes = foldWorkingSetRequest({
      messages: [
        { role: "system", content: "sys" },
        { role: "user", content: "请排查中文日志" },
        { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "bash", arguments: '{"command":"cat log"}' } }] },
        { role: "tool", tool_call_id: "c1", content: cjkOut },
      ],
    }, { budgetTokens: 500, maxResultTokens: 1200, countTokens: (s) => s.length });
    const wsTool = wsRes.request.messages.find((m) => m.role === "tool");
    assert.ok(wsTool && String(wsTool.content).length < cjkOut.length);
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
});
