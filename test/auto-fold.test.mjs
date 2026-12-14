import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createEditToolDefinition, createFindToolDefinition, createGrepToolDefinition, createReadToolDefinition, createWriteToolDefinition } from "@earendil-works/pi-coding-agent";
import {
  computeFoldedUnreadPaths,
  DEFAULT_AUTOFOLD_BUDGET_TOKENS,
  DEFAULT_AUTOFOLD_TARGET_TOKENS,
  foldAutoFoldRequest,
  isFoldedUnreadPath,
  setFoldedUnreadPaths,
} from "../dist/auto-fold.js";
import { foldEpochRequest } from "../dist/epoch.js";
import { repeatedIdenticalCall } from "../dist/loop-guard.js";
import { renderPrompt } from "../dist/prompt.js";
import { readConfig } from "../dist/config.js";
import { foldHistoryRequest } from "../dist/transport.js";
import { webFetchSuggestedName } from "../dist/result-budget.js";
import { checkFileSyntax, hostFs, prepareTolerantArguments, repairSpillPath, withTolerance } from "../dist/tolerant-tools.js";
import { createWebToolsController } from "../dist/web-tools.js";
import { foldWorklistRequest } from "../dist/worklist.js";
import { parseCalls } from "../dist/xml.js";

const baseTools = [
  { type: "function", function: { name: "read", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "write", parameters: { type: "object", properties: { path: { type: "string" }, content: { type: "string" } }, required: ["path", "content"] } } },
  { type: "function", function: { name: "edit", parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } },
  { type: "function", function: { name: "bash", parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] } } },
];

test("auto-fold retains earlier requests according to its own prior-turn budget", () => {
  const request = { messages: [
    { role: "user", content: "Keep the field name orderRef." },
    { role: "assistant", content: "Understood." },
    { role: "user", content: "Now write the report." },
  ] };
  const small = readConfig({ RWKV_AUTOFOLD_BACKBONE_MAX_TOKENS: "0", RWKV_EPOCH_BACKBONE_MAX_TOKENS: "6000" });
  const large = readConfig({ RWKV_AUTOFOLD_BACKBONE_MAX_TOKENS: "6000", RWKV_EPOCH_BACKBONE_MAX_TOKENS: "0" });
  assert.deepEqual(foldHistoryRequest(request, small).messages, request.messages.slice(-1));
  assert.deepEqual(foldHistoryRequest(request, large).messages, request.messages);
  assert.throws(() => readConfig({ RWKV_AUTOFOLD_BACKBONE_MAX_TOKENS: "-1" }), /RWKV_AUTOFOLD_BACKBONE/);
});

function callPair(id, name, args, resultText, reasoning = "") {
  return [
    {
      role: "assistant",
      content: null,
      ...(reasoning ? { reasoning_content: reasoning } : {}),
      tool_calls: [{ id, type: "function", function: { name, arguments: JSON.stringify(args) } }],
    },
    { role: "tool", tool_call_id: id, content: resultText },
  ];
}

test("auto-fold v2: is default historyMode, preserves untouched fast-path, masks 13.5k->9k with hysteresis, and preserves spill paths", () => {
  assert.equal(readConfig({}).historyMode, "auto-fold");
  assert.equal(DEFAULT_AUTOFOLD_BUDGET_TOKENS, 13500);
  assert.equal(DEFAULT_AUTOFOLD_TARGET_TOKENS, 9000);

  const smallReq = {
    messages: [
      { role: "system", content: "You are pi." },
      { role: "user", content: "Check a.ts." },
      ...callPair("c1", "read", { path: "a.ts" }, "export const x = 1;\n", "Read file."),
    ],
    tools: baseTools,
  };
  const untouched = foldAutoFoldRequest(smallReq);
  assert.equal(untouched.folded, false);
  assert.equal(untouched.request, smallReq);

  const bigDump = "export const rowValue = '0123456789abcdef';\n".repeat(105);
  const spilledBash = `${bigDump}\n(Omitted 24000 bytes. Full output saved at: /tmp/dsh-spill/bash-1.txt. Use grep or read.)\nexit code: 0`;
  const msgs = [
    { role: "system", content: "You are pi." },
    { role: "user", content: "Audit modules." },
    ...callPair("m1", "read", { path: "src/mod1.ts" }, bigDump, "Read mod1."),
    ...callPair("m2", "bash", { command: "pytest -q" }, spilledBash, "Run pytest."),
    ...callPair("m3", "bash", { command: "pwd" }, "/workspace\nexit code: 0", "Short exempt output (<250 tok)."),
    ...callPair("m4", "read", { path: "src/mod2.ts" }, "export const m2 = 2;\n", "Keep recent 1."),
    ...callPair("m5", "read", { path: "src/mod3.ts" }, "export const m3 = 3;\n", "Keep recent 2."),
    ...callPair("m6", "read", { path: "src/mod4.ts" }, "export const m4 = 4;\n", "Keep recent 3."),
  ];
  const opts = { budgetTokens: 1500, targetTokens: 750, hardCapTokens: 4000, keepRecentPairs: 3, exemptResultTokens: 50 };
  const f1 = foldAutoFoldRequest({ messages: msgs, tools: baseTools }, opts);
  assert.equal(f1.folded, true);
  assert.ok(f1.maskedCount >= 2);
  const p1 = renderPrompt(f1.request.messages, baseTools, true);
  assert.match(p1, /\[Old read output omitted \(src\/mod1\.ts, .* re-read if exact content is needed before edit\]/);
  assert.match(p1, /\[Old bash output omitted \(pytest -q, .* full output saved at: \/tmp\/dsh-spill\/bash-1\.txt\]/);
  assert.match(p1, /\/workspace\nexit code: 0/, "short <50-tok tool output is exempt from masking");

  // Next step inside hysteresis window (<= 1600) keeps masked prefix 100% append-only!
  const f2 = foldAutoFoldRequest({
    messages: [...msgs, ...callPair("m7", "bash", { command: "echo ok" }, "ok\nexit code: 0", "Next step.")],
    tools: baseTools,
  }, opts);
  const p2 = renderPrompt(f2.request.messages, baseTools, true);
  const p1Body = p1.slice(0, p1.length - "Assistant: <think".length);
  assert.ok(p2.startsWith(p1Body), "hysteresis window preserves 100% intra-stage append-only prefix caching");

  // Also verify epoch and worklist preserve spill paths across folding
  const epochFolded = foldEpochRequest({ messages: msgs, tools: baseTools }, { budgetTokens: 1100, keepRecentPairs: 1 });
  const epochPrompt = renderPrompt(epochFolded.request.messages, baseTools, true);
  assert.match(epochPrompt, /Saved outputs \(use read\/grep to inspect\): pytest -q -> \/tmp\/dsh-spill\/bash-1\.txt/);

  const wlFolded = foldWorklistRequest({
    messages: [
      { role: "system", content: "You are pi." },
      { role: "user", content: "Turn 1" },
      ...callPair("w1", "bash", { command: "pytest" }, spilledBash, "Run."),
      ...callPair("w2", "bash", { command: "echo done" }, "done\nexit code: 0", "Done."),
      { role: "assistant", content: "Turn 1 done." },
      { role: "user", content: "Turn 2" },
    ],
    tools: baseTools,
  });
  const wlPrompt = renderPrompt(wlFolded.request.messages, baseTools, true);
  assert.match(wlPrompt, /saved at: \/tmp\/dsh-spill\/bash-1\.txt/);
});

test("folded-read-guard blocks blind edit/write on folded files, unlocks repeat-read guard, and clears after re-read", async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), "rwkv-pi-fold-guard-"));
  const spillDir = await mkdtemp(join(tmpdir(), "dsh-spill-test-"));
  t.after(async () => {
    await rm(cwd, { recursive: true, force: true });
    await rm(spillDir, { recursive: true, force: true });
  });
  await writeFile(join(cwd, "service.py"), "def calc(x):\n    return x + 1\n");
  await writeFile(join(spillDir, "pep-0634.txt"), "PEP 634 structural pattern matching\n");

  // Spill path self-healing + readable webFetchSuggestedName
  assert.equal(webFetchSuggestedName("https://peps.python.org/pep-0634/"), "pep-0634.txt");
  assert.equal(repairSpillPath("/tmp/dsh-spill/pep-0634.txt", spillDir), join(spillDir, "pep-0634.txt"));

  const rawMsgs = [
    { role: "user", content: "Fix service.py" },
    ...callPair("r1", "read", { path: "service.py" }, "def calc(x):\n    return x + 1\n"),
    ...callPair("b1", "bash", { command: "ls" }, "service.py"),
  ];
  const foldedMsgs = [
    { role: "user", content: "Fix service.py" },
    {
      role: "assistant",
      content: null,
      tool_calls: [{ id: "r1", type: "function", function: { name: "read", arguments: '{"path":"service.py"}' } }],
    },
    { role: "tool", tool_call_id: "r1", content: "[Old read output omitted (service.py, 2 lines, 12 tokens); re-read if exact content is needed before edit]" },
    ...callPair("b1", "bash", { command: "ls" }, "service.py"),
  ];
  const unread = computeFoldedUnreadPaths(rawMsgs, foldedMsgs, cwd);
  assert.deepEqual(unread, ["service.py"]);

  const sessionKey = "test-fold-session-1";
  setFoldedUnreadPaths(sessionKey, unread);
  t.after(() => setFoldedUnreadPaths(sessionKey, []));

  // 1. Loop guard exempts re-reading a folded-unread file even after 2 identical prior reads!
  const twoPriorReads = [
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "1", name: "read", arguments: { path: "service.py" } }] },
    { role: "toolResult", toolCallId: "1", toolName: "read", isError: false, content: [{ type: "text", text: "def calc(x):\n    return x + 1\n" }] },
    { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "2", name: "read", arguments: { path: "service.py" } }] },
    { role: "toolResult", toolCallId: "2", toolName: "read", isError: false, content: [{ type: "text", text: "def calc(x):\n    return x + 1\n" }] },
  ];
  assert.ok(repeatedIdenticalCall(twoPriorReads, "read", { path: "service.py" }, 2));
  assert.equal(
    repeatedIdenticalCall(twoPriorReads, "read", { path: "service.py" }, 2, {
      isFileUnseen: (p) => isFoldedUnreadPath([sessionKey], p, cwd),
    }),
    undefined,
  );

  // 2. Blind text edit and blind write on folded-unread existing file are refused
  const tolOpts = { foldSessionKey: sessionKey, spillHostDir: spillDir };
  const editTool = withTolerance(createEditToolDefinition(cwd), cwd, hostFs, tolOpts);
  const writeTool = withTolerance(createWriteToolDefinition(cwd), cwd, hostFs, tolOpts);
  const readTool = withTolerance(createReadToolDefinition(cwd), cwd, hostFs, tolOpts);

  await assert.rejects(
    editTool.execute("e1", { path: "service.py", edits: [{ oldText: "return x + 1", newText: "return x + 2" }] }, undefined, undefined, { cwd }),
    /folded out of the active context window.*Call read on service\.py/i,
  );
  await assert.rejects(
    writeTool.execute("w1", { path: "service.py", content: "def calc(x):\n    return 0\n" }, undefined, undefined, { cwd }),
    /folded out of the active context window.*Call read on service\.py/i,
  );

  // 3. Re-reading clears folded-unread state and unlocks edit; reading spilled `/tmp/dsh-spill/...` self-heals on host
  const spillRead = await readTool.execute("rs", { path: "/tmp/dsh-spill/pep-0634.txt" }, undefined, undefined, { cwd });
  assert.match(spillRead.content[0].text, /PEP 634 structural pattern matching/);

  await readTool.execute("r2", { path: "service.py" }, undefined, undefined, { cwd });
  assert.equal(isFoldedUnreadPath([sessionKey], "service.py", cwd), false);
  await editTool.execute("e2", { path: "service.py", edits: [{ oldText: "return x + 1", newText: "return x + 2" }] }, undefined, undefined, { cwd });
  assert.equal(await readFile(join(cwd, "service.py"), "utf8"), "def calc(x):\n    return x + 2\n");
});

test("tolerantWrite guards catastrophic truncation & syntax errors, and tool/web/xml parameter repairs work", async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), "rwkv-pi-write-guard-"));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const longPy = Array.from({ length: 40 }, (_, i) => `val_${i} = ${i}`).join("\n") + "\n";
  await writeFile(join(cwd, "big.py"), longPy);

  const writeTool = withTolerance(createWriteToolDefinition(cwd), cwd, hostFs);

  // 1. Catastrophic shrink (40 lines -> 3 lines) is refused before touching disk
  await assert.rejects(
    writeTool.execute("w_shrink", { path: "big.py", content: "val_0 = 0\nval_1 = 1\n" }, undefined, undefined, { cwd }),
    /Refusing to overwrite 40-line file big\.py with only 2 lines via write/,
  );
  assert.equal(await readFile(join(cwd, "big.py"), "utf8"), longPy);

  // 2. Syntax error on new write (.py and .csv) is refused before touching disk
  await assert.rejects(
    writeTool.execute("w_bad_py", { path: "broken_new.py", content: "def f(:\n    pass\n" }, undefined, undefined, { cwd }),
    /contains a syntax error/,
  );
  await assert.rejects(
    writeTool.execute("w_bad_csv", { path: "table.csv", content: "id,name,score\n1,alice,95\n2,bob\n" }, undefined, undefined, { cwd }),
    /CSV column count mismatch at row 3/,
  );
  assert.match((await checkFileSyntax('[pkg\nname = "a"\n', "Cargo.toml")) ?? "", /TOML:/);

  // 3. Native tool & web tool & XML recover aliases
  assert.deepEqual(
    prepareTolerantArguments("read", { file_path: "a.py", offset: 0, limit: "0" }),
    { path: "a.py", offset: 1 },
  );
  const grepTool = withTolerance(createGrepToolDefinition(cwd), cwd, hostFs);
  assert.deepEqual(
    grepTool.prepareArguments({ file_path: "src", pattern: ["foo", "bar"] }),
    { path: "src", pattern: "foo|bar" },
  );
  const findTool = withTolerance(createFindToolDefinition(cwd), cwd, hostFs);
  assert.deepEqual(
    findTool.prepareArguments({ directory: "src" }),
    { path: "src", pattern: "*" },
  );

  const webCtrl = createWebToolsController({});
  const ws = webCtrl.tools.find((tool) => tool.name === "web_search");
  const wf = webCtrl.tools.find((tool) => tool.name === "web_fetch");
  assert.deepEqual(ws.prepareArguments({ q: "rwkv-7 release", count: "5" }), { query: "rwkv-7 release", count: 5 });
  assert.deepEqual(wf.prepareArguments({ href: "https://rwkv.com" }), { url: "https://rwkv.com" });

  const xmlDecls = [
    { type: "function", function: { name: "web_fetch", parameters: { type: "object", properties: { url: { type: "string" } } } } },
    { type: "function", function: { name: "grep", parameters: { type: "object", properties: { pattern: { type: "string" } } } } },
  ];
  const recovered = parseCalls(
    '<tool_call>{"name":"webfetch","arguments":{"href":"https://rwkv.com"}}</tool_call>\n'
    + '<tool_call>{"name":"search_text","arguments":{"query":"rwkv"}}</tool_call>',
    xmlDecls,
    "auto",
    true,
  );
  assert.equal(recovered[0].function.name, "web_fetch");
  assert.equal(recovered[1].function.name, "grep");
});
