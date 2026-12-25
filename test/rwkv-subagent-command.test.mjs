import assert from "node:assert/strict";
import test from "node:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import rwkvExtension from "../dist/extension.js";
import { cleanGeneratedOutput, runRwkvBatchGenerate } from "../dist/rwkv-batch-generate.js";

test("/rwkv-subagent stays 100% pure RWKV by default, toggles DeepSeek+RWKV on demand, and computes exact cost savings", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "rwkv-subagent-cmd-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const prior = { ...process.env };
  t.after(() => {
    for (const k of Object.keys(process.env)) if (!(k in prior)) delete process.env[k];
    Object.assign(process.env, prior);
  });

  Object.assign(process.env, {
    RWKV_BASE_URL: "http://127.0.0.1:19580/v1",
    RWKV_MODEL: "rwkv7-g1l-7.2b-mastery-r2-merged",
    RWKV_API_KEY: "local-rwkv",
    RWKV_SANDBOX: "none",
    RWKV_SUBAGENT_SANDBOX: "none",
    RWKV_PI_DATA_ROOT: root,
    DEEPSEEK_API_KEY: "sk-test-fixture",
    TEACHER_BASE_URL: "",
    TEACHER_MODEL: "",
    RWKV_SUBAGENT_AUTO: "",
  });

  const providers = [];
  const tools = new Map();
  const commands = new Map();
  const hooks = new Map();
  const messages = [];
  let activeTools = ["read", "write", "edit", "bash", "grep", "find", "ls", "web_search", "web_fetch"];
  let currentModel = { provider: "rwkv", id: "rwkv7-g1l-7.2b-mastery-r2-merged" };
  let widgetContent;

  const pi = {
    registerProvider(p) { providers.push(p); },
    registerTool(tool) { tools.set(tool.name, tool); },
    registerCommand(name, opts) { commands.set(name, opts); },
    on(event, fn) { hooks.set(event, [...(hooks.get(event) ?? []), fn]); },
    getActiveTools: () => [...activeTools],
    setActiveTools(next) { activeTools = [...next]; },
    async setModel(m) { currentModel = m; return true; },
    sendMessage(m) { messages.push(m); },
  };

  rwkvExtension(pi);

  // 1. Default state: active model is 100% pure RWKV; subagent_* tools are defaultActive=false and inactive!
  assert.equal(currentModel.provider, "rwkv");
  assert.equal(tools.get("subagent_plan")?.defaultActive, false);
  assert.equal(activeTools.includes("subagent_plan"), false);
  assert.equal(commands.has("rwkv-subagent"), true);

  const ctx = {
    cwd: root,
    model: currentModel,
    isIdle: () => true,
    sessionManager: { getBranch: () => [] },
    ui: {
      notify() {},
      setStatus() {},
      setWidget(_k, lines) { widgetContent = lines; },
    },
  };
  const emit = async (name, ev) => Promise.all((hooks.get(name) ?? []).map((fn) => fn(ev, ctx)));

  // Even if CLI `--tools` initially activated subagent_plan before session_start, session_start strips it when disabled
  activeTools.push("subagent_plan", "subagent_start");
  await emit("session_start", {});
  assert.equal(activeTools.includes("subagent_plan"), false);
  assert.equal(activeTools.includes("edit"), true);

  // Write tools & system prompt untouched when /rwkv-subagent is NOT enabled
  const sysOptsOff = { selectedTools: [...activeTools] };
  const beforeOff = await emit("before_agent_start", { prompt: "修复 bug", systemPrompt: "BASE_RWKV_PROMPT", systemPromptOptions: sysOptsOff });
  assert.equal(beforeOff.every((r) => r === undefined), true);
  const writeCall = await emit("tool_call", { toolName: "edit" });
  assert.equal(writeCall.every((r) => r === undefined), true);

  // Record a pure RWKV turn
  await emit("message_end", { message: { role: "assistant", provider: "rwkv", usage: { input: 3000, output: 600 } } });
  await emit("tool_execution_end", { toolName: "edit", isError: false });

  // 2. Enable via `/rwkv-subagent`
  await commands.get("rwkv-subagent").handler("", ctx);
  ctx.model = currentModel;
  assert.equal(currentModel.provider, "deepseek-main");
  assert.equal(currentModel.id, "deepseek-chat");
  assert.equal(tools.has("subagent_plan"), true);
  assert.equal(activeTools.includes("subagent_start"), true);
  assert.equal(activeTools.includes("edit"), false);
  assert.ok(Array.isArray(widgetContent) && widgetContent.length === 3);
  assert.doesNotMatch(widgetContent.join("\n"), /省钱账单|Claude旗舰/);

  // Main DeepSeek agent is blocked from direct code edits; before_agent_start returns systemPrompt with delegation suffix
  const blocked = await emit("tool_call", { toolName: "edit" });
  assert.equal(blocked.some((r) => r?.block === true), true);
  const sysOptsOn = { selectedTools: [...activeTools] };
  const beforeOn = await emit("before_agent_start", { prompt: "重构模块", systemPrompt: "BASE_DS_PROMPT", systemPromptOptions: sysOptsOn });
  const promptResult = beforeOn.find((r) => r?.systemPrompt)?.systemPrompt ?? "";
  assert.match(promptResult, /BASE_DS_PROMPT/);
  assert.match(promptResult, /\/rwkv-subagent 协同编排模式已开启/);

  // Simulate DeepSeek light planning turn + cost report
  await emit("message_end", { message: { role: "assistant", provider: "deepseek-main", usage: { input: 800, cacheRead: 1200, output: 150 } } });
  await commands.get("rwkv-subagent").handler("cost", ctx);
  assert.equal(messages.length, 1);
  assert.match(messages[0].content, /RWKV 工作量分担报告/);
  assert.match(messages[0].content, /100\.0%/);
  assert.doesNotMatch(messages[0].content, /省钱账单|真实 API 费用对比/);

  // 3. Disable via `/rwkv-subagent off` -> back to pure RWKV solo!
  await commands.get("rwkv-subagent").handler("off", ctx);
  ctx.model = currentModel;
  assert.equal(currentModel.provider, "rwkv");
  assert.equal(activeTools.includes("edit"), true);
  assert.equal(activeTools.includes("subagent_start"), false);
  assert.equal(widgetContent, undefined);

  await emit("session_shutdown", {});
});

test("/rwkv-subagent auto-enables generic Qwen4 teacher when RWKV_SUBAGENT_AUTO=1, supports >16 steps, subagent_reject, and self-hosted cost accounting", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "rwkv-subagent-qwen4-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const prior = { ...process.env };
  t.after(() => {
    for (const k of Object.keys(process.env)) if (!(k in prior)) delete process.env[k];
    Object.assign(process.env, prior);
  });

  Object.assign(process.env, {
    RWKV_BASE_URL: "http://127.0.0.1:18090/v1",
    RWKV_MODEL: "rwkv7-g1n-7.2b-stage1-4b-60k-ortho-r128-merged",
    RWKV_API_KEY: "rwkv-local",
    RWKV_SANDBOX: "none",
    RWKV_SUBAGENT_SANDBOX: "none",
    RWKV_PI_DATA_ROOT: root,
    TEACHER_KIND: "qwen",
    TEACHER_BASE_URL: "http://127.0.0.1:18080/v1",
    TEACHER_MODEL: "Qwen4-35B-A3B-Q8_0",
    TEACHER_API_KEY: "rwkv-local",
    TEACHER_CONTEXT_WINDOW: "131072",
    TEACHER_MAX_TOKENS: "16384",
    RWKV_SUBAGENT_AUTO: "1",
    DEEPSEEK_API_KEY: "",
    RWKV_WEB_API_KEY: "",
  });

  const providers = [];
  const tools = new Map();
  const commands = new Map();
  const hooks = new Map();
  const messages = [];
  let activeTools = ["read", "write", "edit", "bash", "grep", "find", "ls"];
  let currentModel = { provider: "rwkv", id: "rwkv7-g1n-7.2b-stage1-4b-60k-ortho-r128-merged" };
  let widgetContent;

  const pi = {
    registerProvider(p) { providers.push(p); },
    registerTool(tool) { tools.set(tool.name, tool); },
    registerCommand(name, opts) { commands.set(name, opts); },
    on(event, fn) { hooks.set(event, [...(hooks.get(event) ?? []), fn]); },
    getActiveTools: () => [...activeTools],
    setActiveTools(next) { activeTools = [...next]; },
    async setModel(m) { currentModel = m; return true; },
    sendMessage(m) { messages.push(m); },
  };

  rwkvExtension(pi);

  // Generic teacher provider pre-registered; DeepSeek not registered when only custom teacher is configured
  assert.ok(providers.some((p) => p.id === "teacher"));
  assert.equal(tools.has("subagent_reject"), true);

  const ctx = {
    cwd: root,
    model: currentModel,
    isIdle: () => true,
    sessionManager: { getBranch: () => [] },
    ui: {
      notify() {},
      setStatus() {},
      setWidget(_k, lines) { widgetContent = lines; },
    },
  };
  const emit = async (name, ev) => Promise.all((hooks.get(name) ?? []).map((fn) => fn(ev, ctx)));

  // Auto-enables Qwen4 orchestrator on session_start
  await emit("session_start", {});
  ctx.model = currentModel;
  assert.equal(currentModel.provider, "teacher");
  assert.equal(currentModel.id, "Qwen4-35B-A3B-Q8_0");
  assert.equal(activeTools.includes("subagent_plan"), true);
  assert.equal(activeTools.includes("subagent_reject"), true);
  assert.equal(activeTools.includes("write"), false);
  assert.ok(Array.isArray(widgetContent) && widgetContent.length === 3);
  assert.match(widgetContent[0], /Qwen4-35B-A3B-Q8_0 \(自有卡\)/);
  assert.doesNotMatch(widgetContent.join("\n"), /省钱账单|Claude旗舰/);

  // Delegation prompt is general-purpose and names Qwen4
  const sysOpts = { selectedTools: [...activeTools] };
  const before = await emit("before_agent_start", { prompt: "生成 20 页网页报告", systemPrompt: "BASE", systemPromptOptions: sysOpts });
  const promptText = before.find((r) => r?.systemPrompt)?.systemPrompt ?? "";
  assert.match(promptText, /Qwen4-35B-A3B-Q8_0/);
  assert.doesNotMatch(promptText, /unittest discover/);

  // Supports planning >16 parallel steps (e.g. 20 slides/modules)
  const steps = Array.from({ length: 20 }, (_, i) => ({
    name: `page_${i + 1}`,
    task: `生成第 ${i + 1} 页 HTML`,
    write: true,
  }));
  const planned = await tools.get("subagent_plan").execute("t1", { goal: "批量生成 20 页网页", steps }, undefined, undefined, ctx);
  assert.equal(planned.details.steps.length, 20);

  // Self-hosted teacher tokens record ¥0 billed API cost while tracking workload accurately
  await emit("message_end", { message: { role: "assistant", provider: "teacher", usage: { input: 2000, cacheRead: 1000, output: 500 } } });
  await emit("tool_execution_end", { toolName: "read", isError: false });
  await commands.get("rwkv-subagent").handler("cost", ctx);
  assert.equal(messages.length, 1);
  assert.match(messages[0].content, /Qwen4-35B-A3B-Q8_0 \(自有卡\)/);
  assert.match(messages[0].content, /RWKV 工作量分担报告/);
  assert.doesNotMatch(messages[0].content, /真实 API 费用对比|省钱账单/);

  // Can disable back to pure RWKV and re-enable via `/rwkv-subagent qwen`
  await commands.get("rwkv-subagent").handler("off", ctx);
  assert.equal(currentModel.provider, "rwkv");
  await commands.get("rwkv-subagent").handler("qwen", ctx);
  assert.equal(currentModel.provider, "teacher");
  assert.equal(currentModel.id, "Qwen4-35B-A3B-Q8_0");

  await emit("session_shutdown", {});
});

test("rwkv_batch_generate cleans RWKV HTML output, rejects path escapes, and writes files in parallel", async (t) => {
  const root = mkdtempSync(join(tmpdir(), "rwkv-batch-gen-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  // Output cleaning: strips <think>, stray `>`, markdown fences, and adds <!DOCTYPE html>
  const cleaned = cleanGeneratedOutput("<think>plan</think>\n>\n```html\n<html lang=\"zh-CN\"><body>Hi</body></html>\n```", "html");
  assert.equal(cleaned.valid, true);
  assert.match(cleaned.text, /^<!DOCTYPE html>\n<html lang="zh-CN"><body>Hi<\/body><\/html>\n$/);

  // Handles RWKV agent weights that accidentally emit a <tool_call> write JSON or literal-escaped HTML
  const fromTool = cleanGeneratedOutput(
    '<think>ok</think><tool_call>{"name":"write","arguments":{"path":"a.html","content":"<!DOCTYPE html>\\n<html lang=\\"zh-CN\\">\\n<body>Hi</body>\\n</html>"}}</tool_call>',
    "html",
  );
  assert.equal(fromTool.valid, true);
  assert.equal(fromTool.text.includes("\\n"), false);
  assert.match(fromTool.text, /^<!DOCTYPE html>\n<html lang="zh-CN">\n<body>Hi<\/body>\n<\/html>\n$/);

  const fromEscaped = cleanGeneratedOutput(
    '<!DOCTYPE html>\\n<html lang=\\"zh-CN\\">\\n<head>\\n<title>T</title>\\n</head>\\n<body>OK</body>\\n</html>',
    "html",
  );
  assert.equal(fromEscaped.valid, true);
  assert.equal(fromEscaped.text.includes("\\n"), false);
  assert.match(fromEscaped.text, /^<!DOCTYPE html>\n<html lang="zh-CN">\n/);

  const cfg = {
    backend: "lightning",
    baseUrl: "http://127.0.0.1:18090/v1",
    modelId: "rwkv7-test",
    apiKey: "rwkv-local",
    contextWindow: 65536,
    maxTokens: 4096,
  };

  // Path traversal refused before any network request
  await assert.rejects(
    runRwkvBatchGenerate(root, cfg, { tasks: [{ path: "../escape.html", prompt: "x" }] }, { fetcher: async () => { throw new Error("must not fetch"); } }),
    /outside workspace/,
  );

  let seenRequests = 0;
  const mockFetch = async (_url, init) => {
    seenRequests++;
    const body = JSON.parse(String(init.body));
    const userPrompt = body.messages[1].content;
    return {
      ok: true,
      json: async () => ({
        choices: [{ message: { content: `>\n<!DOCTYPE html><html><body><h1>${userPrompt}</h1></body></html>` } }],
        usage: { prompt_tokens: 120, completion_tokens: 340 },
      }),
    };
  };

  const summary = await runRwkvBatchGenerate(
    root,
    cfg,
    {
      sharedSystemPrompt: "深色科技风 16:9 幻灯片",
      tasks: [
        { name: "s1", path: "slides/slide_01.html", prompt: "Slide One", format: "html" },
        { name: "s2", path: "slides/slide_02.html", prompt: "Slide Two", format: "html" },
      ],
    },
    { fetcher: mockFetch },
  );

  assert.equal(seenRequests, 2);
  assert.equal(summary.succeeded, 2);
  assert.equal(summary.failed, 0);
  assert.deepEqual(summary.writtenFiles, ["slides/slide_01.html", "slides/slide_02.html"]);
  assert.equal(summary.totalOutputTokens, 680);
  assert.match(readFileSync(join(root, "slides/slide_01.html"), "utf8"), /^<!DOCTYPE html><html><body><h1>Slide One<\/h1><\/body><\/html>\n$/);
  assert.match(readFileSync(join(root, "slides/slide_02.html"), "utf8"), /^<!DOCTYPE html><html><body><h1>Slide Two<\/h1><\/body><\/html>\n$/);
});
