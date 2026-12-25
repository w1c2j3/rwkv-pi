import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TuiAltScreen, Text, VStack, stripTerminalSequences } from "@earendil-works/pi-tui";
import { readConfig } from "../dist/config.js";
import {
  computeUnifiedDiff,
  formatToolArgsLines,
  installRwkvInspector,
  resolveInspectorActor,
  RwkvInspectorStore,
} from "../dist/rwkv-inspector.js";

test("computeUnifiedDiff generates accurate unified hunks for added, modified, and deleted files", () => {
  const added = computeUnifiedDiff(undefined, "line1\nline2");
  assert.equal(added.kind, "added");
  assert.equal(added.addedLines, 2);
  assert.equal(added.removedLines, 0);
  assert.deepEqual(added.hunkLines, ["@@ -0,0 +1,2 @@", "+line1", "+line2"]);

  const modified = computeUnifiedDiff("a\nb\nc\nd", "a\nb2\nc\nd");
  assert.equal(modified.kind, "modified");
  assert.equal(modified.addedLines, 1);
  assert.equal(modified.removedLines, 1);
  assert.ok(modified.hunkLines.some((l) => l === "-b"));
  assert.ok(modified.hunkLines.some((l) => l === "+b2"));

  const deleted = computeUnifiedDiff("x\ny", undefined);
  assert.equal(deleted.kind, "deleted");
  assert.equal(deleted.removedLines, 2);
  assert.deepEqual(deleted.hunkLines, ["@@ -1,2 +0,0 @@", "-x", "-y"]);
});

test("formatToolArgsLines formats line-mode edits, writes, and generic tool parameters clearly", () => {
  const editLines = formatToolArgsLines("edit", {
    path: "src/app.py",
    edits: [{ start_line: 10, end_line: 12, start_text: "def login():", new_text: "def login(u):\n    return u" }],
  });
  assert.equal(editLines[0], "path: src/app.py");
  assert.match(editLines[1], /edits: 1 hunk/);
  assert.match(editLines[2], /L10-12/);
  assert.match(editLines[2], /def login\(\):/);

  const bashLines = formatToolArgsLines("bash", { command: "pytest -q", timeout: 30 });
  assert.deepEqual(bashLines, ["command: pytest -q", "timeout: 30"]);
});

test("RwkvInspectorStore captures live file diffs, tool args, blocked calls, and subagent traces", () => {
  const ws = mkdtempSync(join(tmpdir(), "rwkv-inspector-test-"));
  try {
    const file = join(ws, "demo.py");
    writeFileSync(file, "def add(a, b):\n    return a - b\n", "utf8");
    const cfg = readConfig({ RWKV_BASE_URL: "http://127.0.0.1:8000/v1", RWKV_MODEL: "rwkv7-test" });
    const store = new RwkvInspectorStore(cfg, { hostCwd: ws, sandboxMode: "host", defaultOpen: true });

    store.onAgentStart();
    store.onMessageStart("assistant");
    store.onThinkingDelta("Inspecting bug in demo.py");
    store.capturePreEdit("tc-1", "edit", { path: "demo.py", edits: [{ start_line: 2, end_line: 2, start_text: "    return a - b", new_text: "    return a + b" }] });
    store.onToolStart("tc-1", "edit", { path: "demo.py", edits: [{ start_line: 2, end_line: 2, start_text: "    return a - b", new_text: "    return a + b" }] });
    writeFileSync(file, "def add(a, b):\n    return a + b\n", "utf8");
    store.onToolEnd("tc-1", "edit", { content: [{ type: "text", text: "Updated demo.py" }] }, false, 38);
    store.recordBlockedTool("tc-2", "bash", { command: "pytest" }, "Repeated identical call");
    store.onMessageEnd({ role: "assistant", model: "rwkv7-test", provider: "rwkv", usage: { input: 1200, output: 150 } });
    store.syncSubagents([
      {
        id: "rwkv-1",
        name: "fix-tests",
        task: "Fix tests",
        write: true,
        maxRequests: 16,
        timeoutSeconds: 300,
        state: "completed",
        dir: ws,
        createdAt: Date.now() - 5000,
        startedAt: Date.now() - 4000,
        finishedAt: Date.now(),
        requests: 3,
        toolCalls: 4,
        toolErrors: 0,
        lastTool: "bash pytest",
        changes: [{ path: "demo.py", kind: "modified" }],
        applied: true,
        addedLines: 1,
        removedLines: 1,
        work: { responses: 3, inputTokens: 2000, outputTokens: 300, toolCalls: 4, toolErrors: 0, unknownUsage: 0 },
        recentTools: [{ ts: Date.now(), toolName: "read", argsPreview: "{\"path\":\"demo.py\"}", durationMs: 12 }],
      },
    ], { getDiff: () => "@@ -1,2 +1,2 @@\n-    return a - b\n+    return a + b" });

    assert.equal(store.tools.length, 2);
    assert.equal(store.tools[0].status, "ok");
    assert.equal(store.tools[1].status, "blocked");
    assert.equal(store.diffs.length, 1);
    assert.equal(store.diffs[0].path, "demo.py");
    assert.equal(store.diffs[0].addedLines, 1);
    assert.equal(store.diffs[0].removedLines, 1);
    assert.equal(store.subagents.length, 1);
    assert.equal(store.subagents[0].recentTools.length, 1);
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test("installRwkvInspector mounts responsive HStack split-pane into TuiAltScreen and renders all 4 tabs", async () => {
  const ws = mkdtempSync(join(tmpdir(), "rwkv-inspector-tui-"));
  try {
    let cols = 140;
    const rows = 28;
    const fakeTerminal = {
      get columns() { return cols; },
      get rows() { return rows; },
      kittyProtocolActive: false,
      start() {},
      stop() {},
      async drainInput() {},
      write() {},
      moveBy() {},
      hideCursor() {},
      showCursor() {},
      clearLine() {},
      clearFromCursor() {},
      clearScreen() {},
      setTitle() {},
    };
    const tui = new TuiAltScreen(fakeTerminal, false);
    const leftBase = new VStack([{ component: new Text("LEFT PI CHAT AREA"), basis: 0, grow: 1 }]);
    tui.setLayoutRoot(leftBase);

    const fakeTheme = {
      fg: (_c, text) => text,
      bg: (_c, text) => text,
      bold: (text) => text,
    };

    const handlers = new Map();
    const commands = new Map();
    const shortcuts = new Map();
    const fakePi = {
      on(ev, fn) { handlers.set(ev, fn); return () => {}; },
      registerCommand(name, def) { commands.set(name, def); },
      registerShortcut(key, def) { shortcuts.set(key, def); },
    };

    const cfg = readConfig({ RWKV_BASE_URL: "http://127.0.0.1:8000/v1", RWKV_MODEL: "rwkv7-f" });
    const store = installRwkvInspector(fakePi, cfg, { hostCwd: ws, sandboxMode: "host" });

    const notifications = [];
    const fakeCtx = {
      hasUI: true,
      mode: "tui",
      model: { id: "rwkv7-f", provider: "rwkv" },
      ui: {
        notify: (m) => notifications.push(m),
        setWidget: (_key, factory) => {
          if (typeof factory === "function") factory(tui, fakeTheme);
        },
      },
    };

    handlers.get("session_start")({}, fakeCtx);
    await new Promise((r) => setTimeout(r, 5));

    store.onToolStart("c1", "bash", { command: "echo hello" });
    store.onToolEnd("c1", "bash", { content: [{ type: "text", text: "hello" }] }, false, 15);

    // Wide terminal (140 cols): both left pi and right RWKV Inspector render side-by-side
    tui.start();
    tui.renderNow(true);
    const wideScreen = tui.getScreenLines().map(stripTerminalSequences).join("\n");
    assert.match(wideScreen, /LEFT PI CHAT AREA/);
    assert.match(wideScreen, /◆ RWKV/);
    assert.match(wideScreen, /4子Agent\(0\)/);
    assert.match(wideScreen, /echo hello/);
    assert.match(wideScreen, /│/);

    // Switch through tabs via /rwkv-panel command
    await commands.get("rwkv-panel").handler("tools", fakeCtx);
    tui.renderNow(true);
    assert.match(tui.getScreenLines().map(stripTerminalSequences).join("\n"), /command: echo hello/);

    await commands.get("rwkv-panel").handler("diff", fakeCtx);
    tui.renderNow(true);
    assert.match(tui.getScreenLines().map(stripTerminalSequences).join("\n"), /尚未对工作区文件产生代码修改/);

    await commands.get("rwkv-panel").handler("subagents", fakeCtx);
    tui.renderNow(true);
    assert.match(tui.getScreenLines().map(stripTerminalSequences).join("\n"), /运行参数与引擎配置/);

    // Verify /rwkv-panel width actually updates HStack split proportions
    const dividerCol = (lines) => {
      const row = lines.find((l) => l.includes("│") && l.includes("LEFT PI CHAT AREA"));
      return row ? row.indexOf("│") : -1;
    };
    const colBefore = dividerCol(tui.getScreenLines().map(stripTerminalSequences));
    await commands.get("rwkv-panel").handler("width 60", fakeCtx);
    tui.renderNow(true);
    const colAfter = dividerCol(tui.getScreenLines().map(stripTerminalSequences));
    assert.ok(colBefore > 0 && colAfter > 0 && colAfter < colBefore, `expected divider to shift left: before=${colBefore}, after=${colAfter}`);

    // Verify recordBlockedTool updates running entry in place without leaving a stuck duplicate
    store.onToolStart("c_block", "edit", { path: "a.py", edits: [null, "bad"] });
    store.recordBlockedTool("c_block", "edit", { path: "a.py", edits: [null, "bad"] }, "loop guard");
    store.onToolEnd("c_block", "edit", { content: [{ type: "text", text: "blocked" }] }, true, 1);
    const blockEntries = store.tools.filter((e) => e.toolCallId === "c_block");
    assert.equal(blockEntries.length, 1);
    assert.equal(blockEntries[0].status, "blocked");
    tui.renderNow(true); // malformed edit.edits must not crash render

    // Verify syncSubagents caches getDiff calls for unchanged finished subagents
    let diffCalls = 0;
    const sub = { id: "s1", name: "worker", state: "completed", write: true, requests: 1, toolCalls: 1, toolErrors: 0, work: { inputTokens: 10, outputTokens: 5 }, startedAt: 1, finishedAt: 2, changes: [{ kind: "modified", path: "a.py" }], addedLines: 1, removedLines: 0, applied: false };
    const getDiff = () => { diffCalls++; return "--- a/a.py\n+++ b/a.py\n"; };
    store.syncSubagents([sub], { getDiff });
    store.syncSubagents([sub], { getDiff });
    assert.equal(diffCalls, 1);

    // Narrow terminal (80 cols): right pane auto-hides, left pi gets 100% width
    cols = 80;
    tui.renderNow(true);
    const narrowScreen = tui.getScreenLines().map(stripTerminalSequences).join("\n");
    assert.match(narrowScreen, /LEFT PI CHAT AREA/);
    assert.doesNotMatch(narrowScreen, /◆ RWKV/);

    // Toggle off on wide terminal
    cols = 140;
    shortcuts.get("ctrl+\\").handler(fakeCtx);
    tui.renderNow(true);
    assert.doesNotMatch(tui.getScreenLines().map(stripTerminalSequences).join("\n"), /◆ RWKV/);

    // Shutdown cleanly restores original layout root
    handlers.get("session_shutdown")({}, fakeCtx);
    tui.stop();
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});

test("resolveInspectorActor and inspector TUI cleanly separate main orchestrator, RWKV batch, and RWKV subagents", async () => {
  assert.equal(resolveInspectorActor({ id: "Qwen4-35B-A3B-Q8_0", provider: "teacher" }, "read"), "主控·Qwen4");
  assert.equal(resolveInspectorActor({ id: "Qwen4-35B-A3B-Q8_0", provider: "teacher" }, "rwkv_batch_generate"), "RWKV·批量");
  assert.equal(resolveInspectorActor({ id: "deepseek-chat", provider: "deepseek-main" }, "subagent_plan"), "主控·DeepSeek");
  assert.equal(resolveInspectorActor({ id: "rwkv7-g1n", provider: "rwkv" }, "bash"), "RWKV");

  const ws = mkdtempSync(join(tmpdir(), "rwkv-inspector-roles-"));
  try {
    const fakeTerminal = {
      columns: 140,
      rows: 32,
      kittyProtocolActive: false,
      start() {},
      stop() {},
      async drainInput() {},
      write() {},
      moveBy() {},
      hideCursor() {},
      showCursor() {},
      clearLine() {},
      clearFromCursor() {},
      clearScreen() {},
      setTitle() {},
    };
    const tui = new TuiAltScreen(fakeTerminal, false);
    tui.setLayoutRoot(new VStack([{ component: new Text("LEFT"), basis: 0, grow: 1 }]));
    const fakeTheme = { fg: (_c, s) => s, bg: (_c, s) => s, bold: (s) => s };

    const handlers = new Map();
    const commands = new Map();
    const fakePi = {
      on(ev, fn) { handlers.set(ev, fn); return () => {}; },
      registerCommand(name, def) { commands.set(name, def); },
      registerShortcut() {},
    };
    const cfg = readConfig({ RWKV_BASE_URL: "http://127.0.0.1:8000/v1", RWKV_MODEL: "rwkv7-g1n" });
    const store = installRwkvInspector(fakePi, cfg, { hostCwd: ws, sandboxMode: "host" });
    const fakeCtx = {
      hasUI: true,
      mode: "tui",
      model: { id: "Qwen4-35B-A3B-Q8_0", provider: "teacher" },
      ui: {
        notify() {},
        setWidget: (_k, f) => { if (typeof f === "function") f(tui, fakeTheme); },
      },
    };
    handlers.get("session_start")({}, fakeCtx);
    await new Promise((r) => setTimeout(r, 5));

    // Main orchestrator read
    handlers.get("tool_execution_start")({ toolCallId: "m1", toolName: "read", args: { path: "README.md" } }, fakeCtx);
    handlers.get("tool_execution_end")({ toolCallId: "m1", toolName: "read", result: {}, isError: false, durationMs: 10 }, fakeCtx);

    // RWKV batch generate writing a file
    const batchArgs = { tasks: [{ name: "slide1", path: "slide_01.html", prompt: "make slide" }], write: true };
    handlers.get("tool_call")({ toolCallId: "b1", toolName: "rwkv_batch_generate", input: batchArgs }, fakeCtx);
    handlers.get("tool_execution_start")({ toolCallId: "b1", toolName: "rwkv_batch_generate", args: batchArgs }, fakeCtx);
    writeFileSync(join(ws, "slide_01.html"), "<!DOCTYPE html>\n<html><body>Hi</body></html>\n", "utf8");
    handlers.get("tool_execution_end")({ toolCallId: "b1", toolName: "rwkv_batch_generate", result: {}, isError: false, durationMs: 1200 }, fakeCtx);

    // RWKV subagent running bash
    store.syncSubagents([{
      id: "rwkv-16",
      name: "test_enhanced",
      task: "run convert",
      write: false,
      maxRequests: 6,
      timeoutSeconds: 120,
      state: "completed",
      dir: ws,
      createdAt: Date.now() - 5000,
      startedAt: Date.now() - 4000,
      finishedAt: Date.now(),
      requests: 2,
      toolCalls: 1,
      toolErrors: 0,
      work: { responses: 2, inputTokens: 800, outputTokens: 200, toolCalls: 1, toolErrors: 0, unknownUsage: 0 },
      recentTools: [{ ts: Date.now(), toolName: "bash", argsPreview: "{\"command\":\"python3 convert.py\"}", durationMs: 85 }],
    }]);

    tui.start();
    await commands.get("rwkv-panel").handler("tools", fakeCtx);
    tui.renderNow(true);
    const toolsScreen = tui.getScreenLines().map(stripTerminalSequences).join("\n");
    assert.match(toolsScreen, /◆ 主控⇄RWKV/);
    assert.match(toolsScreen, /角色分流:/);
    assert.match(toolsScreen, /\[主控·Qwen4\] read/);
    assert.match(toolsScreen, /\[RWKV·批量\] rwkv_batch_generate/);
    assert.match(toolsScreen, /\[子Agent·rwkv-16\] bash/);
    assert.doesNotMatch(toolsScreen, /rwkv-teacher/);

    // Batch write diff captured under RWKV·批量
    assert.equal(store.diffs.length, 1);
    assert.equal(store.diffs[0].actor, "RWKV·批量");
    assert.equal(store.diffs[0].path, "slide_01.html");

    handlers.get("session_shutdown")({}, fakeCtx);
    tui.stop();
  } finally {
    rmSync(ws, { recursive: true, force: true });
  }
});
