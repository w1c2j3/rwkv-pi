// Native Pi recovery probe. Reference answers stay outside the student workspace.
// Usage: node scripts/run-pi-source.mjs scripts/opd_recovery.mjs tasks.jsonl profile.json out {clean|stale|project|wide} [workers]
import { createHash } from "node:crypto";
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import assert from "node:assert/strict";
import { openNativePiSession } from "../pipeline/collect-native-pi-baton.mjs";
import { WorkspaceSandbox } from "../dist/sandbox.js";
import { promptForRequest } from "../dist/prompt.js";

const [tasksPath, profilePath, output, mode, workers = "8"] = process.argv.slice(2);
const profile = JSON.parse(readFileSync(profilePath, "utf8"));
const tasks = readFileSync(tasksPath, "utf8").trim().split("\n").map(line => JSON.parse(line));
const hash = data => createHash("sha256").update(data).digest("hex");
assert(["clean", "stale", "project", "wide"].includes(mode));
const wide = mode === "wide";
const project = mode === "project" || wide;
assert(Number.isSafeInteger(+workers) && +workers > 0);
assert.equal(profile.backend, "lightning");
assert.equal(profile.historyMode, "auto-fold");
assert.equal(profile.toolFormat, "xml");
assert.equal(new Set(tasks.map(t => t.id)).size, tasks.length);
for (const t of tasks) {
  assert(/^[\w-]+$/.test(t.id) && t.id !== "plan" && t.prompt);
  if (project) {
    if (wide) assert(Number.isSafeInteger(t.maxRequests) && t.maxRequests > 0 && t.maxRequests <= 30);
    assert(Object.keys(t.files).length >= 2);
    for (const [name, content] of Object.entries(t.files)) {
      assert(name.split("/").every(part => (wide ? /^\.?[\w-][\w.-]*$/ : /^[\w-][\w.-]*$/).test(part)));
      assert(typeof content === "string" && content.length <= 500000);
    }
    for (const [name, next] of Object.entries(t.conflict ?? {})) {
      assert(Object.hasOwn(t.files, name) && typeof next === "string" && next !== t.files[name]);
    }
  } else {
    assert(/^[\w-]+\.py$/.test(t.path) && t.initial && t.broken && t.initial !== t.broken);
  }
}
const models = await (await fetch(profile.baseUrl + "/models")).json();
assert.equal(models.data[0].id, profile.model);
const protocol = {
  source: hash(readFileSync(new URL(import.meta.url))), tasks: hash(readFileSync(tasksPath)),
  collector: hash(readFileSync(new URL("../pipeline/collect-native-pi-baton.mjs", import.meta.url))),
  profile: hash(readFileSync(profilePath)), workers: +workers, mode, requestLimit: wide ? "per-task" : project ? 10 : 7, timeoutMs: 240000,
};
mkdirSync(output, {recursive:true});
const lock = join(output, "plan.json");
if (existsSync(lock)) assert.deepEqual(JSON.parse(readFileSync(lock, "utf8")), protocol);
else writeFileSync(lock, JSON.stringify(protocol, null, 2), {flag:"wx"});

function snapshot(dir, name) {
  let parent = dir;
  for (const part of name.split("/").slice(0,-1)) {
    parent = join(parent, part);
    if (!lstatSync(parent, {throwIfNoEntry:false})?.isDirectory()) return null;
  }
  const file = join(dir, name);
  if (!existsSync(file)) return null;
  const s = lstatSync(file);
  if (!s.isFile() || s.size > 500000) return null;
  return readFileSync(file, "utf8");
}

async function run(t) {
  const root = mkdtempSync(join(tmpdir(), "pi-recovery-"));
  const dir = join(root, "project"), agentDir = join(root, "agent");
  const start = Date.now();
  const requestLimit = wide ? t.maxRequests : protocol.requestLimit;
  let session, timer, ended, changed = false, timedOut = false, limit = false;
  const prompts = [], messages = [], toolStates = [];
  try {
    mkdirSync(dir);
    mkdirSync(agentDir);
    const inputs = project ? t.files : { [t.path]: mode === "clean" ? t.broken : t.initial };
    const conflict = project ? t.conflict : mode === "stale" ? { [t.path]: t.broken } : null;
    const state = () => Object.fromEntries(Object.keys(inputs).map(name => [name, snapshot(dir, name)]));
    const states = [];
    for (const [name, content] of Object.entries(inputs)) {
      mkdirSync(dirname(join(dir, name)), {recursive:true});
      writeFileSync(join(dir, name), content, {flag:"wx"});
    }
    const sandbox = new WorkspaceSandbox(dir);
    await sandbox.probe();
    ({session} = await openNativePiSession({cwd:sandbox.cwd, sandbox, agentDir, profile, tag:t.id}));
    const onPayload = session.agent.onPayload;
    session.agent.onPayload = async (payload, model) => {
      if (prompts.length >= requestLimit) {
        limit = true;
        throw new Error("Request budget reached");
      }
      const req = (await onPayload?.(payload, model)) ?? payload;
      assert.deepEqual(req.tools.map(t => t.function.name).sort(), ["bash","edit","find","grep","ls","read","write"]);
      if (project && !wide) states.push(state());
      prompts.push(promptForRequest(req, "xml").prompt);
      return req;
    };
    const previous = session.agent.beforeToolCall;
    session.agent.beforeToolCall = async (ctx, signal) => {
      const call = ctx.toolCall;
      const name = project ? String(call.arguments?.path ?? "").replace(/^(?:\.\/|\/workspace\/)/, "") : t.path;
      if (conflict && !changed && call.name === "edit" && Object.hasOwn(conflict, name)
        && snapshot(dir, name) === inputs[name]) {
        // Emulate another editor's completed rename. Native edit still resolves the call and reports its own result.
        const staged = join(root, "replacement");
        writeFileSync(staged, conflict[name], {flag:"wx"});
        renameSync(staged, join(dir, name));
        changed = true;
      }
      toolStates.push({step:prompts.length, id:call.id, name:call.name, changed});
      return previous?.(ctx, signal);
    };
    session.subscribe(ev => {
      if (ev.type !== "message_end") return;
      const m = ev.message;
      if (!["assistant","toolResult"].includes(m.role)) return;
      messages.push({step:prompts.length, role:m.role, stop:m.stopReason, error:m.errorMessage,
        failed:m.isError, name:m.toolName, callId:m.toolCallId, content:m.content,
        ...(m.role === "toolResult" && m.toolName === "edit" ? {post:project ? state() : snapshot(dir, t.path)} : {})});
      if (m.role === "assistant") ended = m.stopReason;
    });
    timer = setTimeout(() => { timedOut = true; void session.abort(); }, protocol.timeoutMs);
    try { await session.prompt(t.prompt); }
    catch (err) { if (!limit && !timedOut) throw err; }
    return {id:t.id, mode, model:profile.model, elapsed:(Date.now()-start)/1000, limit, timedOut, ended,
      changed, prompts, messages, toolStates,
      ...(project ? {states, final:state()} : {source:snapshot(dir, t.path)}),
      ...(wide ? {requestLimit, extraFiles:readdirSync(dir, {recursive:true}).filter(p =>
        !Object.hasOwn(inputs, p) && !lstatSync(join(dir,p)).isDirectory())} : {}),
      files:readdirSync(dir, {recursive:project}).sort()};
  } finally {
    clearTimeout(timer);
    session?.dispose();
    rmSync(root,{recursive:true,force:true});
  }
}
let index = 0, count = 0;
async function worker() {
  while (index < tasks.length) {
    const task = tasks[index++], dest = join(output, task.id + ".json");
    if (!existsSync(dest)) {
      const result = await run(task);
      writeFileSync(dest + ".tmp", JSON.stringify(result));
      renameSync(dest + ".tmp", dest);
    }
    if (++count % 8 === 0 || count === tasks.length) console.log(new Date().toISOString(), mode, count, tasks.length);
  }
}
await Promise.all(Array.from({length:+workers}, worker));

