// Reconstruct the first read -> edit decision. No generated shell commands are replayed.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { buildNativeRwkvConfig, convertPiMessagesToSegments } from "../pipeline/collect-native-pi-baton.mjs";
import { historyCheck, inactiveHistorySettings } from "../dist/doctor.js";

if (process.argv[2] === "--profile") {
  const p = JSON.parse(readFileSync(process.argv[3], "utf8"));
  if (p.backend !== "lightning" || p.api === "openai-completions") {
    throw new Error("Expected a native Lightning rollout profile");
  }
  const config = buildNativeRwkvConfig(p, "preflight");
  if (!["auto-fold", "full", "working-set", "epoch"].includes(config.historyMode)) {
    throw new Error("Unsupported history mode for a seven-tool rollout");
  }
  const env = { ...process.env };
  for (const [key, value] of Object.entries(p)) {
    if (!/^(epoch|autoFold)[A-Z]/.test(key)) continue;
    if (!Number.isSafeInteger(value) || value < 0 || (value === 0 && /BudgetTokens|TargetTokens|HardCapTokens|KeepRecentPairs/.test(key))) {
      throw new Error("Invalid token or pair count in " + key);
    }
    const name = key.replace(/^autoFold/, "autofold").replace(/[A-Z]/g, x => "_" + x).toUpperCase();
    env["RWKV_" + name] = String(value);
  }
  const history = historyCheck(config, env);
  const inactive = inactiveHistorySettings(config.historyMode, env);
  console.log(JSON.stringify({ history, ...(inactive.length ? { inactive } : {}), context: config.contextWindow, maxOutput: config.maxTokens,
    maxThinking: config.maxThinkingTokens }));
  process.exit(0);
}

const src = process.env.RWKV_PI_SOURCE;
const { applyEditsToNormalizedContent } = await import(
  pathToFileURL(resolve(src, "packages/coding-agent/src/core/tools/edit-diff.ts"))
);
const read = name => readFileSync(resolve(process.argv[2], name), "utf8")
  .split("\n").filter(Boolean).map(s => JSON.parse(s));
const tasks = new Map(read("private.jsonl").map(x => [x.id, x]));
const corePath = s => ["core.py", "./core.py", "/workspace/core.py"].includes(s);
function single(msg, name) {
  if (msg?.role !== "assistant" || msg.stopReason !== "toolUse") return;
  const calls = msg.content.filter(x => x.type === "toolCall");
  if (calls.length === 1 && calls[0].name === name && corePath(calls[0].arguments?.path)) return calls[0];
}
function replay(row, task) {
  const { messages: m, piEnv } = row;
  if (!task || !m || !piEnv || m[0]?.role !== "system" || m[1]?.role !== "user") return;
  const user = m[1].content;
  if ((typeof user === "string" ? user : user.map(t => t.text).join("")) !== task.prompt) return;
  const r = single(m[2], "read"), a = single(m[4], "edit");
  if (!r || !a || m[3]?.role !== "toolResult" || !r.id || r.id !== m[3].toolCallId ||
      m[3].isError || m[3].content.map(x => x.text).join("") !== task.broken) return;
  const args = a.arguments;
  if (Object.keys(args).sort().join() !== "edits,path" || !Array.isArray(args.edits) ||
      !args.edits.length || !args.edits.every(e => e && Object.keys(e).sort().join()==="newText,oldText" &&
      typeof e.oldText==="string" && e.oldText.length && typeof e.newText==="string" && e.oldText !== e.newText)) return;
  // The collector closes complete trajectories. The synthetic last answer is discarded before serialization.
  const segments = convertPiMessagesToSegments([...m.slice(0, 5),
    { role: "assistant", content: [{type:"text", text:"OPD_SERIALIZATION_END"}] }], piEnv);
  const current = segments[3]?.text;
  if (!segments[1]?.train || !segments[3]?.train || !current.includes("</think>\n<tool_call>")) return;
  const i = current.lastIndexOf("<tool_call>");
  const reconstructed = segments.slice(0,3).map(s => s.text).join("");
  const prompt = piEnv.decisionPrompt ?? reconstructed;
  if (!prompt.endsWith("Assistant: <think") || !prompt.includes(task.prompt)) return;
  const prefix = prompt + current.slice(0,i);
  if (!prefix.includes(task.broken) || prefix.includes("OPD_SERIALIZATION_END") ||
      current.split("<tool_call>").length !== 2) return;
  const render = edits => "<tool_call>" + JSON.stringify({name:"edit",arguments:{path:args.path,edits}}) + "</tool_call>\n\n";
  const apply = edits => applyEditsToNormalizedContent(task.broken, edits, "core.py").newContent;
  const edits = [{oldText: task.broken, newText: task.reference}];
  if (apply(edits) !== task.reference) throw new Error("reference replay failed");
  let patched = null;
  try { patched = apply(args.edits); } catch { /* Invalid match can still have a valid correction. */ }
  return {prefix, sampled:current.slice(i), corrected:render(edits), patched,
    captured:!!piEnv.decisionPrompt, matchesReplay:prompt===reconstructed};
}
for (const name of ["accepted.jsonl", "failed_traces.jsonl"]) {
  let data;
  try { data = read("rollout/" + name); } catch (e) { if (e.code === "ENOENT") continue; throw e; }
  for (const row of data) {
    const item = replay(row, tasks.get(row.id));
    if (item) console.log(JSON.stringify({ id:row.id, ...item }));
  }
}
