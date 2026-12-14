// Offline reconstruction of student decisions after follow-ups. No commands from traces are run.
// Usage: node scripts/opd_history.mjs traces.jsonl [--include ids] [--exclude ids]...
import { createReadStream, readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import { convertMessages } from "@earendil-works/pi-ai/api/openai-completions";
import { foldAutoFoldRequest } from "../dist/auto-fold.js";
import { countTokensLocal } from "../dist/local-tokenizer.js";
import { collapseBlock, renderPrompt } from "../dist/prompt.js";
import { sanitizeRwkvPayload } from "../dist/transport.js";

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: { exclude: { type: "string", multiple: true }, include: { type: "string" } },
});
if (positionals.length !== 1) throw new Error("Expected a native Pi trajectory JSONL file");
const ids = path => readFileSync(path, "utf8").trim().split(/\s+/);
const deny = new Set((values.exclude ?? []).flatMap(ids));
const allow = values.include ? new Set(ids(values.include)) : undefined;
const modes = {
  legacy: {}, threshold16: { budgetTokens: 16000 },
  prior4: { backboneMaxTokens: 4000 }, prior6: { backboneMaxTokens: 6000 },
  prior6threshold16: { budgetTokens: 16000, backboneMaxTokens: 6000 },
  prior8: { backboneMaxTokens: 8000 },
};
const variants = Object.fromEntries(Object.keys(modes).map(key => [key, {
  masked: 0, archived: 0, firstUserMissing: 0, previousUserMissing: 0,
  tasksMissingFirst: 0, tokens: [], over22k: 0,
}]));
const stats = { trajectories: 0, decisions: 0, malformedLines: 0, skipped: 0, renderErrors: 0, variants };
function text(arr) {
  if (typeof arr === "string") return arr;
  return arr.filter(a => a.type === "text").map(a => a.text ?? "").join("\n");
}

function analyze(row) {
  const headers = row.piEnv;
  if (deny.has(row.id) || (allow && !allow.has(row.id)) || !headers?.systemText ||
      !Array.isArray(headers.openaiTools) || !Array.isArray(row.messages)) {
    stats.skipped++;
    return;
  }
  const system = { role: "system", content: headers.systemText };
  const messages = [];
  const history = [], cache = new Map(), lost = new Set();
  let sampled = false;
  function countTokens(t) {
    if (!cache.has(t)) cache.set(t, countTokensLocal(t));
    return cache.get(t);
  }
  for (const m of row.messages) {
    if (m.role === "system") continue;
    if (m.role === "user") history.push(collapseBlock(text(m.content)));
    if (m.role === "assistant" && history.length > 1 && m._batonActor === "student") {
      let results;
      try {
        // Pi removes aborted/error completions and repairs tool-call pairs.
        // Convert the prefix alone so the sampled action cannot enter its own input.
        const model = { id: m.model, provider: m.provider, api: m.api, input: ["text"] };
        const prefix = convertMessages(model, { messages }, {});
        const input = sanitizeRwkvPayload({ tools: headers.openaiTools, messages: [system, ...prefix] }, "full");
        results = Object.entries(modes).map(([name, opts]) => {
          const fold = foldAutoFoldRequest(input, { ...opts, countTokens });
          const users = fold.request.messages.filter(msg => msg.role === "user").map(msg => collapseBlock(text(msg.content)));
          const present = value => users.some(s => s === value || s.startsWith(value + "\n"));
          const prompt = renderPrompt(fold.request.messages, headers.openaiTools, true, true, "xml");
          return { name, fold, tokens: countTokens(prompt), first: present(history[0]), prev: present(history.at(-2)) };
        });
      } catch {
        stats.renderErrors++;
      }
      if (results) {
        sampled = true;
        stats.decisions++;
        for (const { name, fold, tokens, first, prev } of results) {
          const s = variants[name];
          s.masked += Number(fold.maskedCount > 0);
          s.archived += Number(fold.archivedCount > 0);
          s.firstUserMissing += Number(!first);
          s.previousUserMissing += Number(!prev);
          if (!first) lost.add(name);
          s.tokens.push(tokens);
          s.over22k += Number(tokens > 22000);
        }
      }
    }
    messages.push(m);
  }
  if (sampled) stats.trajectories++;
  for (const name of lost) variants[name].tasksMissingFirst++;
}
if (countTokensLocal("probe") == null) throw new Error("Local RWKV vocabulary unavailable");
for await (const line of createInterface({ input: createReadStream(positionals[0]), crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  let row;
  try { row = JSON.parse(line); } catch { stats.malformedLines++; continue; }
  analyze(row);
}
if (!stats.decisions) throw new Error("No tagged student decisions after user follow-ups");
for (const s of Object.values(variants)) {
  const sorted = s.tokens.sort((a, b) => a - b);
  delete s.tokens;
  for (const q of [50, 90, 99]) s["p" + q] = sorted[Math.floor(sorted.length * q / 100)];
  s.mean = Math.round(sorted.reduce((sum, v) => sum + v, 0) / sorted.length);
}
console.log(JSON.stringify(stats, null, 2));
