/**
 * Exact RWKV-token tool-result budget & spill wrapper for Pi tools.
 *
 * RWKV-7 compresses each tool observation into a fixed-size linear state and cannot attend back
 * to tokens buried inside a 10k-token log or file dump. Bounding every tool result once—before
 * it enters Pi's message history—keeps the model inside its ~3000-token inline reading sweet spot:
 *   - `read`: trimmed cleanly at a line boundary with an `offset=N` continuation footer (file is
 *     already on disk, so no spill file is created).
 *   - `bash` / `grep` / `find` / `ls` / other tools: head + tail kept within the exact RWKV token
 *     budget, with the full output optionally spilled to disk so the model can `grep`/`read` it.
 */
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { countTokensLocal } from "./local-tokenizer.js";
import { estimateRwkvTokens } from "./worklist.js";

export const DEFAULT_RESULT_TOKEN_BUDGET = 3000;

const GAP = "\n\n[...]\n\n";

export interface ResultBudgetOptions {
  /** Exact RWKV token budget per tool result (<= 0 disables). */
  readonly budgetTokens?: number;
  readonly vocabPath?: string;
  /** Optional host directory where oversized non-read tool outputs are spilled. */
  readonly spillHostDir?: string;
  /** Optional path prefix visible to the agent for spilled files (e.g. `/tmp/dsh-spill`). */
  readonly spillDisplayDir?: string;
  /** Optional shared counter/allocator for spill filenames. */
  readonly saveSpill?: (toolName: string, content: string) => string | undefined;
}

function measureTokens(text: string, vocabPath?: string): number {
  return countTokensLocal(text, vocabPath) ?? estimateRwkvTokens(text);
}

/** Binary-search the longest prefix (or suffix) of `text` whose token count fits `budget`. */
function fitSlice(text: string, budget: number, fromEnd: boolean, vocabPath?: string): string {
  if (budget <= 0 || !text) return "";
  const chars = Array.from(text);
  const take = (n: number) => (fromEnd ? chars.slice(chars.length - n).join("") : chars.slice(0, n).join(""));
  let lo = 0;
  let hi = chars.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (measureTokens(take(mid), vocabPath) <= budget) lo = mid;
    else hi = mid - 1;
  }
  return take(lo);
}

/** Cap a `read` tool result cleanly at a line boundary so it fits `budgetTokens`. */
export function capReadOutput(
  text: string,
  budgetTokens: number,
  startLine = 1,
  vocabPath?: string,
): string | undefined {
  if (budgetTokens <= 0 || measureTokens(text, vocabPath) <= budgetTokens) return undefined;
  const lines = text.split("\n");
  if (lines.length <= 1) {
    const kept = fitSlice(text, Math.max(64, budgetTokens - 40), false, vocabPath);
    const omitted = Buffer.byteLength(text.slice(kept.length), "utf8");
    return `${kept}\n\n[Output truncated (${omitted} bytes omitted to fit ${budgetTokens}-token window). Use bash or read with offset/limit to inspect specific ranges.]`;
  }
  const render = (count: number) => {
    const first = Math.max(1, startLine);
    const last = first + count - 1;
    const footer = `\n\n[Showing lines ${first}-${last} (capped to ${budgetTokens} tokens). Use read with offset=${last + 1} to continue.]`;
    return `${lines.slice(0, count).join("\n")}${footer}`;
  };
  if (measureTokens(render(1), vocabPath) > budgetTokens) {
    const kept = fitSlice(text, Math.max(64, budgetTokens - 40), false, vocabPath);
    const omitted = Buffer.byteLength(text.slice(kept.length), "utf8");
    return `${kept}\n\n[Output truncated (${omitted} bytes omitted to fit ${budgetTokens}-token window). Use bash or read with offset/limit to inspect specific ranges.]`;
  }
  let lo = 1;
  let hi = lines.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (measureTokens(render(mid), vocabPath) <= budgetTokens) lo = mid;
    else hi = mid - 1;
  }
  return render(lo);
}

/** Bound a non-read tool output to `budgetTokens` using head + tail + optional spill notice. */
export function boundToolOutput(
  text: string,
  budgetTokens: number,
  locator?: string,
  vocabPath?: string,
): string {
  if (budgetTokens <= 0 || measureTokens(text, vocabPath) <= budgetTokens) return text;
  const totalBytes = Buffer.byteLength(text, "utf8");
  const makeNotice = (omittedBytes: number) => (locator
    ? `(Omitted ${omittedBytes} bytes. Full output saved at: ${locator}. Use grep or read with offset/limit to inspect specific lines.)`
    : `(Omitted ${omittedBytes} bytes to fit the ${budgetTokens}-token inline window. Narrow the command or filter output.)`);
  const reserved = measureTokens(`${GAP}\n\n${makeNotice(totalBytes)}`, vocabPath);
  const room = Math.max(0, budgetTokens - reserved);
  const head = fitSlice(text, Math.ceil(room / 2), false, vocabPath);
  const rest = text.slice(head.length);
  const tail = fitSlice(rest, Math.floor(room / 2), true, vocabPath);
  const omitted = Buffer.byteLength(rest.slice(0, rest.length - tail.length), "utf8");
  const notice = makeNotice(omitted);
  let tailCur = tail;
  let bounded = head.length + tailCur.length === 0
    ? notice
    : `${head}${GAP}${tailCur}\n\n${notice}`;
  while (measureTokens(bounded, vocabPath) > budgetTokens && tailCur.includes("\n")) {
    tailCur = tailCur.slice(tailCur.indexOf("\n") + 1);
    bounded = `${head}${GAP}${tailCur}\n\n${notice}`;
  }
  return bounded;
}

const SKIP_BUDGET_TOOLS = new Set(["edit", "write", "web_search", "web_fetch", "todo_plan", "todo_update"]);

let globalSpillSeq = 0;

function defaultSaveSpill(
  toolName: string,
  content: string,
  spillHostDir?: string,
  spillDisplayDir?: string,
): string | undefined {
  if (!spillHostDir) return undefined;
  try {
    const safeName = toolName.replace(/[^a-zA-Z0-9_-]/g, "_") || "tool";
    const file = `${safeName}-${++globalSpillSeq}.txt`;
    writeFileSync(join(spillHostDir, file), content, "utf8");
    return spillDisplayDir ? `${spillDisplayDir.replace(/\/+$/, "")}/${file}` : join(spillHostDir, file);
  } catch {
    return undefined;
  }
}

/** Readable filename slug from a web_fetch URL (e.g. "https://peps.python.org/pep-0634/" -> "pep-0634.txt"). */
export function webFetchSuggestedName(url: string | undefined): string {
  if (typeof url !== "string" || url.trim() === "") return "web_fetch.txt";
  try {
    const parsed = new URL(url.trim());
    const segs = parsed.pathname.split("/").filter(Boolean);
    const raw = segs.length >= 2 && /^(?:index|readme|blob|raw|docs?)$/i.test(segs.at(-1)!)
      ? `${segs.at(-2)}-${segs.at(-1)}`
      : (segs.at(-1) ?? parsed.hostname);
    const clean = decodeURIComponent(raw)
      .replace(/[^a-zA-Z0-9._-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48);
    if (!clean) return "web_fetch.txt";
    return clean.endsWith(".txt") ? clean : `${clean}.txt`;
  } catch {
    return "web_fetch.txt";
  }
}

/** Wrap a Pi tool definition so oversized text results are bounded once before entering history. */
export function withResultBudget<T extends ToolDefinition<any, any, any>>(
  definition: T,
  options: ResultBudgetOptions = {},
): T {
  const budgetTokens = options.budgetTokens ?? DEFAULT_RESULT_TOKEN_BUDGET;
  if (budgetTokens <= 0 || SKIP_BUDGET_TOOLS.has(definition.name)) return definition;
  const origExecute = definition.execute.bind(definition);
  return {
    ...definition,
    async execute(toolCallId: string, params: any, signal?: AbortSignal, onUpdate?: any, ctx?: any) {
      const result = await origExecute(toolCallId, params, signal, onUpdate, ctx);
      if (!result || !Array.isArray(result.content)) return result;
      if (!result.content.every((b: any) => b && b.type === "text" && typeof b.text === "string")) return result;
      const text = result.content.map((b: any) => b.text).join("\n");
      if (!text || measureTokens(text, options.vocabPath) <= budgetTokens) return result;
      if (definition.name === "read") {
        const startLine = typeof params?.offset === "number" && Number.isFinite(params.offset) && params.offset >= 1
          ? Math.floor(params.offset)
          : 1;
        // Preserve leading path-repair notice without shifting file line numbers by +1.
        const repairMatch = /^(\[[^\n]+ does not exist; used [^\n]+ instead\.\]\n)/.exec(text);
        if (repairMatch) {
          const prefix = repairMatch[1]!;
          const bodyBudget = Math.max(64, budgetTokens - measureTokens(prefix, options.vocabPath));
          const cappedBody = capReadOutput(text.slice(prefix.length), bodyBudget, startLine, options.vocabPath);
          if (cappedBody === undefined) return result;
          return { ...result, content: [{ type: "text", text: prefix + cappedBody }] };
        }
        const capped = capReadOutput(text, budgetTokens, startLine, options.vocabPath);
        if (capped === undefined) return result;
        return { ...result, content: [{ type: "text", text: capped }] };
      }
      const locator = options.saveSpill
        ? options.saveSpill(definition.name, text)
        : defaultSaveSpill(definition.name, text, options.spillHostDir, options.spillDisplayDir);
      const bounded = boundToolOutput(text, budgetTokens, locator, options.vocabPath);
      return { ...result, content: [{ type: "text", text: bounded }] };
    },
  };
}
