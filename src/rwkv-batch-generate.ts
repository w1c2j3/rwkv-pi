import { lstatSync, mkdirSync, readlinkSync, realpathSync, writeFileSync } from "node:fs";
import { dirname, isAbsolute, join, resolve } from "node:path";
import type { RwkvConfig } from "./config.js";

export type BatchOutputFormat = "html" | "markdown" | "code" | "raw";

export interface BatchGenerateItemSpec {
  name?: string;
  path?: string;
  prompt: string;
  systemPrompt?: string;
  format?: BatchOutputFormat;
  maxTokens?: number;
  temperature?: number;
}

export interface BatchGenerateRequest {
  sharedSystemPrompt?: string;
  write?: boolean;
  concurrency?: number;
  timeoutSeconds?: number;
  tasks: BatchGenerateItemSpec[];
}

export interface BatchGenerateItemResult {
  index: number;
  name: string;
  path?: string;
  status: "ok" | "error";
  format: BatchOutputFormat;
  valid: boolean;
  bytes: number;
  lines: number;
  inputTokens: number;
  outputTokens: number;
  elapsedMs: number;
  preview?: string;
  content?: string;
  error?: string;
}

export interface BatchGenerateSummary {
  total: number;
  succeeded: number;
  failed: number;
  writtenFiles: string[];
  totalAddedLines: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  elapsedMs: number;
  aggregateTokPerSec: number;
  items: BatchGenerateItemResult[];
}

const DEFAULT_HTML_SYSTEM = "你是一个精通现代前端设计的 HTML/CSS 工程师。严格只输出完整可直接在浏览器打开的单页 HTML 代码（以 <!DOCTYPE html> 开头，以 </html> 结尾，内联 CSS，无外部依赖），不要解释，不要调用工具。";
const DEFAULT_GENERIC_SYSTEM = "你是高质量专业内容与代码生成助手。直接输出符合要求的最终正文内容，不要多余寒暄，不要调用工具。";
const RAW_OUTPUT_GUARD = "输出约束：直接输出目标文件的真实原始正文（使用真实换行与引号），严禁输出 <tool_call>、JSON 包装、转义的 \\n 或多余解释。";

function extractToolCallWriteContent(raw: string): string | undefined {
  const m = /<tool_call>\s*(\{[\s\S]*?\})\s*<\/tool_call>/i.exec(raw);
  if (m?.[1]) {
    try {
      const parsed = JSON.parse(m[1]);
      const content = parsed?.arguments?.content ?? parsed?.content;
      if (typeof content === "string" && content.trim().length > 0) return content;
    } catch {
      // fall through to partial JSON extraction
    }
  }
  const keyMatch = /"content"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(raw);
  if (keyMatch?.[1]) {
    try {
      const decoded = JSON.parse(`"${keyMatch[1]}"`);
      if (typeof decoded === "string" && decoded.trim().length > 0) return decoded;
    } catch {
      // fall through
    }
  }
  return undefined;
}

function unescapeIfJsonEncoded(text: string): string {
  const realNewlines = (text.match(/\n/g) ?? []).length;
  const escapedNewlines = (text.match(/\\n/g) ?? []).length;
  const escapedQuotes = (text.match(/\\"/g) ?? []).length;
  if (escapedNewlines >= 4 && realNewlines <= Math.max(2, Math.floor(escapedNewlines / 10)) && (escapedQuotes >= 2 || /^<!doctype\s+html>\\n/i.test(text))) {
    try {
      // Try exact JSON string unescape first
      const decoded = JSON.parse(`"${text.replace(/(?<!\\)"/g, '\\"').replace(/\r?\n/g, "\\n")}"`);
      if (typeof decoded === "string" && decoded.includes("\n")) return decoded;
    } catch {
      return text
        .replace(/\\r\\n/g, "\n")
        .replace(/\\n/g, "\n")
        .replace(/\\t/g, "\t")
        .replace(/\\"/g, '"')
        .replace(/\\\\/g, "\\");
    }
  }
  return text;
}

/** Strip RWKV `<think>` artifacts, stray leading `>` from `<think` templates, tool-call JSON wrappers, and optional markdown fences. */
export function cleanGeneratedOutput(raw: string, format: BatchOutputFormat): { text: string; valid: boolean } {
  const extractedFromTool = extractToolCallWriteContent(raw);
  let text = (extractedFromTool ?? raw).replace(/\r\n/g, "\n");
  // Remove complete <think>...</think> blocks
  text = text.replace(/<think>[\s\S]*?<\/think>/gi, "");
  // Remove any dangling closing tag or leading `>` left by `Assistant: <think` chat templates
  text = text.replace(/^\s*(?:<\/think>|think>|>)\s*/i, "");
  text = unescapeIfJsonEncoded(text.trim());

  if (format !== "raw") {
    const fenced = /^```[a-zA-Z0-9_-]*\n([\s\S]*?)\n```\s*$/.exec(text);
    if (fenced?.[1] !== undefined) {
      text = fenced[1].trim();
    } else if (text.startsWith("```")) {
      const firstNl = text.indexOf("\n");
      if (firstNl >= 0) {
        text = text.slice(firstNl + 1);
        const lastFence = text.lastIndexOf("```");
        if (lastFence >= 0) text = text.slice(0, lastFence);
        text = text.trim();
      }
    }
  }

  if (format === "html") {
    const doctypeIdx = text.search(/<!doctype\s+html/i);
    const htmlStartIdx = text.search(/<html[\s>]/i);
    const startIdx = doctypeIdx >= 0 ? doctypeIdx : htmlStartIdx;
    if (startIdx >= 0) {
      text = text.slice(startIdx);
      const htmlEndMatch = /<\/html>/i.exec(text);
      if (htmlEndMatch) {
        text = text.slice(0, htmlEndMatch.index + htmlEndMatch[0].length);
      }
      if (doctypeIdx < 0 && /^<html[\s>]/i.test(text)) {
        text = `<!DOCTYPE html>\n${text}`;
      }
    }
    const valid = /<html[\s>]/i.test(text) && /<\/html>/i.test(text);
    return { text: text.trimEnd() + "\n", valid };
  }

  return { text: text.length > 0 ? text.trimEnd() + "\n" : "", valid: text.trim().length > 0 };
}

/** Resolve a relative path strictly inside `cwd`, refusing traversal or escaping symlinks. */
export function resolveSafeWorkspacePath(cwd: string, relPath: string): { abs: string; rel: string } {
  const cleaned = relPath.trim().replace(/\\/g, "/").replace(/^\.\//, "");
  if (!cleaned || isAbsolute(cleaned) || cleaned.includes("\0")) {
    throw new Error(`Invalid relative workspace path: ${relPath}`);
  }
  const rootAbs = resolve(cwd);
  const rootReal = realpathSync(rootAbs);
  const targetAbs = resolve(rootAbs, cleaned);
  if (targetAbs === rootAbs || !targetAbs.startsWith(rootAbs + "/")) {
    throw new Error(`Refusing to write path outside workspace: ${relPath}`);
  }
  const parts = cleaned.split("/").filter(Boolean);
  let cur = rootAbs;
  for (let i = 0; i < parts.length - 1; i++) {
    cur = join(cur, parts[i]!);
    try {
      const st = lstatSync(cur);
      if (st.isSymbolicLink()) {
        throw new Error(`Refusing to traverse symlinked directory: ${relPath}`);
      }
      const real = realpathSync(cur);
      if (real !== rootReal && !real.startsWith(rootReal + "/")) {
        throw new Error(`Refusing to write through escaping ancestor: ${relPath}`);
      }
    } catch (e: any) {
      if (e?.code === "ENOENT") break;
      throw e;
    }
  }
  try {
    const st = lstatSync(targetAbs);
    if (st.isSymbolicLink()) {
      const resolvedLink = resolve(dirname(targetAbs), readlinkSync(targetAbs));
      if (resolvedLink !== rootReal && !resolvedLink.startsWith(rootReal + "/")) {
        throw new Error(`Refusing to overwrite symlink escaping workspace: ${relPath}`);
      }
    }
  } catch (e: any) {
    if (e?.code !== "ENOENT") throw e;
  }
  return { abs: targetAbs, rel: cleaned };
}

function inferFormat(spec: BatchGenerateItemSpec): BatchOutputFormat {
  if (spec.format) return spec.format;
  const p = (spec.path ?? "").toLowerCase();
  if (p.endsWith(".html") || p.endsWith(".htm")) return "html";
  if (p.endsWith(".md") || p.endsWith(".markdown")) return "markdown";
  if (/\.(ts|tsx|js|jsx|mjs|cjs|py|css|json|sh|sql|go|rs|java|cpp|c|h)$/.test(p)) return "code";
  return "raw";
}

function buildSystemPrompt(shared: string | undefined, perTask: string | undefined, format: BatchOutputFormat): string {
  const parts: string[] = [];
  if (shared?.trim()) parts.push(shared.trim());
  if (perTask?.trim()) parts.push(perTask.trim());
  if (parts.length === 0) {
    parts.push(format === "html" ? DEFAULT_HTML_SYSTEM : DEFAULT_GENERIC_SYSTEM);
  }
  parts.push(RAW_OUTPUT_GUARD);
  return parts.join("\n\n");
}

export async function runRwkvBatchGenerate(
  cwd: string,
  config: RwkvConfig,
  request: BatchGenerateRequest,
  opts?: {
    fetcher?: typeof fetch;
    signal?: AbortSignal;
    onItemComplete?: (item: BatchGenerateItemResult, doneCount: number, total: number) => void;
    maxConcurrency?: number;
  },
): Promise<BatchGenerateSummary> {
  const tasks = request.tasks;
  if (!Array.isArray(tasks) || tasks.length === 0) {
    throw new Error("rwkv_batch_generate requires at least 1 task.");
  }
  if (tasks.length > 64) {
    throw new Error("rwkv_batch_generate supports at most 64 tasks per batch.");
  }

  const shouldWrite = request.write !== false;
  const seenPaths = new Set<string>();
  const resolvedPaths: Array<{ abs: string; rel: string } | undefined> = tasks.map((t, idx) => {
    if (!t.prompt?.trim()) throw new Error(`Task #${idx + 1} has an empty prompt.`);
    if (!shouldWrite) return t.path ? resolveSafeWorkspacePath(cwd, t.path) : undefined;
    if (!t.path?.trim()) throw new Error(`Task #${idx + 1} (${t.name || "unnamed"}) requires a relative output path when write=true.`);
    const rp = resolveSafeWorkspacePath(cwd, t.path);
    if (seenPaths.has(rp.rel)) throw new Error(`Duplicate output path in batch: ${rp.rel}`);
    seenPaths.add(rp.rel);
    return rp;
  });

  const fetcher = opts?.fetcher ?? fetch;
  const maxConc = Math.max(1, Math.min(64, opts?.maxConcurrency ?? 16));
  const concurrency = Math.max(1, Math.min(tasks.length, request.concurrency ?? maxConc, maxConc));
  const timeoutMs = Math.max(10_000, Math.min(600_000, (request.timeoutSeconds ?? 240) * 1000));
  const endpoint = `${config.baseUrl.replace(/\/+$/, "")}/chat/completions`;
  const startedAll = Date.now();

  const results: BatchGenerateItemResult[] = new Array(tasks.length);
  let nextIndex = 0;
  let doneCount = 0;

  async function runOne(idx: number): Promise<void> {
    const spec = tasks[idx]!;
    const target = resolvedPaths[idx];
    const name = spec.name?.trim() || target?.rel || `item-${idx + 1}`;
    const format = inferFormat(spec);
    const system = buildSystemPrompt(request.sharedSystemPrompt, spec.systemPrompt, format);
    const maxTokens = Math.min(spec.maxTokens ?? 4096, Math.max(256, config.maxTokens));
    const temperature = spec.temperature ?? 0.4;
    const t0 = Date.now();

    try {
      const reqSignal = opts?.signal
        ? AbortSignal.any([opts.signal, AbortSignal.timeout(timeoutMs)])
        : AbortSignal.timeout(timeoutMs);

      const response = await fetcher(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${config.apiKey}`,
        },
        body: JSON.stringify({
          model: config.modelId,
          messages: [
            { role: "system", content: system },
            { role: "user", content: spec.prompt },
          ],
          temperature,
          max_tokens: maxTokens,
          stream: false,
        }),
        signal: reqSignal,
      });

      if (!response.ok) {
        const errBody = await response.text().catch(() => "");
        throw new Error(`HTTP ${response.status}: ${errBody.slice(0, 300)}`);
      }
      const data: any = await response.json();
      const rawContent = String(data?.choices?.[0]?.message?.content ?? "");
      const usage = data?.usage ?? {};
      const inputTokens = Number.isFinite(usage.prompt_tokens) ? Number(usage.prompt_tokens) : 0;
      const outputTokens = Number.isFinite(usage.completion_tokens) ? Number(usage.completion_tokens) : 0;
      const { text, valid } = cleanGeneratedOutput(rawContent, format);
      const bytes = Buffer.byteLength(text, "utf8");
      const lines = text ? text.split("\n").length - (text.endsWith("\n") ? 1 : 0) : 0;

      if (shouldWrite && target) {
        if (!text.trim()) throw new Error("RWKV returned empty output; file not written.");
        mkdirSync(dirname(target.abs), { recursive: true });
        writeFileSync(target.abs, text, "utf8");
      }

      results[idx] = {
        index: idx,
        name,
        ...(target ? { path: target.rel } : {}),
        status: "ok",
        format,
        valid,
        bytes,
        lines,
        inputTokens,
        outputTokens,
        elapsedMs: Date.now() - t0,
        preview: text.slice(0, 160).replace(/\n/g, " "),
        ...(!shouldWrite ? { content: text.length > 8000 ? `${text.slice(0, 8000)}\n…(truncated)` : text } : {}),
      };
    } catch (err) {
      results[idx] = {
        index: idx,
        name,
        ...(target ? { path: target.rel } : {}),
        status: "error",
        format,
        valid: false,
        bytes: 0,
        lines: 0,
        inputTokens: 0,
        outputTokens: 0,
        elapsedMs: Date.now() - t0,
        error: err instanceof Error ? err.message : String(err),
      };
    }
    doneCount++;
    opts?.onItemComplete?.(results[idx]!, doneCount, tasks.length);
  }

  await Promise.all(
    Array.from({ length: concurrency }, async () => {
      while (true) {
        const idx = nextIndex++;
        if (idx >= tasks.length) break;
        if (opts?.signal?.aborted) {
          const spec = tasks[idx]!;
          const target = resolvedPaths[idx];
          results[idx] = {
            index: idx,
            name: spec.name?.trim() || target?.rel || `item-${idx + 1}`,
            ...(target ? { path: target.rel } : {}),
            status: "error",
            format: inferFormat(spec),
            valid: false,
            bytes: 0,
            lines: 0,
            inputTokens: 0,
            outputTokens: 0,
            elapsedMs: 0,
            error: "Aborted.",
          };
          doneCount++;
          continue;
        }
        await runOne(idx);
      }
    }),
  );

  const elapsedMs = Math.max(1, Date.now() - startedAll);
  const succeeded = results.filter((r) => r.status === "ok").length;
  const failed = results.length - succeeded;
  const writtenFiles = shouldWrite ? results.filter((r) => r.status === "ok" && r.path).map((r) => r.path!) : [];
  const totalAddedLines = shouldWrite ? results.reduce((acc, r) => acc + (r.status === "ok" ? r.lines : 0), 0) : 0;
  const totalInputTokens = results.reduce((acc, r) => acc + r.inputTokens, 0);
  const totalOutputTokens = results.reduce((acc, r) => acc + r.outputTokens, 0);

  return {
    total: results.length,
    succeeded,
    failed,
    writtenFiles,
    totalAddedLines,
    totalInputTokens,
    totalOutputTokens,
    elapsedMs,
    aggregateTokPerSec: Number((totalOutputTokens / (elapsedMs / 1000)).toFixed(1)),
    items: results,
  };
}
