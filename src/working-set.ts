/**
 * 2-Layer Pure-Rule Working-Set Context Compression (`RWKV_HISTORY_MODE=working-set`).
 *
 * Clean two-layer architecture aligned with RWKV-7's 4k-8k linear-state fidelity sweet spot and
 * `src/tolerant-tools.ts` / `src/epoch.ts` invariants:
 *   1. Layer 1 — Pure-Rule Key-Value Table (`KvEntry` + `PagedDocumentStore`):
 *      - Long documents (pasted materials, prior turns, oversized tool outputs) are stored as
 *        1-based numbered lines and partitioned into natural Line Pages (~1300 chars, aligned on
 *        headings/paragraphs/sentences — never cut mid-sentence or mid-line).
 *      - Deterministic rule-based KV entries extract heading, line address, and key entities/clauses (~2 ms).
 *   2. Layer 2 — Fixed Sliding Window + Neutral Numbered Page-In:
 *      - Pure reading / multi-turn Q&A: renders a bounded `[KV Memory Table]` prefix + neutral
 *        `=== <docLabel> (lines X-Y of Z) ===` numbered windows paged in via BM25 over raw pages
 *        and KV entries (±1 neighbor merge + 2-hop entity links) inside `sandwich` goal framing.
 *      - Active coding / tool turns: preserves `epoch.ts`'s 12k `[State Ledger]`, frozen prefix,
 *        and pinned numbered `read`, while upgrading oversized non-numbered tool outputs cleanly.
 */
import { foldEpochRequest } from "./epoch.js";
import { object } from "./tasks.js";
import { estimateRwkvTokens } from "./worklist.js";

function isNumberedFileOutput(text: string): boolean {
  const firstLine = text.split("\n", 1)[0] ?? "";
  return /^===\s+.+?\s+\((?:lines\s+\d+-\d+\s+of\s+\d+|empty file,\s+0 lines)\)\s+===$/.test(firstLine)
    || /^\[File:\s+.+?\s+\(\d+\s+lines?\s+total\)\]$/.test(firstLine);
}

function renderNumberedWindow(
  displayPath: string,
  lines: readonly string[],
  startLine: number,
  endLine: number,
): { text: string } {
  const total = lines.length;
  if (total === 0) return { text: `=== ${displayPath} (empty file, 0 lines) ===` };
  const s = Math.max(1, Math.min(startLine, total));
  const e = Math.max(s, Math.min(endLine, total));
  const body = lines.slice(s - 1, e).map((l, idx) => `${s + idx}: ${l}`).join("\n");
  return { text: `=== ${displayPath} (lines ${s}-${e} of ${total}) ===\n${body}` };
}

export const DEFAULT_WORKING_SET_BUDGET_TOKENS = 3000;
export const DEFAULT_WORKING_SET_TOOL_BUDGET_TOKENS = 12000;
export const DEFAULT_WORKING_SET_DOC_CHARS = 3200;
export const DEFAULT_WORKING_SET_EXTERNALIZE_TOKENS = 1200;
export const DEFAULT_WORKING_SET_KEEP_RECENT_PAIRS = 2;
export const DEFAULT_WORKING_SET_MAX_RESULT_TOKENS = 2400;

const DEFAULT_PAGE_TARGET_CHARS = 1300;
const MAX_KV_TABLE_ENTRIES = 28;
const MAX_KV_TABLE_TOKENS = 1800;

type OpenAIMessage = Record<string, any>;

export interface KvEntry {
  readonly key: string;
  readonly docLabel: string;
  readonly startLine: number;
  readonly endLine: number;
  readonly value: string;
}

export interface FoldWorkingSetOptions {
  readonly budgetTokens?: number;
  readonly toolBudgetTokens?: number;
  readonly docChars?: number;
  readonly externalizeTokens?: number;
  readonly keepRecentPairs?: number;
  readonly maxResultTokens?: number;
  readonly countTokens?: (text: string) => number;
}

export interface FoldWorkingSetResult {
  readonly request: Record<string, unknown>;
  readonly promptTokens: number;
  readonly folded: boolean;
  readonly indexedDocs: number;
  readonly retrievedBlocks: number;
}

interface LinePage {
  readonly docLabel: string;
  readonly totalLines: number;
  readonly startLine: number; // 1-based inclusive
  readonly endLine: number;   // 1-based inclusive
  readonly heading: string;
  readonly text: string;      // raw lines joined by \n
  readonly tf: Map<string, number>;
  readonly len: number;
  readonly kv: KvEntry;
}

interface StoredDocument {
  readonly docLabel: string;
  readonly lines: string[];
}

function messageText(content: unknown): string {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => (object(part) && typeof part.text === "string" ? part.text : ""))
      .filter(Boolean)
      .join("\n");
  }
  return "";
}

const COMMON_ASCII_STOPWORDS = new Set([
  "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
  "not", "but", "you", "your", "can", "will", "into", "out", "all", "one", "two", "use", "using",
  "return", "const", "let", "var", "function", "import", "export", "class", "true", "false", "null",
]);

function estimateMessageTokens(msg: OpenAIMessage, count: (s: string) => number): number {
  let text = messageText(msg.content);
  const reasoning = messageText(msg.reasoning_content ?? msg.reasoning);
  if (reasoning) text += "\n" + reasoning;
  if (Array.isArray(msg.tool_calls)) text += "\n" + JSON.stringify(msg.tool_calls);
  return count(text) + 12;
}

/** Mix of alphanumeric identifiers and Chinese 2/3-grams for fast zero-dependency BM25. */
export function tokenizeForSearch(text: string): string[] {
  const out: string[] = [];
  for (const m of text.toLowerCase().matchAll(/[a-z0-9_]{2,}/g)) out.push(m[0]);
  for (const m of text.matchAll(/[\u4e00-\u9fff]+/g)) {
    const seg = m[0];
    if (seg.length === 1) {
      out.push(seg);
    } else {
      for (let i = 0; i < seg.length - 1; i++) out.push(seg.slice(i, i + 2));
      for (let i = 0; i < seg.length - 2; i++) out.push(seg.slice(i, i + 3));
    }
  }
  return out;
}

function splitLongLineForPaging(line: string, maxChars: number): string[] {
  if (line.length <= maxChars) return [line];
  const sentences = line.match(/[^。！？.!?\n]+[。！？.!?\n]?/g) ?? [line];
  const parts: string[] = [];
  let cur = "";
  for (const s of sentences) {
    if (cur && cur.length + s.length > maxChars) {
      parts.push(cur.trim());
      cur = "";
    }
    if (s.length > maxChars) {
      for (let i = 0; i < s.length; i += maxChars) parts.push(s.slice(i, i + maxChars));
    } else {
      cur += s;
    }
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

function buildRuleKvValue(text: string, heading: string): string {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  const first = lines.find((l) => !/^#{1,4}\s+/.test(l)) ?? heading;
  const snippet = first.length > 90 ? `${first.slice(0, 87)}...` : first;
  const special = [
    ...new Set([
      ...text.matchAll(/《[^》]{2,18}》|[甲乙丙丁戊己庚辛]\d{3}|[A-Za-z]+-\d{2,}|\d{3,}[万千百亿元个月年]/g),
    ].map((m) => m[0])),
  ].slice(0, 5);
  return special.length > 0 && !special.every((s) => snippet.includes(s))
    ? `${snippet} [${special.join(", ")}]`
    : snippet;
}

/** Partition a raw document into natural Line Pages and build rule-based KV entries (~2 ms). */
export function buildRuleKvEntries(
  docLabel: string,
  rawText: string,
  targetChars = DEFAULT_PAGE_TARGET_CHARS,
): { lines: string[]; pages: LinePage[] } {
  const expandedLines: string[] = [];
  for (const rawLine of rawText.split(/\r?\n/)) {
    if (rawLine.length > Math.max(targetChars, 900)) {
      expandedLines.push(...splitLongLineForPaging(rawLine, Math.max(Math.floor(targetChars * 0.7), 650)));
    } else {
      expandedLines.push(rawLine);
    }
  }
  const totalLines = expandedLines.length;
  if (totalLines === 0) return { lines: [], pages: [] };

  const lineHeadings: string[] = new Array(totalLines);
  let curHeading = "正文";
  for (let i = 0; i < totalLines; i++) {
    const trimmed = expandedLines[i]!.trim();
    const md = /^#{1,4}\s+(.+)$/.exec(trimmed);
    if (md) curHeading = md[1]!.trim().slice(0, 64);
    lineHeadings[i] = curHeading;
  }

  const pages: LinePage[] = [];
  let i = 0;
  while (i < totalLines) {
    while (i < totalLines && expandedLines[i]!.trim() === "") i++;
    if (i >= totalLines) break;
    const startIdx = i;
    const heading = lineHeadings[i]!;
    let chars = 0;
    let lastNonEmpty = i;
    while (i < totalLines) {
      const line = expandedLines[i]!;
      const nextH = lineHeadings[i]!;
      if (i > startIdx && nextH !== heading) break;
      if (i > startIdx && chars + line.length + 1 > targetChars) break;
      chars += line.length + 1;
      if (line.trim() !== "") lastNonEmpty = i;
      i++;
    }
    const endIdx = lastNonEmpty;
    const pageText = expandedLines.slice(startIdx, endIdx + 1).join("\n");
    const startLine = startIdx + 1;
    const endLine = endIdx + 1;
    const key = heading !== "正文"
      ? heading
      : (expandedLines[startIdx]!.trim().slice(0, 32) || `${docLabel}:L${startLine}`);
    const value = buildRuleKvValue(pageText, heading);
    const toks = tokenizeForSearch(`${key}\n${pageText}`);
    const tf = new Map<string, number>();
    for (const t of toks) tf.set(t, (tf.get(t) ?? 0) + 1);
    pages.push({
      docLabel,
      totalLines,
      startLine,
      endLine,
      heading,
      text: pageText,
      tf,
      len: Math.max(1, toks.length),
      kv: { key, docLabel, startLine, endLine, value },
    });
  }
  return { lines: expandedLines, pages };
}

export class PagedDocumentStore {
  readonly docs = new Map<string, StoredDocument>();
  readonly pages: LinePage[] = [];
  private readonly df = new Map<string, number>();
  private avgdl = 1;

  addDocument(docLabel: string, rawText: string, targetChars = DEFAULT_PAGE_TARGET_CHARS): LinePage[] {
    const { lines, pages } = buildRuleKvEntries(docLabel, rawText, targetChars);
    if (pages.length === 0) return [];
    this.docs.set(docLabel, { docLabel, lines });
    for (const p of pages) {
      for (const k of p.tf.keys()) this.df.set(k, (this.df.get(k) ?? 0) + 1);
      this.pages.push(p);
    }
    const totalLen = this.pages.reduce((s, p) => s + p.len, 0);
    this.avgdl = totalLen / Math.max(1, this.pages.length);
    return pages;
  }

  private scoreQuery(query: string): { idx: number; score: number }[] {
    const qtoks = new Set(tokenizeForSearch(query));
    // Only boost rare exact entities (codes/identifiers/quoted titles), never common ASCII stopwords like "the"/"for"/"return".
    const exactTerms = [...query.matchAll(/[A-Za-z0-9_./-]{3,}|《[^》]{2,18}》/g)]
      .map((m) => m[0])
      .filter((t) => !COMMON_ASCII_STOPWORDS.has(t.toLowerCase()) && (/[_\d./《-]/.test(t) || t.length >= 6));
    const n = this.pages.length;
    const out: { idx: number; score: number }[] = [];
    for (let idx = 0; idx < n; idx++) {
      const p = this.pages[idx]!;
      let s = 0;
      for (const qt of qtoks) {
        const f = p.tf.get(qt);
        if (!f) continue;
        const df = this.df.get(qt) ?? 1;
        const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
        s += idf * (f * 2.2) / (f + 1.2 * (1 - 0.75 + 0.75 * p.len / this.avgdl));
      }
      for (const et of exactTerms) {
        if (p.text.includes(et) || p.kv.value.includes(et)) s += 15;
      }
      if (s > 0) out.push({ idx, score: s });
    }
    out.sort((a, b) => b.score - a.score);
    return out;
  }

  renderKvTable(query: string, count: (s: string) => number, maxEntries = MAX_KV_TABLE_ENTRIES, maxTokens = MAX_KV_TABLE_TOKENS): string {
    if (this.pages.length === 0) return "";
    let selectedIdxs: number[];
    if (this.pages.length <= maxEntries) {
      selectedIdxs = this.pages.map((_, i) => i);
    } else {
      const picked = new Set<number>();
      for (const hit of this.scoreQuery(query).slice(0, Math.min(20, Math.max(0, maxEntries)))) picked.add(hit.idx);
      const remaining = maxEntries - picked.size;
      if (remaining > 0) {
        for (let k = 0; k < remaining; k++) {
          const sampleIdx = Math.min(this.pages.length - 1, Math.floor((k * this.pages.length) / remaining));
          picked.add(sampleIdx);
        }
      }
      selectedIdxs = [...picked].sort((a, b) => a - b);
    }

    const lines: string[] = ["[KV Memory Table (Key | Address | Fact):"];
    let tok = count(lines[0]!) + 4;
    let omitted = this.pages.length - selectedIdxs.length;
    for (let k = 0; k < selectedIdxs.length; k++) {
      const kv = this.pages[selectedIdxs[k]!]!.kv;
      const row = `- ${kv.key} | ${kv.docLabel} L${kv.startLine}-${kv.endLine} | ${kv.value}`;
      const rowTok = count(row) + 1;
      if (k > 2 && tok + rowTok > maxTokens) {
        omitted += selectedIdxs.length - k;
        break;
      }
      lines.push(row);
      tok += rowTok;
    }
    if (omitted > 0) lines.push(`- (+${omitted} more pages indexed in external store)`);
    lines[lines.length - 1] = `${lines[lines.length - 1]!}]`;
    return lines.join("\n");
  }

  /** Page-in the highest-scoring contiguous spans using neutral `=== <docLabel> (lines X-Y of Z) ===` format. */
  retrieve(query: string, maxChars = DEFAULT_WORKING_SET_DOC_CHARS): { text: string; blocks: number } {
    if (this.pages.length === 0) return { text: "", blocks: 0 };
    const scored = this.scoreQuery(query);
    const selected = new Set<number>();

    const topHits = scored.slice(0, 4);
    for (let rank = 0; rank < topHits.length; rank++) {
      const idx = topHits[rank]!.idx;
      selected.add(idx);
      if (rank < 2) {
        if (idx > 0 && this.pages[idx - 1]!.docLabel === this.pages[idx]!.docLabel) selected.add(idx - 1);
        if (idx + 1 < this.pages.length && this.pages[idx + 1]!.docLabel === this.pages[idx]!.docLabel) selected.add(idx + 1);
      }
    }

    if (topHits.length > 0) {
      const topPage = this.pages[topHits[0]!.idx]!;
      const hopSource = `${topPage.text}\n${topPage.kv.value}`;
      const hopTerms = [
        ...[...hopSource.matchAll(/(?:工匠|工程师|由|参见|见)([\u4e00-\u9fff]{2,4})/g)].map((m) => m[1]!),
        ...[...hopSource.matchAll(/\b[A-Za-z_][A-Za-z0-9_]{4,}\b/g)].map((m) => m[0]).slice(0, 4),
      ];
      if (hopTerms.length > 0) {
        for (const h of this.scoreQuery(`${hopTerms.join(" ")} ${query}`).slice(0, 2)) {
          selected.add(h.idx);
        }
      }
    }

    if (selected.size === 0) selected.add(0);

    const scoreMap = new Map(scored.map((x) => [x.idx, x.score]));
    const top1Idx = topHits[0]?.idx ?? -1;
    const ordered = [...selected].sort((a, b) => {
      const bonusA = Math.abs(a - top1Idx) <= 1 ? 5 : 0;
      const bonusB = Math.abs(b - top1Idx) <= 1 ? 5 : 0;
      return (scoreMap.get(b) ?? 0) + bonusB - ((scoreMap.get(a) ?? 0) + bonusA);
    });

    const kept: number[] = [];
    let total = 0;
    for (const idx of ordered) {
      const len = this.pages[idx]!.text.length;
      if (kept.length > 0 && total + len > maxChars) continue;
      kept.push(idx);
      total += len;
    }
    kept.sort((a, b) => a - b);

    const merged: { docLabel: string; startLine: number; endLine: number; endIdx: number }[] = [];
    for (const idx of kept) {
      const p = this.pages[idx]!;
      const prev = merged.at(-1);
      if (prev && prev.endIdx + 1 === idx && prev.docLabel === p.docLabel && p.startLine <= prev.endLine + 3) {
        prev.endIdx = idx;
        prev.endLine = p.endLine;
      } else {
        merged.push({ docLabel: p.docLabel, startLine: p.startLine, endLine: p.endLine, endIdx: idx });
      }
    }

    const blocks = merged.map((b) => {
      const doc = this.docs.get(b.docLabel)!;
      // Suppress `call read with offset=...` hints for virtual `doc://` / non-file outputs.
      const rendered = renderNumberedWindow(b.docLabel, doc.lines, b.startLine, b.endLine).text;
      return rendered.replace(/\n\(\d+ lines? below; call read with offset=\d+ to continue\)$/m, "");
    });
    return { text: blocks.join("\n\n"), blocks: blocks.length };
  }
}

/** Backwards-compatible wrapper over `PagedDocumentStore`. */
export class StructuredDocumentIndex {
  readonly store = new PagedDocumentStore();

  addDocument(docLabel: string, rawText: string, targetChars = 500): void {
    this.store.addDocument(docLabel, rawText, targetChars);
  }

  outlineText(maxEntries = 16): string {
    return this.store.renderKvTable("", estimateRwkvTokens, maxEntries);
  }

  retrieve(query: string, maxChars = DEFAULT_WORKING_SET_DOC_CHARS): { text: string; blocks: number } {
    return this.store.retrieve(query, maxChars);
  }
}

function extractCurrentQuery(activeUserText: string): string {
  const qMatch = /(?:问题|Question)[：:]\s*([^\n]+(?:\n[^\n]+)?)\s*$/i.exec(activeUserText.trim());
  if (qMatch) return qMatch[1]!.trim();
  const lines = activeUserText.trim().split(/\r?\n/).filter((l) => l.trim());
  if (activeUserText.length > 1500 && lines.length > 2) {
    return `${lines[0]!.slice(0, 120)} ${lines.slice(-2).join(" ").slice(0, 240)}`;
  }
  return activeUserText.trim().slice(0, 400);
}

/**
 * Structure-aware slimming for oversized non-numbered tool outputs (`bash` / `cat` / `web_fetch`),
 * replacing blind 75%/25% mid-cutting with query-relevant contiguous numbered lines + tail.
 */
function smartSlimToolMessage(
  msg: OpenAIMessage,
  query: string,
  maxResultTokens: number,
  count: (s: string) => number,
): OpenAIMessage {
  if (msg.role !== "tool" || maxResultTokens <= 0) return msg;
  const raw = messageText(msg.content);
  if (!raw || isNumberedFileOutput(raw)) return msg;
  const rawTok = count(raw);
  if (rawTok <= maxResultTokens) return msg;
  const maxChars = Math.max(600, Math.min(Math.floor(maxResultTokens * 3.0), Math.floor(raw.length * (maxResultTokens / rawTok) * 0.9)));

  const lines = raw.split(/\r?\n/);
  const store = new PagedDocumentStore();
  store.addDocument("output", raw, 450);
  const ret = store.retrieve(query, Math.floor(maxChars * 0.65));
  const cleanBody = ret.text.replace(/^=== output \(lines [^\n]+\) ===\n(?:\(\d+ lines? above\)\n)?/gm, "").trim();
  const tailLines = lines.slice(-12).join("\n").slice(-700);
  const slimmed = [
    cleanBody,
    `\n[... ${lines.length} total lines; showing query-relevant contiguous spans and tail; use read with offset/limit or grep for specific lines ...]\n`,
    ...(tailLines && !cleanBody.includes(tailLines.slice(-80)) ? [tailLines] : []),
  ].join("\n");
  return { ...msg, content: slimmed };
}

/** Synchronous working-set fold using pure-rule KV table + fixed sliding window (~2 ms, zero external I/O). */
export function foldWorkingSetRequest(
  request: Record<string, unknown>,
  options: FoldWorkingSetOptions = {},
): FoldWorkingSetResult {
  const count = options.countTokens ?? estimateRwkvTokens;
  const rawMessages = Array.isArray(request.messages) ? (request.messages as OpenAIMessage[]) : [];
  const rawTools = Array.isArray(request.tools) ? request.tools : [];
  const budgetTokens = options.budgetTokens ?? DEFAULT_WORKING_SET_BUDGET_TOKENS;
  const toolBudgetTokens = options.toolBudgetTokens ?? DEFAULT_WORKING_SET_TOOL_BUDGET_TOKENS;
  const docChars = options.docChars ?? DEFAULT_WORKING_SET_DOC_CHARS;
  const externalizeTokens = options.externalizeTokens ?? DEFAULT_WORKING_SET_EXTERNALIZE_TOKENS;
  const keepRecentPairs = Math.max(1, options.keepRecentPairs ?? DEFAULT_WORKING_SET_KEEP_RECENT_PAIRS);
  const maxResultTokens = options.maxResultTokens ?? DEFAULT_WORKING_SET_MAX_RESULT_TOKENS;

  const toolsTok = rawTools.length > 0 ? count(JSON.stringify(rawTools)) + 45 : 0;
  const totalRawTok = toolsTok + rawMessages.reduce((s, m) => s + estimateMessageTokens(m, count), 0);

  const systemMsgs: OpenAIMessage[] = [];
  const conv: OpenAIMessage[] = [];
  for (const m of rawMessages) {
    if (m.role === "system") systemMsgs.push(m);
    else conv.push(m);
  }
  if (conv.length === 0) {
    return { request, promptTokens: totalRawTok, folded: false, indexedDocs: 0, retrievedBlocks: 0 };
  }

  const userIndices: number[] = [];
  for (let i = 0; i < conv.length; i++) {
    if (conv[i]!.role === "user") userIndices.push(i);
  }
  if (userIndices.length === 0) {
    return { request, promptTokens: totalRawTok, folded: false, indexedDocs: 0, retrievedBlocks: 0 };
  }

  const lastUserIdx = userIndices[userIndices.length - 1]!;
  const activeUserText = messageText(conv[lastUserIdx]!.content);
  const query = extractCurrentQuery(activeUserText);
  const hasActiveToolCalls = conv.slice(lastUserIdx + 1).some(
    (m) => m.role === "tool" || (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0),
  );
  // Route Branch A by tool capability (`rawTools.length > 0 || hasActiveToolCalls`) so Step 0 of a coding turn
  // never enters Branch B and destroys Step 1's prefix cache.
  const isToolSession = rawTools.length > 0 || hasActiveToolCalls;

  // Branch A: Active coding / tool-calling turn.
  if (isToolSession) {
    let indexedDocs = 0;
    let retrievedBlocks = 0;
    const cleanedPrior: OpenAIMessage[] = [];

    for (let t = 0; t < userIndices.length - 1; t++) {
      const from = t === 0 ? 0 : userIndices[t]!;
      const to = userIndices[t + 1]!;
      const slice = conv.slice(from, to);
      const uMsg = slice.find((m) => m.role === "user");
      const uText = uMsg ? messageText(uMsg.content) : "";
      const priorHasTools = slice.some((m) => m.role === "tool" || (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length > 0));
      if (!priorHasTools && count(uText) > externalizeTokens) {
        indexedDocs++;
        const turnStore = new PagedDocumentStore();
        const docLabel = `doc://turn-${t + 1}.md`;
        turnStore.addDocument(docLabel, uText);
        const aFinal = [...slice].reverse().find((m) => m.role === "assistant" && (!Array.isArray(m.tool_calls) || m.tool_calls.length === 0));
        const kvTable = turnStore.renderKvTable(query, count, 12, 800);
        const ret = turnStore.retrieve(query, Math.min(docChars, 1800));
        retrievedBlocks += ret.blocks;
        cleanedPrior.push({ role: "user", content: `${kvTable}\n\n${ret.text}` });
        if (aFinal) cleanedPrior.push(aFinal);
      } else {
        cleanedPrior.push(...slice);
      }
    }

    const activeRaw = conv.slice(lastUserIdx);
    // Build strictly causal symbol context: message `i` is slimmed ONLY using symbols from messages strictly `< i`,
    // so earlier slimmed tool outputs remain 100% immutable across future steps (preserving Lightning prefix cache).
    const seenSymbols: string[] = [];
    const seenSymbolSet = new Set<string>();
    const activeSlice = activeRaw.map((m) => {
      const toolQuery = seenSymbols.length > 0 ? `${query} ${seenSymbols.join(" ")}` : query;
      const out = m.role === "tool" ? smartSlimToolMessage(m, toolQuery, maxResultTokens, count) : m;
      if (m.role === "tool") {
        const t = messageText(m.content);
        if (t.length <= 2400 && !isNumberedFileOutput(t)) {
          for (const sym of t.matchAll(/\b[A-Za-z_][A-Za-z0-9_]{3,}\b/g)) {
            if (seenSymbols.length >= 16) break;
            if (!COMMON_ASCII_STOPWORDS.has(sym[0].toLowerCase()) && !seenSymbolSet.has(sym[0])) {
              seenSymbolSet.add(sym[0]);
              seenSymbols.push(sym[0]);
            }
          }
        }
      }
      return out;
    });
    const preparedReq = { ...request, messages: [...systemMsgs, ...cleanedPrior, ...activeSlice] };
    const ep = foldEpochRequest(preparedReq, {
      budgetTokens: toolBudgetTokens,
      keepRecentPairs,
      maxResultTokens,
      countTokens: count,
    });
    return {
      request: ep.request,
      promptTokens: ep.promptTokens,
      folded: ep.folded || indexedDocs > 0,
      indexedDocs,
      retrievedBlocks,
    };
  }

  // Branch B: Pure reading / multi-turn Q&A turn (2-layer Pure-Rule KV Table + Neutral Numbered Sliding Window).
  if (totalRawTok <= budgetTokens) {
    return { request, promptTokens: totalRawTok, folded: false, indexedDocs: 0, retrievedBlocks: 0 };
  }

  const store = new PagedDocumentStore();
  let indexedDocs = 0;
  const compactPriorTurns: OpenAIMessage[][] = [];
  const evidenceNotes: string[] = [];

  for (let t = 0; t < userIndices.length - 1; t++) {
    const from = t === 0 ? 0 : userIndices[t]!;
    const to = userIndices[t + 1]!;
    const slice = conv.slice(from, to);
    const uMsg = slice.find((m) => m.role === "user");
    const aFinal = [...slice].reverse().find((m) => m.role === "assistant" && (!Array.isArray(m.tool_calls) || m.tool_calls.length === 0));
    const uText = uMsg ? messageText(uMsg.content) : "";
    const aText = aFinal ? messageText(aFinal.content) : "";

    if (count(uText) > externalizeTokens) {
      const docLabel = `doc://turn-${t + 1}.md`;
      if (store.addDocument(docLabel, uText).length > 0) indexedDocs++;
      if (aText.trim()) {
        evidenceNotes.push(`- T${t + 1}: ${extractCurrentQuery(uText).slice(0, 60)} -> ${aText.trim().slice(0, 120)}`);
      }
    } else if (uText.trim()) {
      const pair: OpenAIMessage[] = [{ role: "user", content: uText.trim() }];
      if (aText.trim()) pair.push({ role: "assistant", content: aText.trim().slice(0, 400) });
      compactPriorTurns.push(pair);
      if (aText.trim()) evidenceNotes.push(`- T${t + 1}: ${uText.trim().slice(0, 60)} -> ${aText.trim().slice(0, 120)}`);
    }

    let toolIdx = 0;
    for (const m of slice) {
      if (m.role === "tool") {
        toolIdx++;
        const raw = messageText(m.content);
        if (count(raw) > externalizeTokens) {
          const docLabel = `doc://turn-${t + 1}-tool-${toolIdx}.txt`;
          if (store.addDocument(docLabel, raw).length > 0) indexedDocs++;
        }
      }
    }
  }

  let activeUserOut = activeUserText;
  if (count(activeUserText) > externalizeTokens) {
    const docLabel = "doc://current.md";
    if (store.addDocument(docLabel, activeUserText).length > 0) indexedDocs++;
    activeUserOut = query;
  }

  let retrievedBlocks = 0;
  let finalUserContent = activeUserOut;
  if (indexedDocs > 0) {
    const kvTable = store.renderKvTable(query, count);
    const retrieved = store.retrieve(query, docChars);
    retrievedBlocks = retrieved.blocks;
    const parts: string[] = [`当前目标：${query}`];
    if (kvTable) parts.push(kvTable);
    if (evidenceNotes.length > 0) parts.push(`历史已确认笔记：\n${evidenceNotes.slice(-6).join("\n")}`);
    if (retrieved.text) parts.push(retrieved.text);
    parts.push(`问题：${query}`);
    finalUserContent = parts.join("\n\n");
  }

  const priorBudget = Math.floor(budgetTokens * 0.25);
  const trimmedPrior: OpenAIMessage[] = [];
  let priorTok = 0;
  for (let i = compactPriorTurns.length - 1; i >= 0; i--) {
    const pair = compactPriorTurns[i]!;
    const t = pair.reduce((s, m) => s + estimateMessageTokens(m, count), 0);
    if (priorTok + t > priorBudget) break;
    trimmedPrior.unshift(...pair);
    priorTok += t;
  }

  const nextMessages: OpenAIMessage[] = [
    ...systemMsgs,
    ...trimmedPrior,
    { ...conv[lastUserIdx]!, content: finalUserContent },
    ...conv.slice(lastUserIdx + 1),
  ];
  const promptTokens = toolsTok + nextMessages.reduce((s, m) => s + estimateMessageTokens(m, count), 0);
  return {
    request: { ...request, messages: nextMessages },
    promptTokens,
    folded: true,
    indexedDocs,
    retrievedBlocks,
  };
}
