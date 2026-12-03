import test from "node:test";
import assert from "node:assert/strict";
import { foldWorkingSetRequest, buildRuleKvEntries, PagedDocumentStore, StructuredDocumentIndex } from "../dist/working-set.js";
import { readConfig } from "../dist/config.js";

test("working-set passes short requests through untouched", () => {
  const req = {
    messages: [
      { role: "system", content: "You are helpful." },
      { role: "user", content: "1+1等于几？" },
    ],
  };
  const res = foldWorkingSetRequest(req);
  assert.equal(res.folded, false);
  assert.equal(res.request, req);
});

test("working-set preserves anaphora across adjacent paragraphs via neighbor expansion", () => {
  const filler = Array.from({ length: 40 }, (_, i) => `普通背景段落${i + 1}：描述当地气候、地形、植被与日常农耕情况，持续补充细节信息。`).join("\n");
  const doc = [
    "## 第一章 总则",
    filler.slice(0, 1200),
    "## 第二章 财政审计",
    "《沧澜水利条例》由总工程师沈砚舟主持起草，旨在规范蓄洪与灌溉调度。",
    "该条例第三款明确规定，其年度维护预算上限为七千四百万元，由东渠督察署按季审计。",
    "## 第三章 附则",
    filler,
  ].join("\n");

  const req = {
    messages: [
      { role: "user", content: doc },
      { role: "assistant", content: "已读。" },
      { role: "user", content: "根据材料，《沧澜水利条例》的年度维护预算上限是多少？由哪个机构审计？" },
    ],
  };
  const res = foldWorkingSetRequest(req, { budgetTokens: 1500, externalizeTokens: 500, docChars: 3200 });
  assert.equal(res.folded, true);
  assert.equal(res.indexedDocs, 1);
  const msgs = res.request.messages;
  const lastUser = msgs[msgs.length - 1].content;
  assert.match(lastUser, /\[KV Memory Table/);
  assert.match(lastUser, /第一章 总则/);
  assert.match(lastUser, /第二章 财政审计/);
  assert.match(lastUser, /=== doc:\/\/turn-1\.md \(lines \d+-\d+ of \d+\) ===/);
  assert.match(lastUser, /七千四百万元/);
  assert.match(lastUser, /东渠督察署/);
  assert.ok(!lastUser.includes("<工作集连续原文片段>"));
  // Sandwich goal framing: question appears at both start and end
  assert.ok(lastUser.indexOf("当前目标：") === 0);
  assert.ok(lastUser.lastIndexOf("年度维护预算上限") > lastUser.lastIndexOf("=== doc://turn-1.md"));
});

test("working-set never cuts a long sentence mid-clause", () => {
  const idx = new StructuredDocumentIndex();
  const longRule = "专项规程R-888指出：凡在澄岚保护区内擅自改变河道走向者，除须在三十日内恢复原状外，还将暂停其承建资格三十六个月，并由流域联合委员会记入年度信用档案。";
  const text = `${"无关背景内容。".repeat(120)}\n${longRule}\n${"更多无关背景内容。".repeat(120)}`;
  idx.addDocument("Doc1", text, 300);
  const ret = idx.retrieve("专项规程R-888适用哪个保护区，暂停资格多久？", 1200);
  assert.ok(ret.text.includes("澄岚保护区"));
  assert.ok(ret.text.includes("三十六个月"));
});

test("config accepts RWKV_HISTORY_MODE=working-set and RWKV_STATE_ID without changing default epoch", () => {
  const def = readConfig({});
  assert.equal(def.historyMode, "epoch");
  assert.equal(def.stateId, undefined);
  const ws = readConfig({
    RWKV_HISTORY_MODE: "working-set",
    RWKV_WORKING_SET_BUDGET_TOKENS: "5000",
    RWKV_WORKING_SET_DOC_CHARS: "2400",
    RWKV_STATE_ID: "state-base-001",
  });
  assert.equal(ws.historyMode, "working-set");
  assert.equal(ws.workingSetBudgetTokens, 5000);
  assert.equal(ws.workingSetDocChars, 2400);
  assert.equal(ws.stateId, "state-base-001");
});

test("working-set on active coding turns uses training-aligned State Ledger and pins latest numbered read", () => {
  const numberedA = [
    "=== src/billing.ts (lines 1-60 of 200) ===",
    ...Array.from({ length: 50 }, (_, i) => `${i + 1}: // billing helper line ${i + 1}`),
    "51: export function computeTaxRate(region: string) { return region === 'CN' ? 0.13 : 0.08; }",
  ].join("\n");
  const numberedB = [
    "=== src/invoice.ts (lines 1-40 of 120) ===",
    ...Array.from({ length: 39 }, (_, i) => `${i + 1}: // invoice line ${i + 1}`),
    "40: export function buildInvoice() { return computeTaxRate('CN'); }",
  ].join("\n");

  const req = {
    messages: [
      { role: "user", content: "修复 computeTaxRate 的税率计算并更新 buildInvoice。" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1", function: { name: "read", arguments: JSON.stringify({ path: "src/billing.ts", offset: 1, limit: 60 }) } }] },
      { role: "tool", tool_call_id: "c1", content: numberedA },
      { role: "assistant", content: "", tool_calls: [{ id: "c2", function: { name: "read", arguments: JSON.stringify({ path: "src/invoice.ts", offset: 1, limit: 40 }) } }] },
      { role: "tool", tool_call_id: "c2", content: numberedB },
      { role: "assistant", content: "", tool_calls: [{ id: "c3", function: { name: "bash", arguments: JSON.stringify({ command: "npm test" }) } }] },
      { role: "tool", tool_call_id: "c3", content: "FAIL: computeTaxRate expected 0.06 got 0.13\nCommand exited with code 1" },
    ],
  };

  const res = foldWorkingSetRequest(req, { toolBudgetTokens: 800, keepRecentPairs: 1, maxResultTokens: 2000 });
  assert.equal(res.folded, true);
  const msgs = res.request.messages;
  const userMsg = msgs.find((m) => m.role === "user").content;
  // Uses training-aligned [State Ledger] (zero OOD Chinese tags injected into tool_response)
  assert.match(userMsg, /State Ledger/);
  assert.match(userMsg, /src\/billing\.ts/);
  const keptToolContents = msgs.filter((m) => m.role === "tool").map((m) => m.content);
  assert.ok(!keptToolContents[keptToolContents.length - 1].includes("<工作集连续原文片段>"));
  // Latest unedited numbered read (invoice.ts) is pinned verbatim for distance-0 line-edit!
  assert.ok(keptToolContents.some((t) => t.includes("=== src/invoice.ts (lines 1-40 of 120) ===") && t.includes("40: export function buildInvoice")));
});

test("working-set smart-slims oversized non-numbered tool output using failing test symbols without foreign headers", () => {
  const bigCat = Array.from({ length: 260 }, (_, i) => {
    if (i === 130) return "export function totalPages(total, size) { return Math.floor(total / size); }";
    return `// src/pages.mjs line ${i + 1}: standard helper comment padding for oversized bash output.`;
  }).join("\n");

  const req = {
    messages: [
      { role: "user", content: "运行 node --test 修复 bug。" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1", function: { name: "bash", arguments: JSON.stringify({ command: "node --test test.mjs" }) } }] },
      { role: "tool", tool_call_id: "c1", content: "FAIL: totalPages(11, 5) expected 3, got 2\nCommand exited with code 1" },
      { role: "assistant", content: "", tool_calls: [{ id: "c2", function: { name: "bash", arguments: JSON.stringify({ command: "cat src/pages.mjs" }) } }] },
      { role: "tool", tool_call_id: "c2", content: bigCat },
    ],
  };

  const res = foldWorkingSetRequest(req, { toolBudgetTokens: 9600, maxResultTokens: 2000 });
  const toolMsgs = res.request.messages.filter((m) => m.role === "tool").map((m) => m.content);
  const slimmedCat = toolMsgs[1];
  assert.ok(slimmedCat.includes("export function totalPages"), "expected failing symbol line retained");
  assert.ok(!slimmedCat.includes("[output |"), "must not inject foreign [output | header");
  assert.match(slimmedCat, /showing query-relevant contiguous spans and tail/);
});

test("buildRuleKvEntries and PagedDocumentStore cap KV table cleanly while retaining matched pages", () => {
  const sections = [];
  for (let i = 1; i <= 36; i++) {
    const body = i === 29
      ? "第29章核心条款：《南溪航道规程》规定编号XK-402船闸由白鹭调度中心全权管辖。"
      : Array.from({ length: 12 }, (_, j) => `常规段落${i}-${j + 1}：记录日常水位、流量与堤坝巡护数值。`).join("\n");
    sections.push(`## 第${i}章 章节${i}\n${body}`);
  }
  const bigDoc = sections.join("\n\n");
  const { pages } = buildRuleKvEntries("doc://big.md", bigDoc, 600);
  assert.ok(pages.length > 28, `expected >28 pages, got ${pages.length}`);

  const store = new PagedDocumentStore();
  store.addDocument("doc://big.md", bigDoc, 600);
  const table = store.renderKvTable("XK-402船闸由哪个中心管辖？", (s) => Math.ceil(s.length / 2));
  assert.match(table, /\[KV Memory Table/);
  assert.match(table, /XK-402/);
  assert.match(table, /白鹭调度中心/);
  assert.match(table, /\(\+\d+ more pages indexed in external store\)/);

  const ret = store.retrieve("《南溪航道规程》XK-402船闸", 1600);
  assert.match(ret.text, /=== doc:\/\/big\.md \(lines \d+-\d+ of \d+\) ===/);
  assert.match(ret.text, /白鹭调度中心/);

  // renderKvTable must honor maxEntries < 20 even when many pages match the query
  const capped = store.renderKvTable("常规段落 水位 流量 堤坝", (s) => Math.ceil(s.length / 2), 8, 5000);
  const rowCount = capped.split("\n").filter((l) => l.startsWith("- ") && !l.startsWith("- (+")).length;
  assert.ok(rowCount <= 8, `expected <=8 KV rows for maxEntries=8, got ${rowCount}`);

  // Branch B must never emit an orphaned assistant message before the active user turn
  const folded = foldWorkingSetRequest({
    messages: [
      { role: "system", content: "You are helpful." },
      { role: "user", content: "Long question ".repeat(90) },
      { role: "assistant", content: "Short answer." },
      { role: "user", content: "Huge doc:\n" + "Fact line alpha beta gamma.\n".repeat(300) + "\nQuestion?" },
    ],
  }, { budgetTokens: 1200, externalizeTokens: 600 });
  const nonSys = folded.request.messages.filter((m) => m.role !== "system");
  assert.equal(nonSys[0].role, "user", "first non-system message must never be an orphaned assistant");
});
