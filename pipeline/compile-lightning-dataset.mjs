#!/usr/bin/env node
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { dirname, resolve, join } from "node:path";
import { parseArgs } from "node:util";
import { renderPrompt, PROMPT_VERSION } from "../dist/prompt.js";
import { sha256 } from "../dist/provenance.js";
import { normalizeReasoning } from "../pipeline/trajectory-packing.mjs";

function createNativeTokenizerWorker(binaryPath, vocabPath) {
  const child = spawn(resolve(binaryPath), [resolve(vocabPath)], { stdio: ["pipe", "pipe", "pipe"] });
  let stderr = "";
  let fatal = null;
  const pending = [];
  const failAll = (err) => {
    fatal = fatal ?? err;
    while (pending.length) pending.shift().reject(fatal);
  };
  child.stderr.on("data", (chunk) => { stderr += chunk; });
  child.on("error", (err) => failAll(err));
  child.on("exit", (code, signal) => {
    if (pending.length) failAll(new Error(`Native tokenizer exited unexpectedly (${signal ?? code}): ${stderr}`));
  });
  const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
  rl.on("line", (line) => {
    const waiter = pending.shift();
    if (!waiter) return;
    try { waiter.resolve(JSON.parse(line)); } catch (err) { waiter.reject(err); }
  });
  return {
    async tokenize(texts) {
      if (fatal) throw fatal;
      const promises = texts.map(() => new Promise((res, rej) => pending.push({ resolve: res, reject: rej })));
      const payload = texts.map((t) => Buffer.from(t).toString("hex")).join("\n") + "\n";
      if (!child.stdin.write(payload)) {
        await new Promise((res, rej) => {
          if (fatal) return rej(fatal);
          const cleanup = () => {
            child.stdin.off("drain", onDrain);
            child.off("exit", onExit);
            child.off("error", onErr);
          };
          const onDrain = () => { cleanup(); res(); };
          const onErr = (err) => { cleanup(); rej(err); };
          const onExit = (code, signal) => {
            cleanup();
            rej(fatal ?? new Error(`Native tokenizer exited while writing stdin (${signal ?? code}): ${stderr}`));
          };
          child.stdin.once("drain", onDrain);
          child.once("exit", onExit);
          child.once("error", onErr);
        });
      }
      return Promise.all(promises);
    },
    async close() {
      child.stdin.end();
      await new Promise((res) => {
        if (child.exitCode !== null || child.signalCode !== null) return res();
        child.once("exit", res);
      });
      rl.close();
      if (!fatal && child.exitCode && child.exitCode !== 0) {
        throw new Error(`Native tokenizer exited with code ${child.exitCode}: ${stderr}`);
      }
    },
  };
}

const { values: a } = parseArgs({ options: { dataset: { type: "string" }, out: { type: "string" }, tokenizer: { type: "string", default: ".upstream/lightning-tokenizer/tokenize-native" }, vocab: { type: "string", default: ".upstream/rwkv-lightning/assets/rwkv_vocab_v20230424.txt" }, "max-tokens": { type: "string", default: "0" } } });
if (!a.dataset || !a.out) throw Error("Usage: npm run tokenize -- --dataset datasets/verified --out datasets/lightning-v2");
const lock = JSON.parse(await readFile("lightning-source.lock.json", "utf8"));
const vocabHash = sha256(await readFile(a.vocab));
if (vocabHash !== lock.vocabSha256) throw Error("Vocabulary differs from the pinned backend.");
const tokenizerHash = sha256(await readFile(a.tokenizer));
const wrapperHash = sha256(await readFile("scripts/tokenize-native.cpp"));
const tokenizerProof = JSON.parse(await readFile(a.tokenizer + ".json", "utf8"));
if (
  tokenizerProof.binarySha256 !== tokenizerHash
  || tokenizerProof.engineRevision !== lock.revision
  || tokenizerProof.sourceSha256 !== lock.tokenizerSourceSha256
  || tokenizerProof.wrapperSha256 !== wrapperHash
) throw Error("Native tokenizer proof mismatch; run npm run lightning:tokenizer.");
const maxTokens = Number(a["max-tokens"]);
if (!Number.isSafeInteger(maxTokens) || maxTokens < 0 || maxTokens === 1) throw Error("Invalid context budget.");
const manifest = JSON.parse(await readFile(join(a.dataset, "manifest.json"), "utf8"));
if (manifest.format !== "openai-messages-with-last-assistant-loss") throw Error("Expected verified intermediate dataset.");
const worker = createNativeTokenizerWorker(a.tokenizer, a.vocab);
const outputs = {}, counts = {}, rows = [], inputs = [], families = new Map();
try {
  if (JSON.stringify((await worker.tokenize(["<EOD>"]))[0]) !== "[0]") throw Error("Unexpected EOS encoding.");
  for (const split of ["train", "validation", "test"]) {
    const raw = await readFile(join(a.dataset, split + ".jsonl"), "utf8");
    inputs.push({ split, sha256: sha256(raw) });
    const samples = raw.trim() ? raw.trim().split("\n").map(JSON.parse) : [];
    if (samples.length !== manifest.counts[split]) throw Error("Input count mismatch.");
    outputs[split] = [];
    for (const sample of samples) {
      if (sample.split !== split || sample.role === "smoke" || sample.loss?.scope !== "last_assistant" || sample.loss.messageIndex !== sample.messages.length - 1) throw Error("Invalid supervision contract.");
      if (families.has(sample.family) && families.get(sample.family) !== split) throw Error("Task family crosses splits.");
      families.set(sample.family, split);
      const thinking = sample.generation?.thinkingLevel !== "off";
      const normalizedMessages = sample.messages.map(normalizeReasoning);
      const prefix = renderPrompt(normalizedMessages.slice(0, -1), sample.tools, thinking);
      const full = renderPrompt(normalizedMessages, sample.tools, thinking, false);
      if (!full.startsWith(prefix)) throw Error("Target is not a strict prompt continuation.");
      const continuation = full.slice(prefix.length);
      const [p, f, c, joined] = await worker.tokenize([prefix, full, continuation + "<EOD>", full + "<EOD>"]);
      if (f.includes(0) || !p.length || f.length <= p.length || !p.every((id, i) => f[i] === id)) throw Error("Token prefix mismatch or embedded EOS.");
      if (JSON.stringify([...p, ...c]) !== JSON.stringify(joined) || joined.at(-1) !== 0 || joined.length !== f.length + 1) throw Error("Segment tokenization changes boundaries.");
      if (maxTokens && joined.length > maxTokens) throw Error(`Sample ${sample.id} exceeds context; truncation forbidden.`);
      outputs[split].push({ segments: [{ text: prefix, train: false }, { text: continuation + "<EOD>", train: true }] });
      rows.push({ id: sample.id, family: sample.family, split, sourceSampleSha256: sha256(JSON.stringify(sample)), tokens: joined.length, promptTokens: p.length, supervisedTokens: c.length, tokenIdsSha256: sha256(JSON.stringify(joined)) });
    }
    counts[split] = outputs[split].length;
  }
} finally {
  await worker.close();
}
if (!counts.train) throw Error("No verified training samples.");
await mkdir(dirname(resolve(a.out)), { recursive: true });
await mkdir(a.out); // Never overwrite an existing compiled dataset.
const files = {};
for (const [split, samples] of Object.entries(outputs)) {
  const raw = samples.map(s => JSON.stringify(s) + "\n").join("");
  await writeFile(join(a.out, split + ".jsonl"), raw, { mode: 0o600 });
  files[split + ".jsonl"] = sha256(raw);
}
const record = { schemaVersion: 1, format: "rwkv-lightning-segments-v1", engineRevision: lock.revision, createdAt: new Date().toISOString(), promptVersion: PROMPT_VERSION, promptSha256: sha256(await readFile("dist/prompt.js")), compilerSha256: sha256(await readFile(new URL(import.meta.url))), tokenizerProof, vocabSha256: vocabHash, eosTokenId: 0, eosText: "<EOD>", maxTokens, inputs, files, counts, rows, verification: "Native tokenizer strict prefix and independent-segment concatenation equal full tokenization for every row. Only final assistant continuation and EOS have loss." };
await writeFile(join(a.out, "manifest.json"), JSON.stringify(record, null, 2) + "\n");
const maxSequenceTokens = rows.reduce((m, r) => (r.tokens > m ? r.tokens : m), 0);
console.log(JSON.stringify({ out: a.out, counts, maxSequenceTokens }));
