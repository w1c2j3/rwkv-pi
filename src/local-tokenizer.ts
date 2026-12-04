import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { sha256 } from "./provenance.js";

const PACKAGE_ROOT = fileURLToPath(new URL("../", import.meta.url));
const MAX_VOCAB_LEN = 256;

interface CompiledTrie {
  readonly rootNext: Int32Array;
  readonly edgeStart: Int32Array;
  readonly edgeByte: Uint8Array;
  readonly edgeChild: Int32Array;
  readonly term: Uint8Array;
}

const cachedTries = new Map<string, CompiledTrie | null>();
let warnedMissingVocab = false;

export function resetLocalTokenizerCache(): void {
  cachedTries.clear();
  warnedMissingVocab = false;
}

function processVocabFormat(input: string): string {
  if (input.length > 0 && (input[0] === "'" || input[0] === '"')) {
    return input.slice(1, input.length - 2);
  }
  if (input.length > 1 && input[0] === "b" && (input[1] === "'" || input[1] === '"')) {
    return input.slice(2, input.length - 2);
  }
  return input;
}

function processEscapes(input: string, utf8String: boolean, utf8ByteLength: number): Uint8Array {
  const rawBuf = Buffer.from(input, "utf8");
  if (utf8String && utf8ByteLength > 0 && rawBuf.length > 1 && rawBuf[0] === 0x5c && (rawBuf[1] === 0x75 || rawBuf[1] === 0x78)) {
    const out: number[] = [];
    let i = 0;
    while (i < rawBuf.length) {
      const b = rawBuf[i]!;
      if (b === 0x5c && i + 1 < rawBuf.length && (rawBuf[i + 1] === 0x75 || rawBuf[i + 1] === 0x78)) {
        i += 2;
        const end = Math.min(rawBuf.length, i + 4);
        const hexCode = rawBuf.subarray(i, end).toString("ascii");
        i = end;
        const cp = Number.parseInt(hexCode, 16) || 0;
        if (cp <= 0x7f) out.push(cp);
        else if (cp <= 0x7ff) {
          out.push(192 + (cp >> 6), 128 + (cp & 0x3f));
        } else if (cp <= 0xffff) {
          out.push(224 + (cp >> 12), 128 + ((cp >> 6) & 0x3f), 128 + (cp & 0x3f));
        } else if (cp <= 0x10ffff) {
          out.push(240 + (cp >> 18), 128 + ((cp >> 12) & 0x3f), 128 + ((cp >> 6) & 0x3f), 128 + (cp & 0x3f));
        }
      } else {
        out.push(b);
        i++;
      }
    }
    while (out.length < utf8ByteLength) out.unshift(0);
    return Uint8Array.from(out);
  }

  const out: number[] = [];
  let escape = false;
  for (let i = 0; i < rawBuf.length; i++) {
    const b = rawBuf[i]!;
    if (escape) {
      if (b === 0x78 /* 'x' */) {
        if (i + 2 < rawBuf.length) {
          const hexDigits = String.fromCharCode(rawBuf[i + 1]!, rawBuf[i + 2]!);
          i += 2;
          out.push(Number.parseInt(hexDigits, 16) & 0xff);
        } else {
          i = rawBuf.length;
        }
      } else if (b === 0x6e /* 'n' */) out.push(0x0a);
      else if (b === 0x74 /* 't' */) out.push(0x09);
      else if (b === 0x72 /* 'r' */) out.push(0x0d);
      else if (b === 0x5c /* '\\' */) out.push(0x5c);
      else if (b === 0x27 /* '\'' */) out.push(0x27);
      else if (b === 0x22 /* '"' */) out.push(0x22);
      else {
        out.push(0x5c, b);
      }
      escape = false;
    } else if (b === 0x5c /* '\\' */) {
      escape = true;
    } else {
      out.push(b);
    }
  }
  return Uint8Array.from(out);
}

function resolveVocabPath(root: string, explicitVocabPath?: string): string | null {
  const candidates = [
    explicitVocabPath?.trim(),
    process.env.RWKV_VOCAB_PATH?.trim(),
    join(root, ".upstream/rwkv-lightning/assets/rwkv_vocab_v20230424.txt"),
    join(root, "assets/rwkv_vocab_v20230424.txt"),
    join(root, "rwkv_vocab_v20230424.txt"),
    join(root, "../bundle/rwkv_vocab_v20230424.txt"),
    join(root, "bundle/rwkv_vocab_v20230424.txt"),
  ];
  for (const candidate of candidates) {
    if (candidate && existsSync(candidate)) return candidate;
  }
  return null;
}

function loadPinnedTrie(root = PACKAGE_ROOT, explicitVocabPath?: string): CompiledTrie | null {
  const vocabPath = resolveVocabPath(root, explicitVocabPath);
  const lockPath = join(root, "lightning-source.lock.json");
  if (!vocabPath) return null;
  const vocabRaw = readFileSync(vocabPath);
  if (existsSync(lockPath)) {
    const lock = JSON.parse(readFileSync(lockPath, "utf8")) as { vocabSha256?: string };
    if (lock.vocabSha256 && sha256(vocabRaw) !== lock.vocabSha256) return null;
  }

  // Build compact adjacency lists (~1 MiB CSR) instead of a 128+ MiB dense 256-way matrix.
  const children: number[][] = [[]]; // interleaved [byte, childId, ...] per node
  const termList: number[] = [0];

  const findChild = (node: number, byte: number): number => {
    const list = children[node]!;
    for (let i = 0; i < list.length; i += 2) {
      if (list[i] === byte) return list[i + 1]!;
    }
    return -1;
  };

  const addBytes = (bytes: Uint8Array) => {
    if (bytes.length === 0 || bytes.length > MAX_VOCAB_LEN) return;
    let cur = 0;
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i]!;
      let child = findChild(cur, b);
      if (child < 0) {
        child = children.length;
        children[cur]!.push(b, child);
        children.push([]);
        termList.push(0);
      }
      cur = child;
    }
    termList[cur] = 1;
  };

  const lines = vocabRaw.toString("utf8").split("\n");
  for (const line of lines) {
    if (!line) continue;
    const firstSpace = line.indexOf(" ");
    const lastSpace = line.lastIndexOf(" ");
    if (firstSpace < 0 || lastSpace <= firstSpace) continue;
    const utf8ByteLength = Number.parseInt(line.slice(lastSpace + 1), 10);
    const utf8String = line[firstSpace + 1] !== "b";
    const formatted = processVocabFormat(line.slice(firstSpace + 1, lastSpace + 1));
    const bytes = processEscapes(formatted, utf8String, utf8ByteLength);
    addBytes(bytes);
  }
  // Exact parity with OptimizedTrieTokenizer in upstream src/utils/trie.h (`root->add("<EOD>", 0, 0)`).
  addBytes(Buffer.from("<EOD>", "utf8"));

  const nodeCount = children.length;
  const rootNext = new Int32Array(256).fill(-1);
  const rootList = children[0]!;
  for (let i = 0; i < rootList.length; i += 2) {
    rootNext[rootList[i]!] = rootList[i + 1]!;
  }

  let totalEdges = 0;
  for (let n = 1; n < nodeCount; n++) totalEdges += children[n]!.length >> 1;
  const edgeStart = new Int32Array(nodeCount + 1);
  const edgeByte = new Uint8Array(totalEdges);
  const edgeChild = new Int32Array(totalEdges);
  let cursor = 0;
  edgeStart[0] = 0;
  edgeStart[1] = 0;
  for (let n = 1; n < nodeCount; n++) {
    const list = children[n]!;
    const pairs: [number, number][] = [];
    for (let i = 0; i < list.length; i += 2) pairs.push([list[i]!, list[i + 1]!]);
    pairs.sort((a, b) => a[0] - b[0]);
    for (const [b, c] of pairs) {
      edgeByte[cursor] = b;
      edgeChild[cursor] = c;
      cursor++;
    }
    edgeStart[n + 1] = cursor;
  }

  return {
    rootNext,
    edgeStart,
    edgeByte,
    edgeChild,
    term: Uint8Array.from(termList),
  };
}

/**
 * Counts tokens in-memory using the exact pinned Lightning `OptimizedTrieTokenizer` byte-trie
 * without any network RTT or subprocess spawn. Returns `undefined` only if the pinned local
 * vocabulary file is absent or unverified.
 */
export function countTokensLocal(text: string, explicitVocabPath?: string): number | undefined {
  const cacheKey = explicitVocabPath?.trim() || process.env.RWKV_VOCAB_PATH?.trim() || "__default__";
  let trie = cachedTries.get(cacheKey);
  if (trie === undefined) {
    try {
      trie = loadPinnedTrie(PACKAGE_ROOT, explicitVocabPath);
    } catch {
      trie = null;
    }
    cachedTries.set(cacheKey, trie);
    if (!trie && !warnedMissingVocab) {
      warnedMissingVocab = true;
      console.warn("[rwkv-pi] Local Lightning tokenizer vocab not found or hash-mismatched; falling back to remote /v1/tokens/count.");
    }
  }
  if (!trie) return undefined;
  const src = Buffer.from(text, "utf8");
  if (src.length === 0) return 0;
  const { rootNext, edgeStart, edgeByte, edgeChild, term } = trie;
  let idx = 0;
  let count = 0;
  while (idx < src.length) {
    let cur = rootNext[src[idx]!]!;
    if (cur < 0) break;
    let bestNext = term[cur] ? idx + 1 : -1;
    let scan = idx + 1;
    while (scan < src.length) {
      const target = src[scan]!;
      const lo0 = edgeStart[cur]!;
      const hi0 = edgeStart[cur + 1]!;
      let child = -1;
      if (hi0 - lo0 <= 8) {
        for (let k = lo0; k < hi0; k++) {
          const b = edgeByte[k]!;
          if (b === target) { child = edgeChild[k]!; break; }
          if (b > target) break;
        }
      } else {
        let lo = lo0, hi = hi0 - 1;
        while (lo <= hi) {
          const mid = (lo + hi) >> 1;
          const b = edgeByte[mid]!;
          if (b === target) { child = edgeChild[mid]!; break; }
          if (b < target) lo = mid + 1;
          else hi = mid - 1;
        }
      }
      if (child < 0) break;
      cur = child;
      scan++;
      if (term[cur]) bestNext = scan;
    }
    if (bestNext <= idx) break;
    idx = bestNext;
    count++;
  }
  return count;
}
