import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { sha256 } from "../dist/provenance.js";
const lock = JSON.parse(await readFile("lightning-source.lock.json", "utf8"));
const root = ".upstream/rwkv-lightning";
const revision = execFileSync("git", ["-C", root, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
const sourceSha256 = sha256(await readFile(root + "/src/utils/trie.h"));
if (revision !== lock.revision || sourceSha256 !== lock.tokenizerSourceSha256) throw Error("Upstream tokenizer identity mismatch.");
const wrapperSha256 = sha256(await readFile("scripts/tokenize-native.cpp"));
await mkdir(".upstream/lightning-tokenizer", { recursive: true });
const path = ".upstream/lightning-tokenizer/tokenize-native";
const proofPath = path + ".json";
if (existsSync(path) && existsSync(proofPath)) {
  try {
    const proof = JSON.parse(await readFile(proofPath, "utf8"));
    if (
      proof.engineRevision === revision &&
      proof.sourceSha256 === sourceSha256 &&
      proof.wrapperSha256 === wrapperSha256 &&
      proof.binarySha256 === sha256(await readFile(path))
    ) {
      console.log(path);
      process.exit(0);
    }
  } catch { /* rebuild on unreadable proof */ }
}
execFileSync("g++", ["-std=c++17", "-O2", "-I" + root + "/src", "scripts/tokenize-native.cpp", "-o", path], { stdio: "inherit" });
await writeFile(proofPath, JSON.stringify({ engineRevision: revision, sourceSha256, wrapperSha256, binarySha256: sha256(await readFile(path)) }, null, 2) + "\n");
console.log(path);
