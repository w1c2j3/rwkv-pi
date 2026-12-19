import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const lockRaw = readFileSync(join(root, "pi-source.lock.json"), "utf8");
const lock = JSON.parse(lockRaw);
const checkout = join(root, ".upstream/pi");
const git = (args) => execFileSync("git", args, { cwd: root, encoding: "utf8" }).trim();
if (!existsSync(checkout)) {
  mkdirSync(dirname(checkout), { recursive: true });
  git(["clone", "--depth", "1", "--branch", lock.tag, lock.repository, checkout]);
  git(["-C", checkout, "switch", "-c", "rwkv-pi"]);
}
const patches = join(root, "patches/pi");
const patchFiles = existsSync(patches) ? readdirSync(patches).filter((name) => name.endsWith(".patch")).sort() : [];
const aiRoot = dirname(dirname(fileURLToPath(import.meta.resolve("@earendil-works/pi-ai"))));
const aiPackage = JSON.parse(readFileSync(join(aiRoot, "package.json"), "utf8"));
if (aiPackage.version !== lock.version) throw new Error("Installed pi-ai version differs from the source lock.");

const stampHash = createHash("sha256").update(lockRaw).update(aiPackage.version);
for (const name of patchFiles) stampHash.update(name).update(readFileSync(join(patches, name)));
const desiredStamp = stampHash.digest("hex");
const stampPath = join(checkout, ".rwkv-pi-setup.stamp");
const dataDest = join(checkout, "packages/ai/src/providers/data");
const revision = git(["-C", checkout, "rev-parse", "HEAD"]);
if (revision !== lock.commit) {
  throw new Error(
    `pi checkout (${revision.slice(0, 12)}) differs from pi-source.lock.json (${lock.tag} ${lock.commit.slice(0, 12)}); ` +
    `refusing to change an existing checkout. Remove .upstream/pi and re-run npm run pi:setup to upgrade.`,
  );
}

if (!existsSync(stampPath) || readFileSync(stampPath, "utf8").trim() !== desiredStamp || !existsSync(dataDest)) {
  for (const name of patchFiles) {
    const path = join(patches, name);
    try { git(["-C", checkout, "apply", "--reverse", "--check", path]); }
    catch {
      git(["-C", checkout, "apply", "--check", path]);
      git(["-C", checkout, "apply", path]);
    }
  }
  // Upstream excludes generated catalog JSON from Git. Use the same pinned npm release.
  cpSync(join(aiRoot, "dist/providers/data"), dataDest, {
    recursive: true, force: false,
  });
  writeFileSync(stampPath, desiredStamp + "\n");
}
console.log(`pi source ready: ${checkout}\nrevision: ${revision}\nLocal source changes are preserved.`);
