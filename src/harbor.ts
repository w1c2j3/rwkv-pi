import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, posix, relative, resolve } from "node:path";
import { InMemoryCredentialStore, InMemoryModelsStore, type AssistantMessage, type Message } from "@earendil-works/pi-ai";
import {
  createAgentSession, createBashToolDefinition, createEditToolDefinition, createExtensionRuntime, createLsToolDefinition,
  createReadToolDefinition, createWriteToolDefinition, ModelRuntime, SessionManager, SettingsManager,
  type ResourceLoader, type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { isFoldedUnreadPath, setFoldedUnreadPaths } from "./auto-fold.js";
import { isContinuationBackend, readConfig, type RwkvConfig } from "./config.js";
import { irwkvOriginUrl } from "./lightning.js";
import { repeatedIdenticalCall, repeatedTargetFailure, repeatedWorklistSpin } from "./loop-guard.js";
import { promptVersion } from "./prompt.js";
import { digest, runtimeProvenance } from "./provenance.js";
import { createRwkvProvider } from "./provider.js";
import { webFetchSuggestedName, withResultBudget } from "./result-budget.js";
import { object } from "./tasks.js";
import { budgetRwkvRequest } from "./token-budget.js";
import { MAX_LISTED_FILES, SKIPPED_DIRECTORIES, TOLERANT_TOOL_NAMES, withTolerance, type WorkspaceFs } from "./tolerant-tools.js";
import { DEFAULT_PI_TOOLS, parseToolList, PI_TOOL_NAMES, type PiToolName } from "./tools.js";
import { createWebToolsController } from "./web-tools.js";
import { createWorklistTools, isWorklistTool, PiWorklistState, WORKLIST_TOOL_NAMES } from "./worklist.js";

const byCodePoint = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);

// ---------------------------------------------------------------------------------------------
// Minimal zero-dependency TOML subset parser for Harbor task.toml (v1.0 - v1.4)

function stripTomlComment(line: string): string {
  let quote: '"' | "'" | undefined;
  let escaped = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (escaped) { escaped = false; continue; }
    if (quote === '"' && ch === "\\") { escaped = true; continue; }
    if (!quote && (ch === '"' || ch === "'")) { quote = ch; continue; }
    if (quote && ch === quote) { quote = undefined; continue; }
    if (!quote && ch === "#") return line.slice(0, i);
  }
  return line;
}

function splitTomlArrayItems(inner: string): string[] {
  const items: string[] = [];
  let cur = "", quote: '"' | "'" | undefined, escaped = false, depth = 0;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i]!;
    if (escaped) { cur += ch; escaped = false; continue; }
    if (quote === '"' && ch === "\\") { cur += ch; escaped = true; continue; }
    if (!quote && (ch === '"' || ch === "'")) { quote = ch; cur += ch; continue; }
    if (quote && ch === quote) { quote = undefined; cur += ch; continue; }
    if (!quote && ch === "[") { depth++; cur += ch; continue; }
    if (!quote && ch === "]") { depth--; cur += ch; continue; }
    if (!quote && depth === 0 && ch === ",") {
      if (cur.trim()) items.push(cur.trim());
      cur = "";
      continue;
    }
    cur += ch;
  }
  if (cur.trim()) items.push(cur.trim());
  return items;
}

function parseTomlValue(raw: string): unknown {
  const text = raw.trim();
  if (text === "true") return true;
  if (text === "false") return false;
  if (text.startsWith('"') && text.endsWith('"') && text.length >= 2) {
    return JSON.parse(text);
  }
  if (text.startsWith("'") && text.endsWith("'") && text.length >= 2) {
    return text.slice(1, -1);
  }
  if (text.startsWith("[") && text.endsWith("]")) {
    return splitTomlArrayItems(text.slice(1, -1)).map(parseTomlValue);
  }
  if (/^[+-]?\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?$/.test(text)) {
    return Number(text.replaceAll("_", ""));
  }
  return text;
}

function parseTomlKeyPath(raw: string): string[] {
  const parts: string[] = [];
  let cur = "", quote: '"' | "'" | undefined;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!;
    if (!quote && (ch === '"' || ch === "'")) { quote = ch; continue; }
    if (quote && ch === quote) { quote = undefined; continue; }
    if (!quote && ch === ".") {
      if (cur.trim()) parts.push(cur.trim());
      cur = "";
      continue;
    }
    cur += ch;
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

function ensureTable(root: Record<string, unknown>, path: readonly string[], isArrayHeader: boolean): Record<string, unknown> {
  let cursor: Record<string, unknown> = root;
  for (let i = 0; i < path.length; i++) {
    const key = path[i]!;
    const last = i === path.length - 1;
    if (last && isArrayHeader) {
      const existing = cursor[key];
      const list = Array.isArray(existing) ? existing : [];
      if (!Array.isArray(existing)) cursor[key] = list;
      const entry: Record<string, unknown> = {};
      list.push(entry);
      return entry;
    }
    const existing = cursor[key];
    if (Array.isArray(existing)) {
      const tail = existing.at(-1);
      if (!object(tail)) throw new Error(`Invalid TOML table array target: ${path.join(".")}`);
      cursor = tail;
    } else if (object(existing)) {
      cursor = existing;
    } else {
      const next: Record<string, unknown> = {};
      cursor[key] = next;
      cursor = next;
    }
  }
  return cursor;
}

export function parseHarborToml(raw: string): Record<string, unknown> {
  const root: Record<string, unknown> = {};
  let current: Record<string, unknown> = root;
  const lines = raw.replaceAll("\r\n", "\n").split("\n");
  for (let idx = 0; idx < lines.length; idx++) {
    const stripped = stripTomlComment(lines[idx]!).trim();
    if (!stripped) continue;
    if (stripped.startsWith("[[") && stripped.endsWith("]]")) {
      current = ensureTable(root, parseTomlKeyPath(stripped.slice(2, -2)), true);
      continue;
    }
    if (stripped.startsWith("[") && stripped.endsWith("]")) {
      current = ensureTable(root, parseTomlKeyPath(stripped.slice(1, -1)), false);
      continue;
    }
    const eq = stripped.indexOf("=");
    if (eq < 1) continue;
    const keyPath = parseTomlKeyPath(stripped.slice(0, eq));
    let rhs = stripped.slice(eq + 1).trim();
    // Multi-line triple-quoted string or multi-line array continuation.
    if (rhs.startsWith('"""') || rhs.startsWith("'''")) {
      const delim = rhs.slice(0, 3);
      let body = rhs.slice(3);
      if (body.endsWith(delim) && body.length >= 3) {
        body = body.slice(0, -3);
      } else {
        const chunks = [body];
        while (++idx < lines.length) {
          const line = lines[idx]!;
          const endAt = line.indexOf(delim);
          if (endAt >= 0) { chunks.push(line.slice(0, endAt)); break; }
          chunks.push(line);
        }
        body = chunks.join("\n").replace(/^\n/, "");
      }
      const target = keyPath.length > 1 ? ensureTable(current, keyPath.slice(0, -1), false) : current;
      target[keyPath.at(-1)!] = body;
      continue;
    }
    if (rhs.startsWith("[") && !rhs.endsWith("]")) {
      const chunks = [rhs];
      while (++idx < lines.length) {
        const next = stripTomlComment(lines[idx]!).trim();
        if (next) chunks.push(next);
        if (next.endsWith("]")) break;
      }
      rhs = chunks.join(" ");
    }
    const target = keyPath.length > 1 ? ensureTable(current, keyPath.slice(0, -1), false) : current;
    target[keyPath.at(-1)!] = parseTomlValue(rhs);
  }
  return root;
}

// ---------------------------------------------------------------------------------------------
// Harbor Task Specification & Discovery

export interface HarborStepSpec {
  name: string;
  instruction: string;
  setupScriptPath?: string;
  testsDir?: string;
  agentTimeoutSec?: number;
  verifierTimeoutSec?: number;
}

export interface HarborTaskSpec {
  id: string;
  taskDir: string;
  schemaVersion: string;
  metadata: Record<string, unknown>;
  steps: HarborStepSpec[];
  rewardStrategy: "final" | "mean";
  agentTimeoutSec: number;
  verifierTimeoutSec: number;
  environment: {
    dockerImage?: string;
    dockerfilePath?: string;
    contextDir: string;
    cpus: number;
    memoryMb: number;
    allowInternet: boolean;
    env: Record<string, string>;
    buildTimeoutSec: number;
  };
}

function parseMemoryMb(value: unknown, fallback = 4096): number {
  if (typeof value === "number" && Number.isFinite(value) && value > 0) return Math.round(value);
  if (typeof value === "string") {
    const match = /^\s*(\d+(?:\.\d+)?)\s*([kmgKMG]?)[bB]?\s*$/.exec(value);
    if (match) {
      const num = Number(match[1]);
      const unit = (match[2] ?? "m").toLowerCase();
      const mult = unit === "g" ? 1024 : unit === "k" ? 1 / 1024 : 1;
      return Math.max(128, Math.round(num * mult));
    }
  }
  return fallback;
}

function positiveNum(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

function parseTurnsJson(raw: string): string[] {
  const parsed = JSON.parse(raw) as unknown;
  const list = Array.isArray(parsed) ? parsed : object(parsed) && Array.isArray(parsed.turns) ? parsed.turns : undefined;
  if (!list || !list.length) throw new Error("turns.json must contain a non-empty array of turns.");
  return list.map((item, idx) => {
    if (typeof item === "string" && item.trim()) return item.trim();
    if (object(item)) {
      const text = item.prompt ?? item.instruction ?? item.content ?? item.user;
      if (typeof text === "string" && text.trim()) return text.trim();
    }
    throw new Error(`Invalid turn at index ${idx} in turns.json.`);
  });
}

export async function loadHarborTask(taskDir: string, idOverride?: string): Promise<HarborTaskSpec> {
  const dir = resolve(taskDir);
  const tomlPath = join(dir, "task.toml");
  const toml = existsSync(tomlPath) ? parseHarborToml(await readFile(tomlPath, "utf8")) : {};
  const id = idOverride ?? basename(dir);
  const schemaVersion = typeof toml.schema_version === "string" ? toml.schema_version : typeof toml.version === "string" ? toml.version : "1.0";
  const metadata = object(toml.metadata) ? toml.metadata : {};
  const agentTbl = object(toml.agent) ? toml.agent : {};
  const verifierTbl = object(toml.verifier) ? toml.verifier : {};
  const envTbl = object(toml.environment) ? toml.environment : {};
  const agentTimeoutSec = positiveNum(agentTbl.timeout_sec, 900);
  const verifierTimeoutSec = positiveNum(verifierTbl.timeout_sec, 300);
  const rewardStrategy = toml.multi_step_reward_strategy === "mean" ? "mean" : "final";

  const topTestsDir = existsSync(join(dir, "tests", "test.sh")) ? join(dir, "tests") : undefined;
  const stepsRoot = join(dir, "steps");
  const turnsJsonPath = join(dir, "environment", "turns.json");
  const steps: HarborStepSpec[] = [];

  if (existsSync(stepsRoot) && (await stat(stepsRoot)).isDirectory()) {
    const declared = Array.isArray(toml.steps) ? toml.steps.filter(object) : [];
    const stepNames = declared.length > 0
      ? declared.map((s, i) => (typeof s.name === "string" && s.name ? s.name : `step-${i + 1}`))
      : (await readdir(stepsRoot)).filter((n) => !n.startsWith(".")).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    for (let i = 0; i < stepNames.length; i++) {
      const name = stepNames[i]!;
      const stepDir = join(stepsRoot, name);
      const instruction = (await readFile(join(stepDir, "instruction.md"), "utf8")).trim();
      const setupCandidate = join(stepDir, "workdir", "setup.sh");
      const stepTestsCandidate = join(stepDir, "tests", "test.sh");
      const stepCfg = declared[i];
      const stepAgent = stepCfg && object(stepCfg.agent) ? stepCfg.agent : undefined;
      const stepVerifier = stepCfg && object(stepCfg.verifier) ? stepCfg.verifier : undefined;
      steps.push({
        name,
        instruction,
        ...(existsSync(setupCandidate) ? { setupScriptPath: setupCandidate } : {}),
        ...(existsSync(stepTestsCandidate) ? { testsDir: join(stepDir, "tests") } : {}),
        ...(stepAgent && typeof stepAgent.timeout_sec === "number" ? { agentTimeoutSec: stepAgent.timeout_sec } : {}),
        ...(stepVerifier && typeof stepVerifier.timeout_sec === "number" ? { verifierTimeoutSec: stepVerifier.timeout_sec } : {}),
      });
    }
  } else if (existsSync(turnsJsonPath)) {
    const turns = parseTurnsJson(await readFile(turnsJsonPath, "utf8"));
    for (let i = 0; i < turns.length; i++) {
      steps.push({
        name: `turn-${i + 1}`,
        instruction: turns[i]!,
        ...(i === turns.length - 1 && topTestsDir ? { testsDir: topTestsDir } : {}),
      });
    }
  } else {
    const instructionPath = join(dir, "instruction.md");
    if (!existsSync(instructionPath)) throw new Error(`Harbor task ${id} has neither instruction.md, steps/, nor environment/turns.json.`);
    const instruction = (await readFile(instructionPath, "utf8")).trim();
    steps.push({
      name: "main",
      instruction,
      ...(topTestsDir ? { testsDir: topTestsDir } : {}),
    });
  }

  if (!steps.length) throw new Error(`Harbor task ${id} contains zero executable steps.`);

  const contextDir = join(dir, "environment");
  const dockerfileCandidate = join(contextDir, "Dockerfile");
  const dockerfilePath = existsSync(dockerfileCandidate) ? dockerfileCandidate : undefined;
  const dockerImage = typeof envTbl.docker_image === "string" && envTbl.docker_image.trim()
    ? envTbl.docker_image.trim()
    : typeof envTbl.image === "string" && envTbl.image.trim()
      ? envTbl.image.trim()
      : undefined;
  if (!dockerfilePath && !dockerImage) {
    throw new Error(`Harbor task ${id} defines neither environment/Dockerfile nor [environment].docker_image.`);
  }

  const envVars: Record<string, string> = {};
  if (object(envTbl.env)) {
    for (const [k, v] of Object.entries(envTbl.env)) {
      if (v !== undefined && v !== null) envVars[k] = String(v);
    }
  }

  return {
    id,
    taskDir: dir,
    schemaVersion,
    metadata,
    steps,
    rewardStrategy,
    agentTimeoutSec,
    verifierTimeoutSec,
    environment: {
      ...(dockerImage ? { dockerImage } : {}),
      ...(dockerfilePath ? { dockerfilePath } : {}),
      contextDir,
      cpus: positiveNum(envTbl.cpus, 2),
      memoryMb: parseMemoryMb(envTbl.memory_mb ?? envTbl.memory, 4096),
      allowInternet: envTbl.allow_internet !== false,
      env: envVars,
      buildTimeoutSec: positiveNum(envTbl.build_timeout_sec, 900),
    },
  };
}

export interface HarborTaskMeta {
  suiteId?: string;
  radarAxis?: string;
}

export const HARBOR_RADAR_AXES: readonly { id: string; labelZh: string; labelEn: string }[] = [
  { id: "swe-e2e", labelZh: "端到端工程", labelEn: "SWE E2E" },
  { id: "refactor-perf", labelZh: "重构与性能", labelEn: "Refactor & Perf" },
  { id: "edit-precision", labelZh: "精确编辑", labelEn: "Edit Precision" },
  { id: "terminal-ops", labelZh: "终端与运维", labelEn: "Terminal & Ops" },
  { id: "data-db", labelZh: "数据与数据库", labelEn: "Data & DB" },
  { id: "security-policy", labelZh: "安全与合规", labelEn: "Security & Policy" },
  { id: "search-longctx", labelZh: "检索与联网", labelEn: "Search & LongCtx" },
  { id: "wish-create", labelZh: "许愿与创造", labelEn: "Wish & Create" },
];

export interface LoadedHarborProfile {
  profileId: string;
  description?: string;
  defaultK?: number;
  defaultMaxSteps?: number;
  tasks: HarborTaskSpec[];
  taskMeta: Map<string, HarborTaskMeta>;
  suiteOrder: string[];
  suiteAxes: Map<string, string>;
}

async function readSuiteRadarAxis(suiteDir: string): Promise<string | undefined> {
  const suiteJsonPath = join(suiteDir, "SUITE.json");
  if (!existsSync(suiteJsonPath)) return undefined;
  try {
    const parsed = JSON.parse(await readFile(suiteJsonPath, "utf8")) as { radar_axis?: unknown };
    return typeof parsed.radar_axis === "string" && parsed.radar_axis.trim() ? parsed.radar_axis.trim() : undefined;
  } catch {
    return undefined;
  }
}

export async function loadHarborProfileTasks(
  profilePath: string,
  tasksRoot?: string,
  options?: { includeExternalAnchors?: boolean; suites?: readonly string[] },
): Promise<LoadedHarborProfile> {
  const absProfile = resolve(profilePath);
  const raw = JSON.parse(await readFile(absProfile, "utf8")) as {
    id?: string;
    description?: string;
    default_k?: number;
    default_max_steps?: number;
    suites?: Array<{ ref?: string; weight?: number; task_ids?: string[]; external_anchor?: boolean; optional?: boolean }>;
  };
  if (!Array.isArray(raw.suites) || raw.suites.length === 0) {
    throw new Error(`Harbor profile ${absProfile} contains no suites.`);
  }
  const suitesRoot = resolve(tasksRoot ?? join(dirname(absProfile), "..", "suites"));
  const allowSuites = options?.suites?.length ? new Set(options.suites.map((s) => s.trim()).filter(Boolean)) : undefined;
  const tasks: HarborTaskSpec[] = [];
  const taskMeta = new Map<string, HarborTaskMeta>();
  const suiteOrder: string[] = [];
  const suiteAxes = new Map<string, string>();

  for (const entry of raw.suites) {
    if (entry.external_anchor && !options?.includeExternalAnchors) continue;
    const ref = String(entry.ref ?? "").trim();
    if (!ref) continue;
    const suiteId = ref.includes(":") ? ref.slice(ref.indexOf(":") + 1) : ref;
    if (allowSuites && !allowSuites.has(suiteId)) continue;
    const suiteDir = join(suitesRoot, suiteId);
    const suiteTasksDir = existsSync(join(suiteDir, "tasks")) ? join(suiteDir, "tasks") : suiteDir;
    if (!existsSync(suiteTasksDir)) {
      if (entry.optional) continue;
      throw new Error(`Suite "${suiteId}" from profile ${absProfile} not found at ${suiteTasksDir}.`);
    }
    const radarAxis = await readSuiteRadarAxis(suiteDir);
    suiteOrder.push(suiteId);
    if (radarAxis) suiteAxes.set(suiteId, radarAxis);

    const discovered = await discoverHarborTasks(suiteTasksDir);
    const byShortName = new Map<string, HarborTaskSpec>();
    for (const spec of discovered) {
      const shortName = basename(spec.taskDir);
      byShortName.set(shortName, spec);
      byShortName.set(spec.id, spec);
    }

    const selected = Array.isArray(entry.task_ids) && entry.task_ids.length > 0
      ? entry.task_ids.map((tid) => {
          const hit = byShortName.get(tid);
          if (!hit) throw new Error(`Task "${tid}" in suite "${suiteId}" not found under ${suiteTasksDir}.`);
          return { shortName: tid, spec: hit };
        })
      : discovered.map((spec) => ({ shortName: basename(spec.taskDir), spec }));

    for (const { shortName, spec } of selected) {
      const canonicalId = `${suiteId}__${shortName}`;
      const normalizedSpec: HarborTaskSpec = { ...spec, id: canonicalId };
      tasks.push(normalizedSpec);
      taskMeta.set(canonicalId, { suiteId, ...(radarAxis ? { radarAxis } : {}) });
    }
  }

  return {
    profileId: typeof raw.id === "string" && raw.id.trim() ? raw.id.trim() : basename(absProfile, ".json"),
    description: typeof raw.description === "string" ? raw.description : undefined,
    defaultK: typeof raw.default_k === "number" ? raw.default_k : undefined,
    defaultMaxSteps: typeof raw.default_max_steps === "number" ? raw.default_max_steps : undefined,
    tasks,
    taskMeta,
    suiteOrder,
    suiteAxes,
  };
}

async function inferTaskSuiteMetadata(
  tasksRoot: string,
  tasks: readonly HarborTaskSpec[],
): Promise<{ taskMeta: Map<string, HarborTaskMeta>; suiteOrder: string[]; suiteAxes: Map<string, string> }> {
  const root = resolve(tasksRoot);
  const taskMeta = new Map<string, HarborTaskMeta>();
  const suiteOrder: string[] = [];
  const suiteSeen = new Set<string>();
  const suiteAxes = new Map<string, string>();
  const axisCache = new Map<string, string | undefined>();

  for (const task of tasks) {
    const rel = relative(root, task.taskDir).split("/").filter(Boolean);
    const maybeSuite = rel.length >= 2 && (rel[1] === "tasks" || existsSync(join(root, rel[0]!, "SUITE.json")))
      ? rel[0]!
      : (existsSync(join(root, "SUITE.json")) ? basename(root) : undefined);
    if (!maybeSuite) continue;
    if (!suiteSeen.has(maybeSuite)) {
      suiteSeen.add(maybeSuite);
      suiteOrder.push(maybeSuite);
    }
    if (!axisCache.has(maybeSuite)) {
      const suiteDir = existsSync(join(root, maybeSuite, "SUITE.json")) ? join(root, maybeSuite) : root;
      const axis = await readSuiteRadarAxis(suiteDir);
      axisCache.set(maybeSuite, axis);
      if (axis) suiteAxes.set(maybeSuite, axis);
    }
    const radarAxis = axisCache.get(maybeSuite);
    taskMeta.set(task.id, { suiteId: maybeSuite, ...(radarAxis ? { radarAxis } : {}) });
  }
  return { taskMeta, suiteOrder, suiteAxes };
}

export function parseIrwkvMetricsText(
  metricsText: string,
  modelName: string,
): { promptTokens: number; generationTokens: number } | undefined {
  const needle = `model_name="${modelName}"`;
  let promptTokens = 0;
  let generationTokens = 0;
  let matched = false;
  for (const rawLine of metricsText.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || !line.includes(needle)) continue;
    const isPrompt = line.startsWith("irwkv:prompt_tokens_total{");
    const isGen = line.startsWith("irwkv:generation_tokens_total{");
    if (!isPrompt && !isGen) continue;
    const parts = line.split(/\s+/);
    const val = Number(parts.at(-1));
    if (!Number.isFinite(val)) continue;
    matched = true;
    if (isPrompt) promptTokens += val;
    else generationTokens += val;
  }
  return matched ? { promptTokens, generationTokens } : undefined;
}

async function sampleIrwkvMetrics(
  endpoints: readonly string[],
  modelName: string,
  fetcher: typeof fetch = fetch,
): Promise<{ timestampMs: number; promptTokens: number; generationTokens: number } | undefined> {
  const origins = [...new Set(endpoints.map((ep) => irwkvOriginUrl(ep)))];
  let promptTokens = 0;
  let generationTokens = 0;
  let anyMatched = false;
  for (const origin of origins) {
    try {
      const resp = await fetcher(`${origin}/metrics`, { signal: AbortSignal.timeout(5000) });
      if (!resp.ok) continue;
      const parsed = parseIrwkvMetricsText(await resp.text(), modelName);
      if (!parsed) continue;
      anyMatched = true;
      promptTokens += parsed.promptTokens;
      generationTokens += parsed.generationTokens;
    } catch { /* metrics sampling is best-effort */ }
  }
  return anyMatched ? { timestampMs: Date.now(), promptTokens, generationTokens } : undefined;
}

export async function discoverHarborTasks(tasksRoot: string): Promise<HarborTaskSpec[]> {
  const root = resolve(tasksRoot);
  if (existsSync(join(root, "task.toml")) || existsSync(join(root, "instruction.md"))) {
    return [await loadHarborTask(root)];
  }
  const found: { id: string; dir: string }[] = [];
  const walk = async (dir: string, prefix: string, depth: number): Promise<void> => {
    if (depth > 4) return;
    const entries = (await readdir(dir, { withFileTypes: true })).sort((a, b) => byCodePoint(a.name, b.name));
    for (const entry of entries) {
      if (!entry.isDirectory() || entry.name.startsWith(".") || entry.name.startsWith("_")) continue;
      const full = join(dir, entry.name);
      const rel = prefix ? `${prefix}__${entry.name}` : entry.name;
      if (existsSync(join(full, "task.toml")) || existsSync(join(full, "instruction.md"))) {
        found.push({ id: rel, dir: full });
      } else {
        await walk(full, rel, depth + 1);
      }
    }
  };
  await walk(root, "", 0);
  const specs: HarborTaskSpec[] = [];
  for (const item of found) specs.push(await loadHarborTask(item.dir, item.id));
  return specs;
}

// ---------------------------------------------------------------------------------------------
// Deduplicated Image Building ("Build-Once, Run-Only")

export interface SplitDockerfileResult {
  baseDockerfile: string;
  copiesWorkspaceOnly: boolean;
  runsInitScript?: boolean;
}

function logicalDockerfileInstructions(normalized: string): { rawLines: string[]; joined: string }[] {
  const out: { rawLines: string[]; joined: string }[] = [];
  const lines = normalized.split("\n");
  let buf: string[] = [];
  let rawBuf: string[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!buf.length && (!trimmed || trimmed.startsWith("#"))) continue;
    rawBuf.push(line);
    if (trimmed.startsWith("#")) continue;
    if (trimmed.endsWith("\\")) {
      buf.push(trimmed.slice(0, -1).trimEnd());
    } else {
      buf.push(trimmed);
      out.push({ rawLines: rawBuf, joined: buf.join(" ") });
      buf = [];
      rawBuf = [];
    }
  }
  if (buf.length) out.push({ rawLines: rawBuf, joined: buf.join(" ") });
  return out;
}

const IGNORABLE_RAE_METADATA_COPY = /^COPY(?:\s+--chown=\S+)?\s+(?:turns\.json|web\.json)\s+\/rae\/(?:turns\.json|web\.json)\s*$/i;
const IGNORABLE_HARBOR_MKDIR = /^RUN\s+mkdir\s+-p(?:\s+(?:\/tests|\/logs(?:\/(?:agent|verifier))?))+\s*$/i;

function isWorkspaceCopyInstruction(joined: string, workdir: string): boolean {
  const m = /^COPY(?:\s+--chown=\S+)?\s+workspace\/?\s+(\S+)\s*$/i.exec(joined);
  if (!m) return false;
  const dest = m[1]!;
  if (dest === "." || dest === "./") return true;
  const norm = (p: string) => p.replace(/\/+$/, "") || "/";
  return norm(dest) === norm(workdir);
}

/**
 * Identifies Dockerfiles that either have zero COPY/ADD instructions or only a trailing
 * `COPY workspace/ /app/` (or `COPY workspace/ ./` matching `WORKDIR`, plus optional
 * `/rae/{turns,web}.json` copies and harmless `RUN mkdir -p /tests /logs/verifier`),
 * allowing hundreds of tasks to share a single cached base image while seeding cwd at startup.
 */
export function splitReusableDockerfile(dockerfileText: string): SplitDockerfileResult | undefined {
  const normalized = dockerfileText.replaceAll("\r\n", "\n");
  const instructions = logicalDockerfileInstructions(normalized).filter((inst) => !IGNORABLE_RAE_METADATA_COPY.test(inst.joined));
  while (instructions.length > 0 && IGNORABLE_HARBOR_MKDIR.test(instructions.at(-1)!.joined)) {
    instructions.pop();
  }
  const copyIndices: number[] = [];
  let workdir = "/app";
  for (let i = 0; i < instructions.length; i++) {
    const joined = instructions[i]!.joined;
    const wd = /^WORKDIR\s+(\S+)\s*$/i.exec(joined);
    if (wd) workdir = wd[1]!;
    if (/^(?:COPY|ADD)\s+/i.test(joined)) copyIndices.push(i);
  }
  if (copyIndices.length === 0) {
    const kept = instructions.flatMap((inst) => inst.rawLines).join("\n").trimEnd() + "\n";
    return { baseDockerfile: kept, copiesWorkspaceOnly: false };
  }
  if (copyIndices.length === 1) {
    const ci = copyIndices[0]!;
    const trailing = instructions.slice(ci + 1);
    const trailingPureMeta = trailing.every((inst) => /^(?:ENV|LABEL)\s+/i.test(inst.joined));
    if (trailingPureMeta && isWorkspaceCopyInstruction(instructions[ci]!.joined, workdir)) {
      const kept = [...instructions.slice(0, ci), ...trailing].flatMap((inst) => inst.rawLines).join("\n").trimEnd() + "\n";
      return { baseDockerfile: kept, copiesWorkspaceOnly: true };
    }
  }
  if (
    copyIndices.length === 2
    && copyIndices[0] === instructions.length - 3
    && copyIndices[1] === instructions.length - 2
    && isWorkspaceCopyInstruction(instructions[copyIndices[0]!]!.joined, workdir)
    && /^COPY(?:\s+--chown=\S+)?\s+init\.sh\s+\/tmp\/_?init\.sh\s*$/i.test(instructions[copyIndices[1]!]!.joined)
    && /^RUN\s+bash\s+\/tmp\/_?init\.sh\s*&&\s*rm\s+-f\s+\/tmp\/_?init\.sh\s*$/i.test(instructions.at(-1)!.joined)
  ) {
    const kept = instructions.slice(0, -3).flatMap((inst) => inst.rawLines).join("\n").trimEnd() + "\n";
    return { baseDockerfile: kept, copiesWorkspaceOnly: true, runsInitScript: true };
  }
  return undefined;
}

export function dockerProxyBuildArgs(env: NodeJS.ProcessEnv = process.env): string[] {
  const args: string[] = [];
  const pairs: readonly [string, string][] = [
    ["HTTP_PROXY", "http_proxy"],
    ["HTTPS_PROXY", "https_proxy"],
    ["NO_PROXY", "no_proxy"],
  ];
  for (const [upper, lower] of pairs) {
    const uVal = env[upper]?.trim();
    const lVal = env[lower]?.trim();
    const resolvedUpper = uVal || lVal;
    const resolvedLower = lVal || uVal;
    if (resolvedUpper) args.push("--build-arg", `${upper}=${resolvedUpper}`);
    if (resolvedLower) args.push("--build-arg", `${lower}=${resolvedLower}`);
  }
  return args;
}

async function hashDirectoryManifest(dir: string): Promise<string> {
  const hash = createHash("sha256");
  const walk = async (current: string, relPrefix: string): Promise<void> => {
    let entries;
    try { entries = await readdir(current, { withFileTypes: true }); } catch { return; }
    entries.sort((a, b) => byCodePoint(a.name, b.name));
    for (const entry of entries) {
      if ((entry.name === "turns.json" || entry.name === "web.json") && relPrefix === "") continue;
      const full = join(current, entry.name);
      const rel = relPrefix ? `${relPrefix}/${entry.name}` : entry.name;
      if (entry.isDirectory()) {
        hash.update(`D:${rel}\n`);
        await walk(full, rel);
      } else if (entry.isFile()) {
        const content = await readFile(full);
        const fileSha = createHash("sha256").update(content).digest("hex");
        hash.update(`F:${rel}:${fileSha}\n`);
      }
    }
  };
  await walk(dir, "");
  return hash.digest("hex");
}

export interface PreparedTaskImage {
  imageTag: string;
  seedWorkspaceDir?: string;
  seedInitScriptPath?: string;
  isContextSpecific: boolean;
}

function runProcess(
  command: string,
  args: readonly string[],
  options: { timeoutMs?: number; input?: string | Buffer; signal?: AbortSignal; env?: NodeJS.ProcessEnv; onData?: (chunk: Buffer) => void } = {},
): Promise<{ exitCode: number; stdout: Buffer; stderr: Buffer }> {
  if (options.signal?.aborted) return Promise.reject(new Error(`${command} aborted.`));
  return new Promise((accept, reject) => {
    const child = spawn(command, [...args], {
      stdio: "pipe",
      env: options.env ?? process.env,
    });
    const stdout: Buffer[] = [], stderr: Buffer[] = [];
    let total = 0, failed: Error | undefined, settled = false;
    const finish = (fn: () => void) => {
      if (settled) return;
      settled = true;
      if (timer) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
      fn();
    };
    const stop = (reason: string) => {
      failed ??= new Error(reason);
      try { child.kill("SIGKILL"); } catch { /* exited */ }
    };
    const onAbort = () => stop(`${command} aborted.`);
    const timer = options.timeoutMs ? setTimeout(() => stop(`${command} timed out after ${options.timeoutMs}ms.`), options.timeoutMs) : undefined;
    options.signal?.addEventListener("abort", onAbort, { once: true });
    const collect = (bufs: Buffer[], chunk: Buffer) => {
      total += chunk.length;
      if (total > 32 * 1024 * 1024) { stop(`${command} output exceeded 32 MiB.`); return; }
      bufs.push(chunk);
      options.onData?.(chunk);
    };
    child.stdout.on("data", (c: Buffer) => collect(stdout, c));
    child.stderr.on("data", (c: Buffer) => collect(stderr, c));
    child.once("error", (err) => {
      failed = err;
      finish(() => reject(err));
    });
    child.stdin.on("error", () => {});
    child.stdin.end(options.input);
    child.once("close", (code) => {
      finish(() => {
        if (failed) reject(failed);
        else accept({ exitCode: code ?? 137, stdout: Buffer.concat(stdout), stderr: Buffer.concat(stderr) });
      });
    });
  });
}

export function isTransientDockerNetworkError(message: string): boolean {
  return /\bEOF\b|unexpected EOF|TLS handshake|i\/o timeout|timed out|Temporary failure|Connection reset|fix-missing|InRelease|502 Bad Gateway|503 Service|504 Gateway|toomanyrequests|proxyconnect/i.test(message);
}

const DOCKER_LOCK_STALE_MS = 30 * 60_000;

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === "EPERM";
  }
}

/**
 * Cross-process atomic directory lock so parallel `rwkv-pi harbor` processes (e.g. 4 models
 * running the same benchmark wave) serialize `docker pull` / `docker build` for the same tag.
 */
export async function withDockerImageLock<T>(
  lockKey: string,
  fn: () => Promise<T>,
  lockRoot = join(tmpdir(), "rwkv-harbor-img-locks"),
): Promise<T> {
  await mkdir(lockRoot, { recursive: true });
  const lockDir = join(lockRoot, createHash("sha256").update(lockKey).digest("hex").slice(0, 16));
  const pidPath = join(lockDir, "pid");
  const deadline = Date.now() + 25 * 60_000;
  let acquired = false;
  while (!acquired) {
    try {
      await mkdir(lockDir);
      await writeFile(pidPath, `${process.pid}\n`, "utf8").catch(() => {});
      acquired = true;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err;
      let stale = false;
      try {
        const info = await stat(lockDir);
        const ageMs = Date.now() - info.mtimeMs;
        if (ageMs > DOCKER_LOCK_STALE_MS) {
          stale = true;
        } else if (ageMs > 2_000) {
          const rawPid = await readFile(pidPath, "utf8").catch(() => "");
          const ownerPid = Number.parseInt(rawPid.trim(), 10);
          if (ownerPid > 0 && !isPidAlive(ownerPid)) stale = true;
        }
      } catch {
        // Lock directory disappeared between mkdir and stat; retry immediately.
        continue;
      }
      if (stale) {
        await rm(lockDir, { recursive: true, force: true }).catch(() => {});
        continue;
      }
      if (Date.now() >= deadline) {
        throw new Error(`Timed out waiting for Docker image lock: ${lockKey}`);
      }
      await new Promise((r) => setTimeout(r, 500));
    }
  }
  try {
    return await fn();
  } finally {
    await rm(lockDir, { recursive: true, force: true }).catch(() => {});
  }
}

async function runDockerImageCommand(
  args: readonly string[],
  timeoutMs: number,
  errorLabel: string,
  maxAttempts = 2,
): Promise<void> {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const res = await runProcess("docker", args, { timeoutMs });
      if (res.exitCode === 0) return;
      const tail = (res.stdout.toString() + res.stderr.toString()).slice(-1200);
      if (attempt < maxAttempts && isTransientDockerNetworkError(tail)) {
        await new Promise((r) => setTimeout(r, 5_000 * attempt));
        continue;
      }
      throw new Error(`${errorLabel}: ${tail}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (attempt < maxAttempts && isTransientDockerNetworkError(msg)) {
        await new Promise((r) => setTimeout(r, 5_000 * attempt));
        continue;
      }
      throw err;
    }
  }
}

export class HarborImageCache {
  private readonly inFlight = new Map<string, Promise<string>>();
  private readonly remainingRefs = new Map<string, number>();
  private readonly imageRefs = new Map<string, number>();

  registerPlannedTasks(tasks: readonly { task: HarborTaskSpec; count: number }[]): void {
    for (const { task, count } of tasks) {
      this.remainingRefs.set(task.id, (this.remainingRefs.get(task.id) ?? 0) + count);
    }
  }

  async prepare(task: HarborTaskSpec): Promise<PreparedTaskImage> {
    const wsCandidate = join(task.environment.contextDir, "workspace");
    const hasWorkspaceDir = existsSync(wsCandidate);

    if (task.environment.dockerImage && (!task.environment.dockerfilePath || !hasWorkspaceDir)) {
      const imageTag = task.environment.dockerImage;
      const pullTimeoutMs = Math.max(task.environment.buildTimeoutSec, 1200) * 1000;
      const pullOrInspect = () => this.once(imageTag, () => withDockerImageLock(`img:${imageTag}`, async () => {
        const inspect = await runProcess("docker", ["image", "inspect", imageTag], { timeoutMs: 30_000 });
        if (inspect.exitCode !== 0) {
          await runDockerImageCommand(["pull", imageTag], pullTimeoutMs, `Failed to pull ${imageTag}`);
        }
        return imageTag;
      }));
      if (!task.environment.dockerfilePath) {
        await pullOrInspect();
        return { imageTag, isContextSpecific: false };
      }
      // Official Harbor v1.0 tasks (e.g. Terminal-Bench 2.0, SWE-bench Verified) declare a prebuilt
      // docker_image alongside the archival Dockerfile. Prefer inspecting/pulling docker_image first,
      // and fall back to building the Dockerfile only if the image tag is unavailable remotely.
      const prebuiltOk = await pullOrInspect().then(() => true, () => false);
      if (prebuiltOk) {
        return { imageTag, isContextSpecific: false };
      }
    }

    const proxyBuildArgs = dockerProxyBuildArgs();
    const dockerfileRaw = await readFile(task.environment.dockerfilePath!, "utf8");
    const split = splitReusableDockerfile(dockerfileRaw);
    if (split) {
      const initCandidate = join(task.environment.contextDir, "init.sh");
      const seed = {
        ...(split.copiesWorkspaceOnly && hasWorkspaceDir ? { seedWorkspaceDir: wsCandidate } : {}),
        ...(split.runsInitScript && existsSync(initCandidate) ? { seedInitScriptPath: initCandidate } : {}),
      };
      if (task.environment.dockerImage) {
        const preferredTag = task.environment.dockerImage;
        const localOk = await this.once(`local:${preferredTag}`, async () => {
          const inspect = await runProcess("docker", ["image", "inspect", preferredTag], { timeoutMs: 15_000 });
          if (inspect.exitCode !== 0) throw new Error("missing");
          return preferredTag;
        }).then(() => true, () => false);
        if (localOk) {
          return { imageTag: preferredTag, ...seed, isContextSpecific: false };
        }
      }
      const digest = createHash("sha256").update(split.baseDockerfile).digest("hex").slice(0, 12);
      const imageTag = `rwkv-pi-harbor-cache:${digest}`;
      await this.once(imageTag, () => withDockerImageLock(`img:${imageTag}`, async () => {
        const inspect = await runProcess("docker", ["image", "inspect", imageTag], { timeoutMs: 30_000 });
        if (inspect.exitCode === 0) return imageTag;
        const emptyCtx = await mkdtemp(join(tmpdir(), "rwkv-harbor-base-"));
        try {
          const dfPath = join(emptyCtx, "Dockerfile");
          await writeFile(dfPath, split.baseDockerfile, "utf8");
          await runDockerImageCommand(
            ["build", "--network", "host", ...proxyBuildArgs, "-t", imageTag, "-f", dfPath, emptyCtx],
            task.environment.buildTimeoutSec * 1000,
            `Docker base build failed (${imageTag})`,
          );
          return imageTag;
        } finally {
          await rm(emptyCtx, { recursive: true, force: true });
        }
      }));
      return {
        imageTag,
        ...seed,
        isContextSpecific: false,
      };
    }

    const ctxHash = await hashDirectoryManifest(task.environment.contextDir);
    const digest = createHash("sha256").update(dockerfileRaw).update("\0").update(ctxHash).digest("hex").slice(0, 12);
    const imageTag = `rwkv-pi-harbor-ctx:${digest}`;
    await this.once(imageTag, () => withDockerImageLock(`img:${imageTag}`, async () => {
      const inspect = await runProcess("docker", ["image", "inspect", imageTag], { timeoutMs: 30_000 });
      if (inspect.exitCode === 0) return imageTag;
      await runDockerImageCommand(
        ["build", "--network", "host", ...proxyBuildArgs, "-t", imageTag, "-f", task.environment.dockerfilePath!, task.environment.contextDir],
        task.environment.buildTimeoutSec * 1000,
        `Docker context build failed (${task.id})`,
      );
      return imageTag;
    }));
    this.imageRefs.set(imageTag, (this.imageRefs.get(imageTag) ?? 0) + 1);
    return { imageTag, isContextSpecific: true };
  }

  async release(task: HarborTaskSpec, prepared: PreparedTaskImage, cleanupContextImages = false): Promise<void> {
    const left = (this.remainingRefs.get(task.id) ?? 1) - 1;
    this.remainingRefs.set(task.id, Math.max(0, left));
    let imageLeft = left;
    if (prepared.isContextSpecific) {
      imageLeft = Math.max(0, (this.imageRefs.get(prepared.imageTag) ?? 1) - 1);
      this.imageRefs.set(prepared.imageTag, imageLeft);
    }
    if (cleanupContextImages && prepared.isContextSpecific && left <= 0 && imageLeft <= 0) {
      // Delete inFlight entry synchronously BEFORE removing the image under cross-process lock.
      this.inFlight.delete(prepared.imageTag);
      await withDockerImageLock(`img:${prepared.imageTag}`, async () => {
        await runProcess("docker", ["image", "rm", "-f", prepared.imageTag], { timeoutMs: 30_000 }).catch(() => {});
      }).catch(() => {});
    }
  }

  private once(key: string, fn: () => Promise<string>): Promise<string> {
    const existing = this.inFlight.get(key);
    if (existing) return existing;
    const promise = fn().catch((err) => {
      this.inFlight.delete(key);
      throw err;
    });
    this.inFlight.set(key, promise);
    return promise;
  }
}

// ---------------------------------------------------------------------------------------------
// Endpoint Pool with Least-In-Flight Load Balancing & Sticky Session Affinity

export interface EndpointLease {
  endpoint: string;
  sessionId: string;
  release: () => void;
  reportSuccess: () => void;
  reportFailure: () => void;
}

export class EndpointPool {
  private readonly endpoints: string[];
  private readonly active: number[];
  private readonly consecutiveFailures: number[];
  private readonly cooldownUntil: number[];
  private rrCursor = 0;

  constructor(rawEndpoints: readonly string[], env: NodeJS.ProcessEnv = process.env) {
    const cleaned = rawEndpoints.map((e) => e.trim()).filter(Boolean);
    if (!cleaned.length) throw new Error("At least one RWKV endpoint URL is required.");
    this.endpoints = cleaned.map((url) => readConfig({ ...env, RWKV_BASE_URL: url }).baseUrl);
    this.active = this.endpoints.map(() => 0);
    this.consecutiveFailures = this.endpoints.map(() => 0);
    this.cooldownUntil = this.endpoints.map(() => 0);
  }

  get size(): number {
    return this.endpoints.length;
  }

  reportSuccess(endpoint: string): void {
    const idx = this.endpoints.indexOf(endpoint);
    if (idx < 0) return;
    this.reportSuccessAt(idx);
  }

  reportFailure(endpoint: string): void {
    const idx = this.endpoints.indexOf(endpoint);
    if (idx < 0) return;
    this.reportFailureAt(idx);
  }

  private reportSuccessAt(idx: number): void {
    this.consecutiveFailures[idx] = 0;
    this.cooldownUntil[idx] = 0;
  }

  private reportFailureAt(idx: number): void {
    const fails = (this.consecutiveFailures[idx] ?? 0) + 1;
    this.consecutiveFailures[idx] = fails;
    // Circuit breaker: open after 2 consecutive infra failures with exponential cooldown (5s .. 60s).
    if (fails >= 2) {
      const backoffMs = Math.min(60_000, 5_000 * (2 ** Math.min(4, fails - 2)));
      this.cooldownUntil[idx] = Date.now() + backoffMs;
    }
  }

  acquire(trialId: string): EndpointLease {
    const now = Date.now();
    // Prefer healthy endpoints (cooldown expired); if all endpoints are open-circuit, pick the one closest to recovery.
    const healthyIndices: number[] = [];
    for (let offset = 0; offset < this.endpoints.length; offset++) {
      const idx = (this.rrCursor + offset) % this.endpoints.length;
      if ((this.cooldownUntil[idx] ?? 0) <= now) healthyIndices.push(idx);
    }
    const candidates = healthyIndices.length > 0
      ? healthyIndices
      : this.endpoints.map((_, i) => (this.rrCursor + i) % this.endpoints.length)
          .sort((a, b) => (this.cooldownUntil[a] ?? 0) - (this.cooldownUntil[b] ?? 0));

    let bestIdx = candidates[0]!;
    let bestLoad = this.active[bestIdx]!;
    for (let i = 1; i < candidates.length; i++) {
      const idx = candidates[i]!;
      const load = this.active[idx]!;
      if (load < bestLoad) {
        bestIdx = idx;
        bestLoad = load;
      }
    }
    this.rrCursor = (bestIdx + 1) % this.endpoints.length;
    this.active[bestIdx] = bestLoad + 1;
    let released = false;
    const endpoint = this.endpoints[bestIdx]!;
    const safeId = trialId.replace(/[^A-Za-z0-9_.-]/g, "_").slice(0, 64);
    const sessionId = `harbor-${safeId}-${randomUUID().slice(0, 8)}`;
    return {
      endpoint,
      sessionId,
      reportSuccess: () => this.reportSuccessAt(bestIdx),
      reportFailure: () => this.reportFailureAt(bestIdx),
      release: () => {
        if (released) return;
        released = true;
        this.active[bestIdx] = Math.max(0, (this.active[bestIdx] ?? 1) - 1);
      },
    };
  }
}

// ---------------------------------------------------------------------------------------------
// Persistent Docker Sandbox (1 Container per Trial, Pure POSIX Tools, Zero Host Node Mounts)

export interface HarborSandboxExecOptions {
  cwd?: string;
  env?: Record<string, string>;
  signal?: AbortSignal;
  timeoutMs?: number;
  onData?: (data: Buffer) => void;
  input?: string | Buffer;
}

export interface HarborSandbox {
  readonly cwd: string;
  readonly fs: WorkspaceFs;
  tools(names: readonly PiToolName[]): ToolDefinition[];
  exec(argv: readonly string[], options?: HarborSandboxExecOptions): Promise<{ exitCode: number; stdout: Buffer; stderr: Buffer }>;
  writeFile(path: string, content: string | Buffer): Promise<void>;
  readFile(path: string): Promise<Buffer>;
  uploadDir(hostSrcDir: string, containerDestDir: string): Promise<void>;
  downloadFile(containerPath: string): Promise<Buffer | undefined>;
  close(): Promise<void>;
}

const POSIX_READDIR_SH = `cd -- "$1" || exit 1
for f in * .[!.]* ..?*; do
  [ -e "$f" ] || [ -L "$f" ] || continue
  if [ -d "$f" ]; then printf '1%s\\0' "$f"; else printf '0%s\\0' "$f"; fi
done`;

const POSIX_LIST_FILES_SH = `cd -- "$1" 2>/dev/null || exit 0
find . \\( -name .git -o -name node_modules -o -name .venv -o -name venv -o -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache \\) -prune -o -type f -print 2>/dev/null`;

const POSIX_KILL_EXEC_SH = `for pass in 1 2; do
  for p in /proc/[0-9]*; do
    [ -r "$p/environ" ] || continue
    if tr '\\0' '\\n' < "$p/environ" 2>/dev/null | grep -qxF "RWKV_EXEC_ID=$1"; then
      pid="\${p#/proc/}"
      [ "$pid" != "$$" ] && kill -9 "$pid" 2>/dev/null || true
    fi
  done
  [ "$pass" = "1" ] && sleep 0.2
done`;

const POSIX_CLEAN_DPKG_LOCK_SH = `if [ -e /var/lib/dpkg/lock-frontend ] || [ -e /var/lib/dpkg/lock ]; then
  for p in /proc/[0-9]*; do
    [ -r "$p/comm" ] || continue
    comm="$(cat "$p/comm" 2>/dev/null || true)"
    case "$comm" in
      apt|apt-get|dpkg|dpkg-deb|debconf*|frontend)
        pid="\${p#/proc/}"
        [ "$pid" != "$$" ] && kill -9 "$pid" 2>/dev/null || true
        ;;
    esac
  done
  rm -f /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/cache/apt/archives/lock /var/lib/apt/lists/lock 2>/dev/null || true
  if command -v dpkg >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive dpkg --configure -a >/dev/null 2>&1 || true
  fi
fi`;

export interface DockerSandboxStartOptions {
  imageTag: string;
  seedWorkspaceDir?: string;
  seedInitScriptPath?: string;
  cpus: number;
  memoryMb: number;
  networkMode: "bridge" | "none" | "host";
  env: Record<string, string>;
  lifetimeSec: number;
}

const activeHarborContainers = new Set<string>();
let harborSignalHandlersInstalled = false;

function registerHarborContainer(containerName: string): void {
  activeHarborContainers.add(containerName);
  if (harborSignalHandlersInstalled) return;
  harborSignalHandlersInstalled = true;
  const cleanupAndExit = (signal: NodeJS.Signals) => {
    const names = [...activeHarborContainers];
    activeHarborContainers.clear();
    if (names.length > 0) {
      const child = spawn("docker", ["rm", "-f", ...names], { stdio: "ignore", detached: true });
      child.unref();
    }
    process.exit(signal === "SIGINT" ? 130 : 143);
  };
  process.once("SIGINT", cleanupAndExit);
  process.once("SIGTERM", cleanupAndExit);
}

export class PersistentDockerSandbox implements HarborSandbox {
  readonly cwd: string;
  private closed = false;

  private constructor(
    private readonly containerName: string,
    cwd: string,
    private readonly hasBash: boolean,
  ) {
    this.cwd = cwd;
    registerHarborContainer(containerName);
  }

  static async start(options: DockerSandboxStartOptions): Promise<PersistentDockerSandbox> {
    const inspect = await runProcess("docker", ["image", "inspect", "--format", "{{.Config.WorkingDir}}", options.imageTag], { timeoutMs: 15_000 });
    const configuredWorkdir = inspect.exitCode === 0 ? inspect.stdout.toString().trim() : "";
    const cwd = configuredWorkdir && configuredWorkdir !== "/" ? configuredWorkdir : "/app";
    const containerName = `rwkv-pi-harbor-${randomUUID()}`;
    const args = [
      "run", "-d", "--rm", "--init",
      "--name", containerName,
      "--network", options.networkMode,
      "--cpus", String(options.cpus),
      "--memory", `${options.memoryMb}m`,
      "--pids-limit", "1024",
      "-e", "DEBIAN_FRONTEND=noninteractive",
    ];
    for (const [k, v] of Object.entries(options.env)) {
      args.push("-e", `${k}=${v}`);
    }
    args.push(
      "--entrypoint", "/bin/sh",
      options.imageTag,
      "-c",
      `mkdir -p -- "$1" /logs/agent /logs/verifier && exec sleep ${Math.max(60, Math.ceil(options.lifetimeSec))}`,
      "sh",
      cwd,
    );
    const started = await runProcess("docker", args, { timeoutMs: 60_000 });
    if (started.exitCode !== 0) {
      await runProcess("docker", ["rm", "-f", containerName], { timeoutMs: 15_000 }).catch(() => {});
      throw new Error(`Failed to start Docker container (${options.imageTag}): ${started.stderr.toString().trim()}`);
    }
    try {
      const probe = await runProcess("docker", ["exec", containerName, "/bin/sh", "-c", "mkdir -p -- \"$1\" /logs/agent /logs/verifier && rm -rf /rae /tests && ([ \"$1\" = /workspace ] || [ -e /workspace ] || ln -s -- \"$1\" /workspace 2>/dev/null || true) && if [ -x /bin/bash ]; then printf bash; else printf sh; fi", "sh", cwd], { timeoutMs: 20_000 });
      if (probe.exitCode !== 0) {
        throw new Error(`Container probe failed: ${probe.stderr.toString().trim()}`);
      }
      const sandbox = new PersistentDockerSandbox(containerName, cwd, probe.stdout.toString().trim() === "bash");
      if (options.seedWorkspaceDir) {
        await sandbox.uploadDir(options.seedWorkspaceDir, cwd);
      }
      if (options.seedInitScriptPath) {
        const initScript = await readFile(options.seedInitScriptPath);
        await sandbox.writeFile("/tmp/_init.sh", initScript);
        const initRes = await sandbox.exec(["/bin/bash", "/tmp/_init.sh"], { cwd, timeoutMs: 60_000 });
        await sandbox.exec(["/bin/sh", "-c", "rm -f /tmp/_init.sh"], { timeoutMs: 5_000 });
        if (initRes.exitCode !== 0) {
          throw new Error(`Container init.sh failed: ${(initRes.stdout.toString() + initRes.stderr.toString()).slice(-800)}`);
        }
      }
      await sandbox.exec(["/bin/sh", "-c", 'rm -rf /rae /tests "$1/turns.json" "$1/web.json"', "sh", cwd], { timeoutMs: 10_000 });
      return sandbox;
    } catch (error) {
      await runProcess("docker", ["rm", "-f", containerName], { timeoutMs: 15_000 }).catch(() => {});
      throw error;
    }
  }

  async exec(argv: readonly string[], options: HarborSandboxExecOptions = {}): Promise<{ exitCode: number; stdout: Buffer; stderr: Buffer }> {
    if (this.closed) throw new Error("Sandbox container is already closed.");
    const execId = randomUUID();
    const args = ["exec", "-i", "-w", options.cwd ?? this.cwd, "-e", `RWKV_EXEC_ID=${execId}`];
    if (options.env) {
      for (const [k, v] of Object.entries(options.env)) args.push("-e", `${k}=${v}`);
    }
    args.push(this.containerName, ...argv);
    try {
      return await runProcess("docker", args, {
        timeoutMs: options.timeoutMs ?? 60_000,
        signal: options.signal,
        input: options.input,
        onData: options.onData,
      });
    } catch (error) {
      if (!this.closed) {
        await runProcess("docker", ["exec", this.containerName, "/bin/sh", "-c", POSIX_KILL_EXEC_SH, "sh", execId], { timeoutMs: 5_000 }).catch(() => {});
      }
      throw error;
    }
  }

  private async checked(argv: readonly string[], input?: string | Buffer): Promise<Buffer> {
    const res = await this.exec(argv, { input, timeoutMs: 30_000 });
    if (res.exitCode !== 0) throw new Error(res.stderr.toString() || `Container command exited ${res.exitCode}.`);
    return res.stdout;
  }

  readFile = (path: string): Promise<Buffer> =>
    this.checked(["/bin/sh", "-c", 'cat -- "$1"', "sh", path]);

  writeFile = async (path: string, content: string | Buffer): Promise<void> => {
    await this.checked(["/bin/sh", "-c", 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"', "sh", path], content);
  };

  private access = async (path: string): Promise<void> => {
    await this.checked(["/bin/sh", "-c", 'test -e "$1"', "sh", path]);
  };

  private mkdir = async (path: string): Promise<void> => {
    await this.checked(["/bin/sh", "-c", 'mkdir -p -- "$1"', "sh", path]);
  };

  private exists = async (path: string): Promise<boolean> => {
    const res = await this.exec(["/bin/sh", "-c", 'test -e "$1"', "sh", path], { timeoutMs: 15_000 });
    return res.exitCode === 0;
  };

  private isDirectory = async (path: string): Promise<boolean> => {
    const res = await this.exec(["/bin/sh", "-c", 'test -d "$1"', "sh", path], { timeoutMs: 15_000 });
    return res.exitCode === 0;
  };

  private readdirWithTypes = async (path: string): Promise<{ names: string[]; dirMap: Map<string, boolean> }> => {
    const out = await this.checked(["/bin/sh", "-c", POSIX_READDIR_SH, "sh", path]);
    const parts = out.toString("utf8").split("\0").filter(Boolean);
    const dirMap = new Map<string, boolean>();
    const names: string[] = [];
    for (const entry of parts) {
      const isDir = entry[0] === "1";
      const name = entry.slice(1);
      dirMap.set(posix.join(path, name), isDir);
      names.push(name);
    }
    return { names, dirMap };
  };

  private listFiles = async (root: string): Promise<string[]> => {
    const out = await this.checked(["/bin/sh", "-c", POSIX_LIST_FILES_SH, "sh", root]);
    return out
      .toString("utf8")
      .split("\n")
      .map((line) => line.replace(/^\.\//, "").trim())
      .filter(Boolean)
      .sort(byCodePoint)
      .slice(0, MAX_LISTED_FILES);
  };

  readonly fs: WorkspaceFs = {
    readFile: (path) => this.readFile(path),
    writeFile: (path, content) => this.writeFile(path, content),
    exists: (path) => this.exists(path),
    listFiles: (root) => this.listFiles(root),
  };

  async uploadDir(hostSrcDir: string, containerDestDir: string): Promise<void> {
    await this.mkdir(containerDestDir);
    const cp = await runProcess("docker", ["cp", `${resolve(hostSrcDir)}/.`, `${this.containerName}:${containerDestDir}`], { timeoutMs: 60_000 });
    if (cp.exitCode !== 0) throw new Error(`docker cp upload failed: ${cp.stderr.toString().trim()}`);
  }

  async downloadFile(containerPath: string): Promise<Buffer | undefined> {
    if (!(await this.exists(containerPath))) return undefined;
    return this.readFile(containerPath);
  }

  tools(names: readonly PiToolName[] = DEFAULT_PI_TOOLS): ToolDefinition[] {
    const shellArgv = (command: string) =>
      this.hasBash ? ["/bin/bash", "--noprofile", "--norc", "-c", command] : ["/bin/sh", "-c", command];
    const make: Partial<Record<PiToolName, () => unknown>> = {
      read: () => createReadToolDefinition(this.cwd, { operations: { readFile: this.readFile, access: this.access, detectImageMimeType: async () => null } }),
      write: () => createWriteToolDefinition(this.cwd, { operations: { writeFile: this.writeFile, mkdir: this.mkdir } }),
      edit: () => createEditToolDefinition(this.cwd, { operations: { readFile: this.readFile, writeFile: this.writeFile, access: this.access } }),
      bash: () => createBashToolDefinition(this.cwd, {
        exposeSessionEnvironment: false,
        operations: {
          exec: async (command, _cwd, opts) => this.exec(shellArgv(command), {
            signal: opts.signal,
            timeoutMs: (opts.timeout ?? 60) * 1000,
            onData: opts.onData,
          }),
        },
      }),
      ls: () => {
        const localStatCache = new Map<string, boolean>();
        return createLsToolDefinition(this.cwd, {
          operations: {
            exists: this.exists,
            readdir: async (path: string) => {
              const { names, dirMap } = await this.readdirWithTypes(path);
              for (const [k, v] of dirMap) localStatCache.set(k, v);
              return names;
            },
            stat: async (path: string) => {
              const cached = localStatCache.get(path);
              localStatCache.delete(path);
              const dir = cached ?? await this.isDirectory(path);
              return { isDirectory: () => dir };
            },
          },
        });
      },
    };
    const unsupported = names.filter((n) => !make[n]);
    if (unsupported.length) {
      throw new Error(`Harbor container tools do not support ${unsupported.join(", ")} (use bash/grep/find via bash tool).`);
    }
    return PI_TOOL_NAMES.filter((n) => names.includes(n)).map((n) => make[n]!()) as unknown as ToolDefinition[];
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    activeHarborContainers.delete(this.containerName);
    await runProcess("docker", ["rm", "-f", this.containerName], { timeoutMs: 20_000 }).catch(() => {});
  }
}

// ---------------------------------------------------------------------------------------------
// Harbor Benchmark Runner, Verifier Contract, Resume & Live Scoreboard

export type HarborTrialStatus =
  | "completed"
  | "agent_timeout"
  | "budget_exhausted"
  | "agent_error"
  | "infra_error";

export interface HarborTrialRecord {
  schemaVersion: 1;
  /** Legacy records without a matching request policy cannot be reused safely. */
  requestPolicySha256?: string;
  trialId: string;
  taskId: string;
  repetition: number;
  endpoint: string;
  sessionId: string;
  model: string;
  promptVersion?: string;
  historyMode: "auto-fold" | "full" | "epoch" | "worklist" | "working-set";
  thinkingLevel: "high" | "off";
  status: HarborTrialStatus;
  reward: number;
  rewards?: Record<string, number>;
  requests: number;
  stepsCompleted: number;
  stepsTotal: number;
  verifierExitCode?: number;
  verifierOutputTail?: string;
  error?: string;
  startedAt: string;
  finishedAt: string;
  durationSec: number;
}

export interface HarborSuiteSummary {
  suiteId: string;
  radarAxis?: string;
  planned: number;
  finished: number;
  valid: number;
  infraErrors: number;
  passed: number;
  nonZero: number;
  totalPoints: number;
  maxPoints: number;
  scorePct: number;
  passAtK: number;
  avgRequests: number;
}

export interface HarborAxisSummary {
  axisId: string;
  labelZh: string;
  labelEn: string;
  planned: number;
  finished: number;
  valid: number;
  passed: number;
  nonZero: number;
  totalPoints: number;
  maxPoints: number;
  scorePct: number;
  suites: string[];
}

export interface HarborThroughputSummary {
  elapsedSec: number;
  promptTokensDelta: number;
  generationTokensDelta: number;
  inputTokensPerSec: number;
  outputTokensPerSec: number;
}

export interface HarborSummary {
  schemaVersion: 1;
  updatedAt: string;
  provenance: ReturnType<typeof runtimeProvenance>;
  model: string;
  backend?: RwkvConfig["backend"];
  profile?: string;
  concurrency: number;
  endpoints: string[];
  repetitions: number;
  historyMode: "auto-fold" | "full" | "epoch" | "worklist" | "working-set";
  thinkingLevel: "high" | "off";
  totals: {
    planned: number;
    finished: number;
    valid: number;
    infraErrors: number;
    passed: number;
    nonZero?: number;
    meanReward: number;
    macroEqualPct?: number;
    totalPoints: number;
    maxPoints: number;
    passAtK: number;
    avgRequests: number;
  };
  throughput?: HarborThroughputSummary;
  byAxis?: HarborAxisSummary[];
  bySuite?: HarborSuiteSummary[];
  byStatus: Record<string, number>;
  tasks: {
    taskId: string;
    suiteId?: string;
    radarAxis?: string;
    trials: number;
    meanReward: number;
    maxReward: number;
    passedAny: boolean;
    statuses: string[];
  }[];
}

export interface HarborBenchmarkOptions {
  tasksPath: string;
  profilePath?: string;
  suites?: readonly string[];
  outputDir: string;
  baseConfig?: RwkvConfig;
  endpoints?: readonly string[];
  concurrency?: number;
  repetitions?: number;
  filter?: string;
  limit?: number;
  tools?: readonly PiToolName[];
  enableWebTools?: boolean;
  webTools?: ToolDefinition[];
  historyMode?: "auto-fold" | "full" | "epoch" | "worklist" | "working-set";
  thinkingLevel?: "high" | "off";
  maxRequests?: number;
  maxAgentTimeoutSec?: number;
  maxVerifierTimeoutSec?: number;
  containerNetwork?: "auto" | "bridge" | "none" | "host";
  verifierEnv?: Record<string, string>;
  appendSystemPrompt?: string;
  resume?: boolean;
  cleanupContextImages?: boolean;
  sandboxFactory?: (task: HarborTaskSpec) => Promise<{ sandbox: HarborSandbox; release?: () => Promise<void> }>;
  onTrialComplete?: (record: HarborTrialRecord, summary: HarborSummary) => void;
}

function isInfraTransportError(message: string): boolean {
  return /ECONNREFUSED|ECONNRESET|EHOSTUNREACH|ENETUNREACH|EPIPE|UND_ERR_CONNECT|UND_ERR_SOCKET|UND_ERR_HEADERS_TIMEOUT|UND_ERR_BODY_TIMEOUT|fetch failed|socket hang up|The operation was aborted due to timeout|Request timed out|Incomplete (?:Lightning|iRWKV) stream|(?:Lightning|iRWKV) stream idle timeout|(?:Lightning|iRWKV) (?:tokenizer|continuation) returned HTTP 5\d\d|\bHTTP 5\d\d\b|^(?:502|503|504)\b|\b(?:502|503|504)\b.*(?:Bad Gateway|Service Unavailable|Gateway Timeout|status|error)/i.test(message);
}

function assistantText(msg: AssistantMessage | undefined): string {
  if (!msg || !Array.isArray(msg.content)) return "";
  return msg.content
    .filter((b): b is { type: "text"; text: string } => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("");
}

const PY_WORKSPACE_SNAPSHOT = `import hashlib, json, os, sys
root = sys.argv[1]
skip = {'.git', 'node_modules', '.venv', 'venv', '__pycache__', '.pytest_cache', '.mypy_cache'}
hashes, files = {}, {}
if os.path.isdir(root):
  for cur, dirs, names in os.walk(root):
    dirs[:] = sorted(d for d in dirs if d not in skip)
    for name in sorted(names):
      if name.endswith('.pyc'): continue
      full = os.path.join(cur, name)
      if os.path.islink(full) and not os.path.isfile(full): continue
      try:
        st = os.stat(full)
        if st.st_size > 2 * 1024 * 1024: continue
        with open(full, 'rb') as f: raw = f.read()
      except OSError:
        continue
      rel = os.path.relpath(full, root).replace(os.sep, '/')
      text = raw.decode('utf-8', errors='replace')
      hashes[rel] = hashlib.sha256(text.encode('utf-8')).hexdigest()
      files[rel] = text
sys.stdout.write(json.dumps({'hashes': hashes, 'files': files}, ensure_ascii=False))
`;

async function snapshotHarborWorkspace(sandbox: HarborSandbox): Promise<{ hashes: Record<string, string>; files: Record<string, string> }> {
  const fast = await sandbox.exec(["python3", "-c", PY_WORKSPACE_SNAPSHOT, sandbox.cwd], { cwd: sandbox.cwd, timeoutMs: 25_000 }).catch(() => undefined);
  if (fast && fast.exitCode === 0) {
    try {
      const parsed = JSON.parse(fast.stdout.toString("utf8")) as { hashes?: Record<string, string>; files?: Record<string, string> };
      if (parsed && object(parsed.hashes) && object(parsed.files)) {
        return { hashes: parsed.hashes as Record<string, string>, files: parsed.files as Record<string, string> };
      }
    } catch { /* fall back to POSIX file list */ }
  }
  const hashes: Record<string, string> = {};
  const files: Record<string, string> = {};
  const relPaths = await sandbox.fs.listFiles(sandbox.cwd).catch(() => [] as string[]);
  for (const rel of relPaths) {
    if (rel.endsWith(".pyc")) continue;
    try {
      const buf = await sandbox.readFile(posix.join(sandbox.cwd, rel));
      if (buf.length > 2 * 1024 * 1024) continue;
      const text = buf.toString("utf8");
      hashes[rel] = createHash("sha256").update(text, "utf8").digest("hex");
      files[rel] = text;
    } catch { /* skip unreadable */ }
  }
  return { hashes, files };
}

function serializeHarborEventLines(
  trialId: string,
  modelId: string,
  startedAt: string,
  events: readonly Record<string, unknown>[],
  status: string,
  requests: number,
  finalText: string,
): string {
  const all = [
    { type: "session", trialId, model: modelId, startedAt },
    ...events,
    { type: "status", status, requests },
    { type: "final", text: finalText },
  ];
  return all.map((e) => JSON.stringify(e)).join("\n") + "\n";
}

function parseVerifierReward(rewardJsonBuf?: Buffer, rewardTxtBuf?: Buffer): { reward: number; rewards?: Record<string, number>; found: boolean } {
  const clampReward = (v: number) => Math.max(0, Math.min(1, v));
  if (rewardJsonBuf) {
    try {
      const parsed = JSON.parse(rewardJsonBuf.toString("utf8")) as unknown;
      if (typeof parsed === "number" && Number.isFinite(parsed)) return { reward: clampReward(parsed), found: true };
      if (object(parsed)) {
        const numeric: Record<string, number> = {};
        for (const [k, v] of Object.entries(parsed)) {
          if (typeof v === "number" && Number.isFinite(v)) numeric[k] = v;
        }
        const keys = Object.keys(numeric);
        if (keys.length > 0) {
          const primary = numeric.reward ?? numeric.score ?? numeric.tests_pass ?? numeric.pass ?? numeric.passed
            ?? (keys.length === 1 ? numeric[keys[0]!]! : undefined);
          if (primary !== undefined) {
            return { reward: clampReward(primary), rewards: numeric, found: true };
          }
          // Multiple numeric fields without a standard reward key: avoid picking arbitrary metadata (e.g. step counts).
          const unitValues = Object.values(numeric).filter((v) => v >= 0 && v <= 1);
          if (unitValues.length === 1) {
            return { reward: unitValues[0]!, rewards: numeric, found: true };
          }
        }
      }
    } catch { /* fall through */ }
  }
  if (rewardTxtBuf) {
    const firstToken = rewardTxtBuf.toString("utf8").trim().split(/\s+/)[0] ?? "";
    const val = Number(firstToken);
    if (firstToken && Number.isFinite(val)) return { reward: clampReward(val), found: true };
  }
  return { reward: 0, found: false };
}

async function atomicWriteJson(filePath: string, value: unknown): Promise<void> {
  await mkdir(dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${randomUUID().slice(0, 8)}.tmp`;
  await writeFile(tmp, JSON.stringify(value, null, 2) + "\n", "utf8");
  await rename(tmp, filePath);
}

async function atomicWriteText(filePath: string, content: string): Promise<void> {
  await mkdir(dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${randomUUID().slice(0, 8)}.tmp`;
  await writeFile(tmp, content, "utf8");
  await rename(tmp, filePath);
}

function buildSummary(
  records: readonly HarborTrialRecord[],
  plannedTotal: number,
  meta: {
    model: string;
    backend?: RwkvConfig["backend"];
    profile?: string;
    concurrency: number;
    endpoints: string[];
    repetitions: number;
    historyMode: "auto-fold" | "full" | "epoch" | "worklist" | "working-set";
    thinkingLevel: "high" | "off";
    plannedTasks?: readonly HarborTaskSpec[];
    taskMeta?: ReadonlyMap<string, HarborTaskMeta>;
    suiteOrder?: readonly string[];
    suiteAxes?: ReadonlyMap<string, string>;
    throughput?: HarborThroughputSummary;
  },
): HarborSummary {
  const byStatus: Record<string, number> = {};
  const byTask = new Map<string, HarborTrialRecord[]>();
  let infraErrors = 0;
  const valid: HarborTrialRecord[] = [];

  for (const rec of records) {
    byStatus[rec.status] = (byStatus[rec.status] ?? 0) + 1;
    if (rec.status === "infra_error") infraErrors++;
    else valid.push(rec);
    const list = byTask.get(rec.taskId) ?? [];
    list.push(rec);
    byTask.set(rec.taskId, list);
  }

  const tasks = [...byTask.entries()]
    .sort((a, b) => byCodePoint(a[0], b[0]))
    .map(([taskId, list]) => {
      const nonInfra = list.filter((r) => r.status !== "infra_error");
      const denom = nonInfra.length || 1;
      const meanReward = nonInfra.reduce((s, r) => s + r.reward, 0) / denom;
      const maxReward = nonInfra.reduce((m, r) => Math.max(m, r.reward), 0);
      const tm = meta.taskMeta?.get(taskId);
      return {
        taskId,
        ...(tm?.suiteId ? { suiteId: tm.suiteId } : {}),
        ...(tm?.radarAxis ? { radarAxis: tm.radarAxis } : {}),
        trials: list.length,
        meanReward: Number(meanReward.toFixed(6)),
        maxReward: Number(maxReward.toFixed(6)),
        passedAny: maxReward >= 1,
        statuses: list.map((r) => r.status),
      };
    });

  const validTasks = tasks.filter((t) => t.statuses.some((s) => s !== "infra_error"));
  const rewardSum = valid.reduce((s, r) => s + r.reward, 0);
  const meanReward = valid.length ? rewardSum / valid.length : 0;
  const totalPoints = Number((rewardSum * 10).toFixed(2));
  const maxPoints = valid.length * 10;
  const passAtK = validTasks.length ? validTasks.filter((t) => t.passedAny).length / validTasks.length : 0;
  const avgRequests = valid.length ? valid.reduce((s, r) => s + r.requests, 0) / valid.length : 0;
  const nonZero = valid.filter((r) => r.reward > 0).length;

  let bySuite: HarborSuiteSummary[] | undefined;
  let byAxis: HarborAxisSummary[] | undefined;
  let macroEqualPct: number | undefined;

  if (meta.taskMeta && meta.taskMeta.size > 0) {
    const plannedBySuite = new Map<string, number>();
    for (const pt of meta.plannedTasks ?? []) {
      const sid = meta.taskMeta.get(pt.id)?.suiteId;
      if (sid) plannedBySuite.set(sid, (plannedBySuite.get(sid) ?? 0) + meta.repetitions);
    }
    const recsBySuite = new Map<string, HarborTrialRecord[]>();
    for (const rec of records) {
      const sid = meta.taskMeta.get(rec.taskId)?.suiteId;
      if (!sid) continue;
      const list = recsBySuite.get(sid) ?? [];
      list.push(rec);
      recsBySuite.set(sid, list);
    }
    const orderedSuites = meta.suiteOrder?.length
      ? [...meta.suiteOrder]
      : [...new Set([...plannedBySuite.keys(), ...recsBySuite.keys()])].sort(byCodePoint);

    bySuite = orderedSuites.map((suiteId) => {
      const list = recsBySuite.get(suiteId) ?? [];
      const suiteValid = list.filter((r) => r.status !== "infra_error");
      const suiteInfra = list.length - suiteValid.length;
      const suiteRewardSum = suiteValid.reduce((s, r) => s + r.reward, 0);
      const suiteMaxPts = suiteValid.length * 10;
      const suitePts = Number((suiteRewardSum * 10).toFixed(2));
      const suiteTasksMap = new Map<string, HarborTrialRecord[]>();
      for (const r of suiteValid) {
        const tl = suiteTasksMap.get(r.taskId) ?? [];
        tl.push(r);
        suiteTasksMap.set(r.taskId, tl);
      }
      const suitePassedTasks = [...suiteTasksMap.values()].filter((tl) => tl.some((r) => r.reward >= 1)).length;
      const suiteAvgReq = suiteValid.length ? suiteValid.reduce((s, r) => s + r.requests, 0) / suiteValid.length : 0;
      const axis = meta.suiteAxes?.get(suiteId);
      return {
        suiteId,
        ...(axis ? { radarAxis: axis } : {}),
        planned: plannedBySuite.get(suiteId) ?? list.length,
        finished: list.length,
        valid: suiteValid.length,
        infraErrors: suiteInfra,
        passed: suiteValid.filter((r) => r.reward >= 1).length,
        nonZero: suiteValid.filter((r) => r.reward > 0).length,
        totalPoints: suitePts,
        maxPoints: suiteMaxPts,
        scorePct: suiteMaxPts > 0 ? Number(((suitePts / suiteMaxPts) * 100).toFixed(2)) : 0,
        passAtK: suiteTasksMap.size > 0 ? Number((suitePassedTasks / suiteTasksMap.size).toFixed(6)) : 0,
        avgRequests: Number(suiteAvgReq.toFixed(2)),
      };
    });

    const scoredSuites = bySuite.filter((s) => s.valid > 0);
    if (scoredSuites.length > 0) {
      macroEqualPct = Number((scoredSuites.reduce((sum, s) => sum + s.scorePct, 0) / scoredSuites.length).toFixed(2));
    }

    const suitesByAxis = new Map<string, HarborSuiteSummary[]>();
    for (const s of bySuite) {
      if (!s.radarAxis) continue;
      const list = suitesByAxis.get(s.radarAxis) ?? [];
      list.push(s);
      suitesByAxis.set(s.radarAxis, list);
    }
    if (suitesByAxis.size > 0) {
      const knownOrder = HARBOR_RADAR_AXES.filter((a) => suitesByAxis.has(a.id));
      const extraIds = [...suitesByAxis.keys()].filter((id) => !HARBOR_RADAR_AXES.some((a) => a.id === id)).sort(byCodePoint);
      const allAxes = [
        ...knownOrder,
        ...extraIds.map((id) => ({ id, labelZh: id, labelEn: id })),
      ];
      byAxis = allAxes.map((axis) => {
        const items = suitesByAxis.get(axis.id) ?? [];
        const pts = Number(items.reduce((sum, s) => sum + s.totalPoints, 0).toFixed(2));
        const maxPts = items.reduce((sum, s) => sum + s.maxPoints, 0);
        return {
          axisId: axis.id,
          labelZh: axis.labelZh,
          labelEn: axis.labelEn,
          planned: items.reduce((sum, s) => sum + s.planned, 0),
          finished: items.reduce((sum, s) => sum + s.finished, 0),
          valid: items.reduce((sum, s) => sum + s.valid, 0),
          passed: items.reduce((sum, s) => sum + s.passed, 0),
          nonZero: items.reduce((sum, s) => sum + s.nonZero, 0),
          totalPoints: pts,
          maxPoints: maxPts,
          scorePct: maxPts > 0 ? Number(((pts / maxPts) * 100).toFixed(2)) : 0,
          suites: items.map((s) => s.suiteId),
        };
      });
    }
  }

  return {
    schemaVersion: 1,
    updatedAt: new Date().toISOString(),
    provenance: runtimeProvenance(),
    model: meta.model,
    ...(meta.backend ? { backend: meta.backend } : {}),
    ...(meta.profile ? { profile: meta.profile } : {}),
    concurrency: meta.concurrency,
    endpoints: meta.endpoints,
    repetitions: meta.repetitions,
    historyMode: meta.historyMode,
    thinkingLevel: meta.thinkingLevel,
    totals: {
      planned: plannedTotal,
      finished: records.length,
      valid: valid.length,
      infraErrors,
      passed: valid.filter((r) => r.reward >= 1).length,
      nonZero,
      meanReward: Number(meanReward.toFixed(6)),
      ...(macroEqualPct !== undefined ? { macroEqualPct } : {}),
      totalPoints,
      maxPoints,
      passAtK: Number(passAtK.toFixed(6)),
      avgRequests: Number(avgRequests.toFixed(2)),
    },
    ...(meta.throughput ? { throughput: meta.throughput } : {}),
    ...(byAxis ? { byAxis } : {}),
    ...(bySuite ? { bySuite } : {}),
    byStatus,
    tasks,
  };
}

function renderScoreboardMarkdown(summary: HarborSummary): string {
  const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
  const lines = [
    `# RWKV-Pi Native Harbor Scoreboard`,
    ``,
    `- **Model**: \`${summary.model}\`${summary.backend ? ` (\`${summary.backend}\`)` : ""}${summary.profile ? ` — Profile: \`${summary.profile}\`` : ""}`,
    `- **Progress**: \`${summary.totals.finished} / ${summary.totals.planned}\` (Valid: \`${summary.totals.valid}\`, Infra Errors: \`${summary.totals.infraErrors}\`)`,
    `- **Micro Score**: **${summary.totals.totalPoints.toFixed(2)} / ${summary.totals.maxPoints}** (**${pct(summary.totals.meanReward)}** mean reward)${summary.totals.macroEqualPct !== undefined ? ` | **Macro-Equal**: **${summary.totals.macroEqualPct.toFixed(2)}%**` : ""}`,
    `- **Pass@${summary.repetitions} (reward = 1.0)**: **${pct(summary.totals.passAtK)}** (\`${summary.totals.passed}/${summary.totals.valid}\` trials)${summary.totals.nonZero !== undefined ? ` | **NonZero (>0)**: \`${summary.totals.nonZero}/${summary.totals.valid}\`` : ""}`,
    `- **Avg Requests / Trial**: \`${summary.totals.avgRequests}\``,
    `- **Config**: concurrency=\`${summary.concurrency}\`, endpoints=\`${summary.endpoints.length}\`, history=\`${summary.historyMode}\`, thinking=\`${summary.thinkingLevel}\``,
    ...(summary.throughput
      ? [`- **iRWKV Throughput**: input **${summary.throughput.inputTokensPerSec.toFixed(1)} tok/s** (+${summary.throughput.promptTokensDelta}), output **${summary.throughput.outputTokensPerSec.toFixed(1)} tok/s** (+${summary.throughput.generationTokensDelta}) over ${summary.throughput.elapsedSec.toFixed(1)}s`]
      : []),
    `- **Updated**: \`${summary.updatedAt}\``,
    ``,
  ];
  if (summary.byAxis?.length) {
    lines.push(
      `## Agent Domain Radar (${summary.byAxis.length} Axes)`,
      ``,
      `| Axis | Progress | Points / Max | Score % | Pass@${summary.repetitions} | NonZero | Suites |`,
      `| :--- | ---: | ---: | ---: | ---: | ---: | :--- |`,
      ...summary.byAxis.map((a) => `| ${a.labelZh} (\`${a.axisId}\`) | ${a.finished}/${a.planned} | ${a.totalPoints.toFixed(2)} / ${a.maxPoints} | **${a.scorePct.toFixed(2)}%** | ${a.passed} | ${a.nonZero} | ${a.suites.join(", ")} |`),
      ``,
    );
  }
  if (summary.bySuite?.length) {
    lines.push(
      `## Suite Breakdown (${summary.bySuite.length} Suites)`,
      ``,
      `| Suite | Axis | Progress | Points / Max | Score % | Pass@${summary.repetitions} | NonZero | AvgReq | Infra |`,
      `| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`,
      ...summary.bySuite.map((s) => `| \`${s.suiteId}\` | \`${s.radarAxis ?? "-"}\` | ${s.finished}/${s.planned} | ${s.totalPoints.toFixed(2)} / ${s.maxPoints} | ${s.scorePct.toFixed(2)}% | ${pct(s.passAtK)} (${s.passed}/${s.valid}) | ${s.nonZero} | ${s.avgRequests.toFixed(1)} | ${s.infraErrors} |`),
      ``,
    );
  }
  lines.push(
    `## Task Details`,
    ``,
    `| Task | Trials | Mean Reward | Max Reward | Statuses |`,
    `| :--- | ---: | ---: | ---: | :--- |`,
    ...summary.tasks.map((t) => `| \`${t.taskId}\` | ${t.trials} | ${t.meanReward.toFixed(3)} | ${t.maxReward.toFixed(3)} | ${t.statuses.join(", ")} |`),
    ``,
  );
  return lines.join("\n");
}

export async function runHarborBenchmark(options: HarborBenchmarkOptions): Promise<HarborSummary> {
  const baseConfig = options.baseConfig ?? readConfig();
  const concurrency = Math.max(1, Math.trunc(options.concurrency ?? 4));
  const repetitions = Math.max(1, Math.trunc(options.repetitions ?? 1));
  const maxRequests = Math.max(1, Math.trunc(options.maxRequests ?? 48));
  const thinkingLevel = options.thinkingLevel ?? "high";
  const effectiveHistoryMode = options.historyMode ?? baseConfig.historyMode;
  const piTools = parseToolList(options.tools ?? DEFAULT_PI_TOOLS);
  // Exclude credentials and worker routing. The same mode name can represent
  // different prompt histories, sampling parameters and generation limits.
  const { apiKey: _key, baseUrl: _url, sessionId: _session, ...policy } = baseConfig;
  const requestPolicySha256 = digest({
    ...policy, historyMode: effectiveHistoryMode, thinkingLevel, maxRequests, concurrency, piTools,
    promptVersion: policy.toolFormat === "native" ? undefined : promptVersion(policy.toolFormat),
    web: options.enableWebTools ?? false, webTools: options.webTools?.map(tool => tool.name),
    appendSystemPrompt: options.appendSystemPrompt,
    maxAgentTimeoutSec: options.maxAgentTimeoutSec, maxVerifierTimeoutSec: options.maxVerifierTimeoutSec,
    containerNetwork: options.containerNetwork,
  });
  const endpointsList = options.endpoints?.length ? [...options.endpoints] : [baseConfig.baseUrl];
  const pool = new EndpointPool(endpointsList, { ...process.env, RWKV_BACKEND: baseConfig.backend });
  const outputDir = resolve(options.outputDir);
  await mkdir(join(outputDir, "trials"), { recursive: true });

  let tasks: HarborTaskSpec[];
  let profileId: string | undefined;
  let taskMeta: Map<string, HarborTaskMeta>;
  let suiteOrder: string[];
  let suiteAxes: Map<string, string>;

  if (options.profilePath) {
    const loaded = await loadHarborProfileTasks(options.profilePath, options.tasksPath || undefined, {
      suites: options.suites,
    });
    tasks = loaded.tasks;
    profileId = loaded.profileId;
    taskMeta = loaded.taskMeta;
    suiteOrder = loaded.suiteOrder;
    suiteAxes = loaded.suiteAxes;
  } else {
    tasks = await discoverHarborTasks(options.tasksPath);
    const inferred = await inferTaskSuiteMetadata(options.tasksPath, tasks);
    taskMeta = inferred.taskMeta;
    suiteOrder = inferred.suiteOrder;
    suiteAxes = inferred.suiteAxes;
    if (options.suites?.length) {
      const allowSuites = new Set(options.suites.map((s) => s.trim()).filter(Boolean));
      tasks = tasks.filter((t) => {
        const sid = taskMeta.get(t.id)?.suiteId;
        return sid !== undefined && allowSuites.has(sid);
      });
      suiteOrder = suiteOrder.filter((sid) => allowSuites.has(sid));
    }
  }
  if (options.filter) {
    const needle = options.filter.toLowerCase();
    tasks = tasks.filter((t) => t.id.toLowerCase().includes(needle));
  }
  if (options.limit !== undefined && options.limit > 0) {
    tasks = tasks.slice(0, options.limit);
  }
  if (!tasks.length) throw new Error(`No Harbor tasks matched in ${options.profilePath ?? options.tasksPath}.`);

  const imageCache = new HarborImageCache();
  const jobs: { trialId: string; task: HarborTaskSpec; repetition: number }[] = [];
  const completedRecords = new Map<string, HarborTrialRecord>();

  for (const task of tasks) {
    let pendingForTask = 0;
    for (let rep = 0; rep < repetitions; rep++) {
      const safeTaskId = task.id.replaceAll("/", "__");
      const trialId = repetitions === 1 ? safeTaskId : `${safeTaskId}__r${rep}`;
      const existingPath = join(outputDir, "trials", trialId, "trial.json");
      if (options.resume !== false && existsSync(existingPath)) {
        try {
          const prev = JSON.parse(await readFile(existingPath, "utf8")) as HarborTrialRecord;
          const configMatches = prev.requestPolicySha256 === requestPolicySha256
            && prev.taskId === task.id && prev.repetition === rep
            && prev.model === baseConfig.modelId
            && prev.historyMode === effectiveHistoryMode
            && prev.thinkingLevel === thinkingLevel;
          if (prev && prev.schemaVersion === 1 && prev.status !== "infra_error" && configMatches) {
            completedRecords.set(trialId, prev);
            continue;
          }
        } catch { /* corrupt trial.json -> rerun */ }
      }
      jobs.push({ trialId, task, repetition: rep });
      pendingForTask++;
    }
    if (pendingForTask > 0) imageCache.registerPlannedTasks([{ task, count: pendingForTask }]);
  }

  const metricsStart = baseConfig.backend === "irwkv" && jobs.length > 0
    ? await sampleIrwkvMetrics(endpointsList, baseConfig.modelId)
    : undefined;
  let lastThroughput: HarborThroughputSummary | undefined;
  let lastMetricsSampleMs = metricsStart?.timestampMs ?? 0;

  const totalPlanned = tasks.length * repetitions;
  let flushChain = Promise.resolve();
  const persistSummary = async (forceMetrics = false): Promise<HarborSummary> => {
    if (metricsStart && (forceMetrics || Date.now() - lastMetricsSampleMs >= 10_000)) {
      const nowSample = await sampleIrwkvMetrics(endpointsList, baseConfig.modelId);
      if (nowSample && nowSample.timestampMs > metricsStart.timestampMs) {
        lastMetricsSampleMs = nowSample.timestampMs;
        const elapsedSec = (nowSample.timestampMs - metricsStart.timestampMs) / 1000;
        const promptTokensDelta = Math.max(0, Math.round(nowSample.promptTokens - metricsStart.promptTokens));
        const generationTokensDelta = Math.max(0, Math.round(nowSample.generationTokens - metricsStart.generationTokens));
        lastThroughput = {
          elapsedSec: Number(elapsedSec.toFixed(2)),
          promptTokensDelta,
          generationTokensDelta,
          inputTokensPerSec: Number((promptTokensDelta / elapsedSec).toFixed(2)),
          outputTokensPerSec: Number((generationTokensDelta / elapsedSec).toFixed(2)),
        };
      }
    }
    const summary = buildSummary([...completedRecords.values()], totalPlanned, {
      model: baseConfig.modelId,
      backend: baseConfig.backend,
      profile: profileId,
      concurrency,
      endpoints: endpointsList,
      repetitions,
      historyMode: effectiveHistoryMode,
      thinkingLevel,
      plannedTasks: tasks,
      taskMeta,
      suiteOrder,
      suiteAxes,
      throughput: lastThroughput,
    });
    await atomicWriteJson(join(outputDir, "summary.json"), summary);
    await atomicWriteText(join(outputDir, "SCOREBOARD.md"), renderScoreboardMarkdown(summary));
    return summary;
  };

  if (jobs.length === 0) return persistSummary(true);

  let jobIndex = 0;
  const runOneTrial = async (job: { trialId: string; task: HarborTaskSpec; repetition: number }): Promise<void> => {
    const startedMs = Date.now();
    const startedAt = new Date(startedMs).toISOString();
    const trialDir = join(outputDir, "trials", job.trialId);
    await mkdir(trialDir, { recursive: true });

    let lease: EndpointLease | undefined;
    let trialConfig: RwkvConfig = {
      ...baseConfig,
      historyMode: effectiveHistoryMode,
    };
    let sandboxHandle: { sandbox: HarborSandbox; release?: () => Promise<void> } | undefined;
    let status: HarborTrialStatus = "completed";
    let endpointInfraFailed = false;
    let errorMsg: string | undefined;
    let requests = 0;
    let stepsCompleted = 0;
    let reward = 0;
    let rewards: Record<string, number> | undefined;
    let verifierExitCode: number | undefined;
    let verifierOutputTail: string | undefined;
    const harborEvents: Record<string, unknown>[] = [];
    let finalAssistant: AssistantMessage | undefined;

    try {
      // 1. Container & image preparation BEFORE acquiring an inference endpoint lease
      // (so slow Docker builds never pin an endpoint slot or trip its circuit breaker).
      try {
        if (options.sandboxFactory) {
          sandboxHandle = await options.sandboxFactory(job.task);
        } else {
          const prepared = await imageCache.prepare(job.task);
          const totalAgentSec = job.task.steps.reduce(
            (sum, s) => sum + Math.min(s.agentTimeoutSec ?? job.task.agentTimeoutSec, options.maxAgentTimeoutSec ?? Infinity),
            0,
          );
          const setupStepsCount = job.task.steps.filter((s) => s.setupScriptPath).length;
          const verifierStepsCount = job.task.rewardStrategy === "mean"
            ? Math.max(1, job.task.steps.filter((s) => s.testsDir).length)
            : 1;
          const totalVerifierSec = verifierStepsCount * Math.min(job.task.verifierTimeoutSec, options.maxVerifierTimeoutSec ?? Infinity);
          const netMode = options.containerNetwork === "none" || !job.task.environment.allowInternet
            ? "none"
            : options.containerNetwork === "host"
              ? "host"
              : "bridge";
          let sandbox: PersistentDockerSandbox;
          try {
            sandbox = await PersistentDockerSandbox.start({
              imageTag: prepared.imageTag,
              seedWorkspaceDir: prepared.seedWorkspaceDir,
              seedInitScriptPath: prepared.seedInitScriptPath,
              cpus: job.task.environment.cpus,
              memoryMb: job.task.environment.memoryMb,
              networkMode: netMode,
              env: job.task.environment.env,
              lifetimeSec: totalAgentSec + setupStepsCount * 300 + totalVerifierSec + 300,
            });
          } catch (startErr) {
            await imageCache.release(job.task, prepared, options.cleanupContextImages).catch(() => {});
            throw startErr;
          }
          sandboxHandle = {
            sandbox,
            release: () => imageCache.release(job.task, prepared, options.cleanupContextImages),
          };
        }
      } catch (err) {
        status = "infra_error";
        errorMsg = err instanceof Error ? err.message : String(err);
        return;
      }

      lease = pool.acquire(job.trialId);
      trialConfig = {
        ...baseConfig,
        baseUrl: lease.endpoint,
        sessionId: lease.sessionId,
        historyMode: effectiveHistoryMode,
      };
      const provider = createRwkvProvider(trialConfig);
      const model = provider.getModels()[0]!;

      const { sandbox } = sandboxHandle;
      const settingsManager = SettingsManager.inMemory({
        compaction: { enabled: false },
        retry: { enabled: false, provider: { maxRetries: 0 } },
        cacheWarming: "off",
      });
      const resourceLoader: ResourceLoader = {
        getExtensions: () => ({ extensions: [], errors: [], runtime: createExtensionRuntime() }),
        getSkills: () => ({ skills: [], diagnostics: [] }),
        getPrompts: () => ({ prompts: [], diagnostics: [] }),
        getThemes: () => ({ themes: [], diagnostics: [] }),
        getAgentsFiles: () => ({ agentsFiles: [] }),
        getSystemPrompt: () => undefined,
        getSystemPromptSource: () => undefined,
        getAppendSystemPrompt: () => (options.appendSystemPrompt ? [options.appendSystemPrompt] : []),
        getAppendSystemPromptSources: () => [],
        extendResources: () => {},
        reload: async () => {},
      };
      const modelRuntime = await ModelRuntime.create({
        credentials: new InMemoryCredentialStore(),
        modelsStore: new InMemoryModelsStore(),
        modelsPath: null,
        refreshOnCreate: false,
        allowModelNetwork: false,
      });
      modelRuntime.registerNativeProvider(provider);

      const foldSessionKey = provider.rwkvPiSessionId;
      const rawTools = sandbox.tools(piTools);
      const baseTools = (trialConfig.toolTolerance
        ? rawTools.map((t) => (TOLERANT_TOOL_NAMES.includes(t.name) ? withTolerance(t, sandbox.cwd, sandbox.fs, { foldSessionKey }) : t))
        : rawTools
      ).map((t) => withResultBudget(t, {
        budgetTokens: trialConfig.resultTokenBudget,
        vocabPath: trialConfig.vocabPath,
      }));
      let currentStepInstruction = "";
      const webCtrl = !options.webTools && options.enableWebTools
        ? createWebToolsController(process.env, {
            getUserQuestion: () => currentStepInstruction,
            onSpill: async (url, content) => {
              const hash = createHash("sha256").update(url).digest("hex").slice(0, 8);
              const spillPath = `/tmp/dsh-spill-${hash}-${webFetchSuggestedName(url)}`;
              await sandbox.writeFile(spillPath, content);
              return spillPath;
            },
          })
        : undefined;
      const extraWebTools = options.webTools ?? (webCtrl?.tools ?? []);
      const worklistMode = effectiveHistoryMode === "worklist";
      const worklistState = worklistMode ? new PiWorklistState() : undefined;
      const customTools = [...baseTools, ...extraWebTools, ...(worklistState ? createWorklistTools(worklistState) : [])];
      const sessionToolNames = [...piTools, ...extraWebTools.map((t) => t.name), ...(worklistMode ? WORKLIST_TOOL_NAMES : [])];

      const { session } = await createAgentSession({
        cwd: sandbox.cwd,
        agentDir: join(trialDir, "pi-agent"),
        modelRuntime,
        model,
        thinkingLevel,
        settingsManager,
        resourceLoader,
        sessionManager: SessionManager.inMemory(sandbox.cwd),
        tools: sessionToolNames,
        customTools,
      });

      const { identicalCallLimit, targetFailureLimit } = trialConfig;
      if (identicalCallLimit || targetFailureLimit || worklistMode) {
        const prevBefore = session.agent.beforeToolCall;
        session.agent.beforeToolCall = async (ctx, sig) => {
          const msgs = ctx.context.messages as readonly Message[];
          const { name, arguments: args } = ctx.toolCall;
          const reason = (worklistMode ? repeatedWorklistSpin(msgs, name) : undefined)
            ?? (identicalCallLimit
              ? repeatedIdenticalCall(msgs, name, args, identicalCallLimit, {
                  isFileUnseen: (p) => isFoldedUnreadPath([foldSessionKey], p, sandbox.cwd),
                })
              : undefined)
            ?? (targetFailureLimit ? repeatedTargetFailure(msgs, name, args, targetFailureLimit) : undefined);
          if (reason) return { block: true, reason };
          if (worklistState && !isWorklistTool(name)) worklistState.recordWorkspaceTool();
          return prevBefore?.(ctx, sig);
        };
      }

      let interrupted: "budget_exhausted" | "agent_timeout" | undefined;
      let turnRequests = 0;
      let stepBudgetController = new AbortController();
      const prevPayload = session.agent.onPayload;
      session.agent.onPayload = async (payload, reqModel) => {
        if (turnRequests >= maxRequests) {
          interrupted = "budget_exhausted";
          throw new Error(`Harbor turn request budget (${maxRequests}) exhausted.`);
        }
        const updated = await prevPayload?.(payload, reqModel);
        const request: Record<string, unknown> = (updated ?? payload) as Record<string, unknown>;
        const preparedRequest = isContinuationBackend(trialConfig.backend)
          ? (await budgetRwkvRequest(request, trialConfig, stepBudgetController.signal)).request
          : request;
        turnRequests++;
        requests++;
        return preparedRequest;
      };

      let turnAssistant: AssistantMessage | undefined;
      const unsubscribe = session.subscribe((event) => {
        if (event.type !== "message_end") return;
        const msg = event.message;
        if (msg.role === "assistant") {
          turnAssistant = msg;
          finalAssistant = msg;
          if (msg.stopReason === "length") {
            void session.abort();
          }
          for (const block of msg.content) {
            if (block.type === "thinking" && block.thinking) harborEvents.push({ type: "reasoning", text: block.thinking });
            else if (block.type === "text" && block.text) harborEvents.push({ type: "text", text: block.text });
            else if (block.type === "toolCall") {
              harborEvents.push({
                type: "tool_call",
                id: block.id,
                callId: block.id,
                name: block.name,
                tool: block.name,
                arguments: block.arguments,
                input: block.arguments,
              });
            }
          }
        } else if (msg.role === "toolResult") {
          const text = Array.isArray(msg.content)
            ? msg.content.filter((b): b is { type: "text"; text: string } => b.type === "text" && typeof b.text === "string").map((b) => b.text).join("\n")
            : "";
          harborEvents.push({
            type: "tool_result",
            toolCallId: msg.toolCallId,
            callId: msg.toolCallId,
            toolName: msg.toolName,
            tool: msg.toolName,
            isError: Boolean(msg.isError),
            text: text.slice(0, 16_384),
          });
        }
      });

      const runStepVerifier = async (stepSpec: HarborStepSpec, stepTurnNum?: number): Promise<number> => {
        await sandbox.exec(["/bin/sh", "-c", POSIX_CLEAN_DPKG_LOCK_SH], { timeoutMs: 30_000 }).catch(() => {});
        await sandbox.exec(["/bin/sh", "-c", "rm -rf /tests /logs/verifier && mkdir -p /logs/verifier"], { timeoutMs: 15_000 });
        await sandbox.uploadDir(stepSpec.testsDir!, "/tests");
        const vTimeoutMs = Math.min(stepSpec.verifierTimeoutSec ?? job.task.verifierTimeoutSec, options.maxVerifierTimeoutSec ?? Infinity) * 1000;
        const vRes = await sandbox.exec(
          ["/bin/sh", "-c", "chmod +x /tests/test.sh 2>/dev/null || true; if [ -x /bin/bash ]; then exec /bin/bash /tests/test.sh; else exec /bin/sh /tests/test.sh; fi"],
          { cwd: sandbox.cwd, env: options.verifierEnv, timeoutMs: vTimeoutMs },
        );
        verifierExitCode = vRes.exitCode;
        verifierOutputTail = (vRes.stdout.toString() + vRes.stderr.toString()).slice(-4000);
        const rewardJsonBuf = await sandbox.downloadFile("/logs/verifier/reward.json");
        const rewardTxtBuf = await sandbox.downloadFile("/logs/verifier/reward.txt");
        const detailsJsonBuf = await sandbox.downloadFile("/logs/verifier/details.json");
        const suffix = stepTurnNum !== undefined ? `-${stepTurnNum}` : "";
        if (rewardJsonBuf) {
          await writeFile(join(trialDir, "reward.json"), rewardJsonBuf);
          if (suffix) await writeFile(join(trialDir, `reward${suffix}.json`), rewardJsonBuf);
        }
        if (rewardTxtBuf) {
          await writeFile(join(trialDir, "reward.txt"), rewardTxtBuf);
          if (suffix) await writeFile(join(trialDir, `reward${suffix}.txt`), rewardTxtBuf);
        }
        if (detailsJsonBuf) {
          await writeFile(join(trialDir, "details.json"), detailsJsonBuf);
          if (suffix) await writeFile(join(trialDir, `details${suffix}.json`), detailsJsonBuf);
        }
        const parsed = parseVerifierReward(rewardJsonBuf, rewardTxtBuf);
        if (!parsed.found && vRes.exitCode !== 0 && !errorMsg) {
          errorMsg = `Verifier exited with code ${vRes.exitCode} without writing reward.json/reward.txt`;
        }
        if (parsed.rewards) rewards = parsed.rewards;
        return parsed.reward;
      };

      let firstTurnIssue: { status: HarborTrialStatus; error: string } | undefined;
      let turnsRan = 0;
      const meanStepScores: number[] = [];
      const isMeanStrategy = job.task.rewardStrategy === "mean";
      try {
        for (let i = 0; i < job.task.steps.length; i++) {
          const step = job.task.steps[i]!;
          const turnNum = i + 1;
          if (step.setupScriptPath) {
            const script = await readFile(step.setupScriptPath);
            await sandbox.writeFile("/tmp/.rwkv-step-setup.sh", script);
            const setupRes = await sandbox.exec(["/bin/sh", "-c", "chmod +x /tmp/.rwkv-step-setup.sh && /tmp/.rwkv-step-setup.sh && rm -f /tmp/.rwkv-step-setup.sh"], {
              cwd: sandbox.cwd,
              timeoutMs: 300_000,
            });
            if (setupRes.exitCode !== 0) {
              throw new Error(`Step ${step.name} setup.sh failed: ${(setupRes.stdout.toString() + setupRes.stderr.toString()).slice(-800)}`);
            }
          }

          interrupted = undefined;
          turnRequests = 0;
          turnAssistant = undefined;
          currentStepInstruction = step.instruction;
          webCtrl?.resetTurn(step.instruction);
          stepBudgetController = new AbortController();
          const turnEventStart = harborEvents.length;
          const stepTimeoutMs = Math.min(step.agentTimeoutSec ?? job.task.agentTimeoutSec, options.maxAgentTimeoutSec ?? Infinity) * 1000;
          const timer = setTimeout(() => {
            interrupted = "agent_timeout";
            stepBudgetController.abort();
            void session.abort();
          }, stepTimeoutMs);

          let turnStatus: HarborTrialStatus = "completed";
          let turnError: string | undefined;
          try {
            harborEvents.push({ type: "user", turn: turnNum, step: step.name, text: step.instruction });
            await session.prompt(step.instruction);
          } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            const interruptKind = interrupted as "budget_exhausted" | "agent_timeout" | undefined;
            if (interruptKind) {
              turnStatus = interruptKind;
              turnError = msg;
            } else if (isInfraTransportError(msg)) {
              status = "infra_error";
              endpointInfraFailed = true;
              errorMsg = msg;
              return;
            } else {
              turnStatus = "agent_error";
              turnError = msg;
            }
          } finally {
            clearTimeout(timer);
            stepBudgetController.abort();
          }

          if (turnStatus === "completed") {
            const lastStop = (turnAssistant as AssistantMessage | undefined)?.stopReason;
            const interruptKind = interrupted as "budget_exhausted" | "agent_timeout" | undefined;
            if (interruptKind) {
              turnStatus = interruptKind;
              turnError = `Turn ${turnNum} interrupted (${interruptKind}).`;
            } else if (lastStop !== "stop") {
              const errDetail = (turnAssistant as AssistantMessage | undefined)?.errorMessage ?? `Turn ${turnNum} ended with ${lastStop ?? "no response"}.`;
              if (isInfraTransportError(errDetail)) {
                status = "infra_error";
                endpointInfraFailed = true;
                errorMsg = errDetail;
                return;
              }
              turnStatus = "agent_error";
              turnError = errDetail;
            } else {
              stepsCompleted++;
            }
          }

          turnsRan++;
          const turnFinalText = assistantText(turnAssistant);
          const turnEventsJsonl = serializeHarborEventLines(
            `${job.trialId}:turn-${turnNum}`,
            trialConfig.modelId,
            startedAt,
            harborEvents.slice(turnEventStart),
            turnStatus,
            turnRequests,
            turnFinalText,
          );
          const snap = await snapshotHarborWorkspace(sandbox);
          const wsHashesJson = JSON.stringify(snap.hashes);
          const wsFilesJson = JSON.stringify(snap.files);
          await writeFile(join(trialDir, `final-${turnNum}.txt`), turnFinalText, "utf8");
          await writeFile(join(trialDir, `events-${turnNum}.jsonl`), turnEventsJsonl, "utf8");
          await sandbox.writeFile(`/logs/agent/final-${turnNum}.txt`, turnFinalText);
          await sandbox.writeFile(`/logs/agent/events-${turnNum}.jsonl`, turnEventsJsonl);
          await sandbox.writeFile(`/logs/agent/ws-${turnNum}.json`, wsHashesJson);
          await sandbox.writeFile(`/logs/agent/wsfiles-${turnNum}.json`, wsFilesJson);

          // In `mean` reward strategy, grade each step IMMEDIATELY after it finishes (before later setup.sh/mutations).
          if (isMeanStrategy && step.testsDir) {
            await sandbox.writeFile("/logs/agent/final.txt", turnFinalText);
            await sandbox.writeFile("/logs/agent/events.jsonl", turnEventsJsonl);
            const score = await runStepVerifier(step, turnNum);
            meanStepScores.push(score);
          }

          if (turnStatus !== "completed") {
            firstTurnIssue ??= { status: turnStatus, error: turnError ?? `Turn ${turnNum} ${turnStatus}` };
            if (turnStatus === "agent_timeout") {
              status = "agent_timeout";
              errorMsg = turnError;
              break;
            }
          }
        }
        if (status === "completed" && firstTurnIssue && stepsCompleted < job.task.steps.length) {
          status = firstTurnIssue.status;
          errorMsg = firstTurnIssue.error;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        status = "infra_error";
        errorMsg = msg;
        return;
      } finally {
        stepBudgetController.abort();
        unsubscribe();
        session.dispose();
      }

      // 2. Write Harbor agent logs (/logs/agent/final.txt & /logs/agent/events.jsonl) and run anti-leak verifier.
      // Guarded so a verifier timeout, >32 MiB output, or dead container never crashes peer workers or hides status.
      try {
        const finalText = assistantText(finalAssistant);
        const eventsJsonl = serializeHarborEventLines(job.trialId, trialConfig.modelId, startedAt, harborEvents, status, requests, finalText);
        const turnsMetaJson = JSON.stringify({ turns: job.task.steps.length, ran: turnsRan }) + "\n";
        await writeFile(join(trialDir, "final.txt"), finalText, "utf8");
        await writeFile(join(trialDir, "events.jsonl"), eventsJsonl, "utf8");
        await sandbox.writeFile("/logs/agent/final.txt", finalText);
        await sandbox.writeFile("/logs/agent/events.jsonl", eventsJsonl);
        await sandbox.writeFile("/logs/agent/turns.json", turnsMetaJson);

        if (isMeanStrategy) {
          const totalTestedSteps = job.task.steps.filter((s) => s.testsDir).length;
          if (totalTestedSteps > 0) {
            reward = meanStepScores.reduce((a, b) => a + b, 0) / totalTestedSteps;
          }
        } else {
          const lastStep = job.task.steps.at(-1);
          if (lastStep?.testsDir) {
            reward = await runStepVerifier(lastStep);
          }
        }
      } catch (verifyErr) {
        const verifyMsg = verifyErr instanceof Error ? verifyErr.message : String(verifyErr);
        const isContainerInfra = /No such container|is not running|docker cp|Cannot connect to the Docker daemon/i.test(verifyMsg);
        if (isContainerInfra) status = "infra_error";
        else if (status === "completed") status = "agent_error";
        errorMsg = errorMsg ? `${errorMsg}; verifier: ${verifyMsg}` : `Verifier failed: ${verifyMsg}`;
        reward = 0;
      }
    } finally {
      if (lease) setFoldedUnreadPaths(lease.sessionId, []);
      if (sandboxHandle) {
        await sandboxHandle.sandbox.close().catch(() => {});
        await sandboxHandle.release?.().catch(() => {});
      }
      if (lease) {
        if (endpointInfraFailed) lease.reportFailure();
        else if (status !== "infra_error") lease.reportSuccess();
        lease.release();
      }
      const finishedMs = Date.now();
      const record: HarborTrialRecord = {
        schemaVersion: 1,
        requestPolicySha256,
        trialId: job.trialId,
        taskId: job.task.id,
        repetition: job.repetition,
        endpoint: lease?.endpoint ?? baseConfig.baseUrl,
        sessionId: lease?.sessionId ?? `harbor-${job.trialId}`,
        model: trialConfig.modelId,
        ...(trialConfig.toolFormat === "xml" || trialConfig.toolFormat === "json" ? { promptVersion: promptVersion(trialConfig.toolFormat) } : {}),
        historyMode: effectiveHistoryMode,
        thinkingLevel,
        status,
        reward: Number(reward.toFixed(6)),
        ...(rewards ? { rewards } : {}),
        requests,
        stepsCompleted,
        stepsTotal: job.task.steps.length,
        ...(verifierExitCode !== undefined ? { verifierExitCode } : {}),
        ...(verifierOutputTail ? { verifierOutputTail } : {}),
        ...(errorMsg ? { error: errorMsg } : {}),
        startedAt,
        finishedAt: new Date(finishedMs).toISOString(),
        durationSec: Number(((finishedMs - startedMs) / 1000).toFixed(2)),
      };
      await atomicWriteJson(join(trialDir, "trial.json"), record);
      completedRecords.set(job.trialId, record);
      flushChain = flushChain.catch(() => {}).then(async () => {
        const summary = await persistSummary();
        options.onTrialComplete?.(record, summary);
      });
      await flushChain;
    }
  };

  const workers = Array.from({ length: Math.min(concurrency, jobs.length) }, async () => {
    while (true) {
      const idx = jobIndex++;
      const job = jobs[idx];
      if (!job) break;
      try {
        await runOneTrial(job);
      } catch (err) {
        console.error(`[harbor] unexpected error in trial ${job.trialId}:`, err instanceof Error ? err.message : String(err));
      }
    }
  });
  await Promise.all(workers);
  return persistSummary(true);
}
