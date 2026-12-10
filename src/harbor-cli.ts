#!/usr/bin/env node
import { existsSync } from "node:fs";
import { loadEnvFile } from "node:process";
import { parseArgs } from "node:util";
import { readConfig } from "./config.js";
import { runHarborBenchmark } from "./harbor.js";
import { parseToolList } from "./tools.js";

function parseKeyValueFlags(items: readonly string[] | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  for (const item of items ?? []) {
    const eq = item.indexOf("=");
    if (eq < 1) throw new Error(`Invalid --verifier-env entry "${item}" (expected KEY=VALUE).`);
    out[item.slice(0, eq)] = item.slice(eq + 1);
  }
  return out;
}

try {
  if (existsSync(".env")) loadEnvFile(".env");
  const { values } = parseArgs({
    options: {
      tasks: { type: "string" },
      profile: { type: "string" },
      suites: { type: "string" },
      out: { type: "string" },
      endpoints: { type: "string" },
      concurrency: { type: "string", default: "4" },
      k: { type: "string", default: "1" },
      filter: { type: "string" },
      limit: { type: "string" },
      tools: { type: "string", default: "read,write,edit,bash" },
      web: { type: "boolean", default: false },
      "history-mode": { type: "string" },
      thinking: { type: "string", default: "high" },
      "max-requests": { type: "string", default: "48" },
      "max-agent-timeout-sec": { type: "string" },
      "max-verifier-timeout-sec": { type: "string" },
      "container-network": { type: "string", default: "auto" },
      "verifier-env": { type: "string", multiple: true },
      "append-system-prompt": { type: "string" },
      "cleanup-context-images": { type: "boolean", default: false },
      "no-resume": { type: "boolean", default: false },
      help: { type: "boolean", default: false },
    },
  });

  if (values.help) {
    console.log(
      "Usage: npm run harbor -- (--tasks <harbor-tasks-dir> | --profile <profile.json>) --out <output-dir> " +
      "[--suites suite1,suite2] [--endpoints http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1] [--concurrency 16] [--k 1] " +
      "[--filter substr] [--limit N] [--tools read,write,edit,bash,ls] [--web] " +
      "[--history-mode auto-fold|epoch|full|worklist|working-set] [--thinking high|off] [--max-requests 48] " +
      "[--container-network auto|bridge|none|host] [--verifier-env KEY=VAL] [--no-resume]",
    );
  } else {
    if ((!values.tasks && !values.profile) || !values.out) throw new Error("(--tasks or --profile) and --out are required.");
    const suites = values.suites !== undefined
      ? values.suites.split(",").map((s) => s.trim()).filter(Boolean)
      : undefined;
    if (values.thinking !== "high" && values.thinking !== "off") throw new Error("--thinking must be high or off.");
    const historyRaw = values["history-mode"] ?? (process.env.RWKV_HISTORY_MODE?.trim() || "auto-fold");
    if (historyRaw !== "auto-fold" && historyRaw !== "full" && historyRaw !== "epoch" && historyRaw !== "worklist" && historyRaw !== "working-set") {
      throw new Error("--history-mode must be auto-fold, full, epoch, worklist, or working-set.");
    }
    const netRaw = values["container-network"] ?? "auto";
    if (netRaw !== "auto" && netRaw !== "bridge" && netRaw !== "none" && netRaw !== "host") {
      throw new Error("--container-network must be auto, bridge, none, or host.");
    }
    const baseConfig = readConfig();
    const endpoints = values.endpoints !== undefined
      ? values.endpoints.split(",").map((s) => s.trim()).filter(Boolean)
      : [baseConfig.baseUrl];
    if (endpoints.length === 0) throw new Error("--endpoints must contain at least one URL.");
    const concurrency = Number(values.concurrency);
    const repetitions = Number(values.k);
    const maxRequests = Number(values["max-requests"]);
    if (!Number.isSafeInteger(concurrency) || concurrency < 1) throw new Error("--concurrency must be a positive integer.");
    if (!Number.isSafeInteger(repetitions) || repetitions < 1) throw new Error("--k must be a positive integer.");
    if (!Number.isSafeInteger(maxRequests) || maxRequests < 1) throw new Error("--max-requests must be a positive integer.");
    const limit = values.limit !== undefined ? (values.limit.trim() ? Number(values.limit) : Number.NaN) : undefined;
    if (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1)) throw new Error("--limit must be a positive integer.");
    const posNum = (raw: string | undefined, name: string) => {
      if (raw === undefined) return undefined;
      const n = raw.trim() ? Number(raw) : Number.NaN;
      if (!Number.isFinite(n) || n <= 0) throw new Error(`--${name} must be a positive number.`);
      return n;
    };
    const maxAgentTimeoutSec = posNum(values["max-agent-timeout-sec"], "max-agent-timeout-sec");
    const maxVerifierTimeoutSec = posNum(values["max-verifier-timeout-sec"], "max-verifier-timeout-sec");

    const summary = await runHarborBenchmark({
      tasksPath: values.tasks ?? "",
      profilePath: values.profile,
      suites,
      outputDir: values.out,
      baseConfig,
      endpoints,
      concurrency,
      repetitions,
      filter: values.filter,
      limit,
      tools: parseToolList(values.tools),
      enableWebTools: values.web,
      historyMode: historyRaw,
      thinkingLevel: values.thinking,
      maxRequests,
      maxAgentTimeoutSec,
      maxVerifierTimeoutSec,
      containerNetwork: netRaw,
      verifierEnv: parseKeyValueFlags(values["verifier-env"]),
      appendSystemPrompt: values["append-system-prompt"],
      cleanupContextImages: values["cleanup-context-images"],
      resume: !values["no-resume"],
      onTrialComplete: (rec, sum) => {
        console.log(JSON.stringify({
          trial: rec.trialId,
          status: rec.status,
          reward: rec.reward,
          requests: rec.requests,
          durationSec: rec.durationSec,
          endpoint: rec.endpoint,
          progress: `${sum.totals.finished}/${sum.totals.planned}`,
          points: `${sum.totals.totalPoints}/${sum.totals.maxPoints}`,
          meanReward: sum.totals.meanReward,
        }));
      },
    });
    console.log(JSON.stringify({
      summary: summary.totals,
      ...(summary.throughput ? { throughput: summary.throughput } : {}),
      ...(summary.byAxis ? { byAxis: summary.byAxis.map((a) => ({ axis: a.axisId, scorePct: a.scorePct, points: a.totalPoints, maxPoints: a.maxPoints, passed: a.passed, nonZero: a.nonZero })) } : {}),
      byStatus: summary.byStatus,
    }));
    if (summary.totals.infraErrors > 0) process.exitCode = 2;
  }
} catch (error) {
  console.error(`rwkv-pi harbor: ${error instanceof Error ? error.message : String(error)}`);
  process.exitCode = 1;
}
