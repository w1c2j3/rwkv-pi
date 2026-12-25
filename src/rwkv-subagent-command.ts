import { existsSync, mkdirSync, readFileSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { createProvider, type Model } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { envInteger, readConfig } from "./config.js";
import { sha256 } from "./provenance.js";
import { createRwkvModel } from "./provider.js";
import { MAX_PLAN_STEPS, SubagentPlan } from "./subagent-plan.js";
import { reportSubagentUsage, subagentLimits, SubagentManager, type Subagent } from "./subagents.js";
import { runRwkvBatchGenerate, type BatchGenerateSummary } from "./rwkv-batch-generate.js";
import type { RwkvInspectorStore } from "./rwkv-inspector.js";

const WIDGET_KEY = "rwkv-subagent-hud";
const STATUS_KEY = "rwkv-subagents";
const ANSWER_CHARS = 6000;
const READ_TOOLS = new Set(["read", "grep", "find", "ls", "web_search", "web_fetch"]);
export const SUBAGENT_CMD_TOOLS = [
  "rwkv_batch_generate",
  "subagent_plan",
  "subagent_start",
  "subagent_status",
  "subagent_wait",
  "subagent_diff",
  "subagent_apply",
  "subagent_reject",
  "subagent_cancel",
] as const;
const CONTROL_TOOLS = new Set<string>(SUBAGENT_CMD_TOOLS);

function buildDelegationPromptSuffix(mainModelLabel: string, rwkvModelLabel: string): string {
  return (
    "【/rwkv-subagent 协同编排模式已开启】\n" +
    `分工约束：你（${mainModelLabel}）负责全局规划、只读定位、内容/规格拆解与质量审查；所有具体文件编写、批量内容/网页/代码生成、代码修改、命令运行与验证测试全部派发给 RWKV（${rwkvModelLabel}）并发完成。用户只需自然描述目标，无需指定怎么调用子 Agent。\n` +
    "1. **批量单步生成优先用 `rwkv_batch_generate`**：凡是批量转 HTML 网页、PPT 逐页转网页、批量写文档/章节、生成多个独立源码文件或并行文本转换/摘要，**优先直接调用 `rwkv_batch_generate`**（单步高并发直出并落盘，支持一次最多 64 个文件、共享 `sharedSystemPrompt` 命中前缀缓存，零 bash 踩坑与零工具死循环）。生成后你可用 `read` 抽检确认。\n" +
    `2. **交互式工具任务再用 \`subagent_plan\` / \`subagent_start\`**：仅当需要编辑现有代码、运行命令/测试或提取二进制文件（如 docx）时派发多轮 RWKV 子 Agent（1–${MAX_PLAN_STEPS} 步无依赖并行）。注意：子 Agent 跑在**根目录只读**的 bwrap 沙盒中，严禁让其执行 \`apt-get\` / \`pip install\` 安装系统包；简单只读命令或二进制提取请给精确单条命令并设 \`write: false, maxRequests: 6\`。\n` +
    "3. 对已完成的写子任务依次 `subagent_diff` 审查后 `subagent_apply` 合入主工作区；若不满意可用 `subagent_reject` 打回重派。严禁主模型越权直接写文件或跑命令。\n" +
    "4. 遇到失败如实说明并调整粒度重派，全程使用简明简体中文沟通与总结。"
  );
}

interface MainOrchestratorUsage {
  responses: number;
  inputMissTokens: number;
  cacheHitTokens: number;
  outputTokens: number;
  readToolCalls: number;
}

interface DirectRwkvUsage {
  responses: number;
  inputTokens: number;
  outputTokens: number;
  toolCalls: number;
}

interface GenericTeacherEndpoint {
  baseUrl: string;
  modelId: string;
  apiKey: string;
  contextWindow: number;
  maxTokens: number;
}

type OrchestratorVariant = "teacher" | "chat" | "reasoner";

const DS_PROVIDER_ID = "deepseek-main";
const TEACHER_PROVIDER_ID = "teacher";

function readKeyFile(file: string): string {
  if (!existsSync(file)) return "";
  let raw: string;
  try {
    raw = readFileSync(file, "utf8");
  } catch {
    return "";
  }
  if (file.endsWith(".env.local") || file.includes(".env")) {
    const m = /^(?:DEEPSEEK_API_KEY|TEACHER_API_KEY)=(.+)$/m.exec(raw);
    if (m?.[1]) return m[1].trim().replace(/^['"]|['"]$/g, "");
  }
  return raw.trim();
}

function resolveGenericTeacherEndpoint(env: NodeJS.ProcessEnv = process.env): GenericTeacherEndpoint | undefined {
  const baseUrlRaw = env.TEACHER_BASE_URL?.trim();
  const modelId = env.TEACHER_MODEL?.trim();
  if (!baseUrlRaw || !modelId) return undefined;
  const kind = (env.TEACHER_KIND?.trim() || "qwen").toLowerCase();
  if (kind === "deepseek") return undefined;
  const baseUrl = baseUrlRaw.replace(/\/+$/, "");
  const keyFile = env.TEACHER_API_KEY_FILE?.trim();
  const apiKey = env.TEACHER_API_KEY?.trim() || (keyFile ? readKeyFile(keyFile) : "") || "rwkv-local";
  const contextWindow = envInteger(env, "TEACHER_CONTEXT_WINDOW", 131072, 1024);
  const rawMaxTokens = envInteger(env, "TEACHER_MAX_TOKENS", 16384, 1);
  const maxTokens = rawMaxTokens >= contextWindow ? Math.max(1024, Math.floor(contextWindow / 4)) : rawMaxTokens;
  return { baseUrl, modelId, apiKey, contextWindow, maxTokens };
}

function createGenericTeacherModel(cfg: GenericTeacherEndpoint): Model<"openai-completions"> {
  return {
    id: cfg.modelId,
    name: `${cfg.modelId} (主规划)`,
    provider: TEACHER_PROVIDER_ID,
    api: "openai-completions",
    baseUrl: cfg.baseUrl,
    reasoning: true,
    input: ["text"],
    contextWindow: cfg.contextWindow,
    maxTokens: cfg.maxTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    compat: {
      supportsStore: false,
      supportsDeveloperRole: false,
      supportsReasoningEffort: false,
      supportsStrictMode: false,
      maxTokensField: "max_tokens",
    },
  };
}

function resolveDeepSeekApiKey(env: NodeJS.ProcessEnv = process.env): string {
  const teacherIsCustom = Boolean(resolveGenericTeacherEndpoint(env));
  const direct = env.DEEPSEEK_API_KEY?.trim()
    || (!teacherIsCustom ? env.TEACHER_API_KEY?.trim() : "")
    || env.RWKV_WEB_API_KEY?.trim();
  if (direct) return direct;
  const candidates = [
    !teacherIsCustom ? env.TEACHER_API_KEY_FILE?.trim() : undefined,
    join(homedir(), ".config/rwkv-pi/deepseek.key"),
    join(homedir(), ".config/rwkv-pi-paid-pilot/deepseek.key"),
  ].filter((p): p is string => Boolean(p));
  for (const file of candidates) {
    const key = readKeyFile(file);
    if (key) return key;
  }
  return "";
}

function resolveSubagentDataDir(env: NodeJS.ProcessEnv = process.env): string {
  const configured = env.RWKV_PI_DATA_ROOT?.trim();
  if (configured && existsSync(configured)) {
    const dir = join(realpathSync(configured), "runs", "subagents");
    mkdirSync(dir, { recursive: true });
    return realpathSync(dir);
  }
  const fallback = join(homedir(), ".local", "share", "rwkv-pi", "runs", "subagents");
  mkdirSync(fallback, { recursive: true });
  return realpathSync(fallback);
}

function createDeepSeekModels(baseUrl: string): { chat: Model<"openai-completions">; reasoner: Model<"openai-completions"> } {
  const common = {
    provider: DS_PROVIDER_ID,
    api: "openai-completions" as const,
    baseUrl,
    input: ["text"] as ("text")[],
    contextWindow: 131072,
    maxTokens: 8192,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  };
  return {
    chat: {
      ...common,
      id: "deepseek-chat",
      name: "DeepSeek V3.2 Chat (主规划)",
      reasoning: false,
      compat: { supportsStore: false, supportsDeveloperRole: false, supportsReasoningEffort: false, supportsStrictMode: false, maxTokensField: "max_tokens" },
    },
    reasoner: {
      ...common,
      id: "deepseek-reasoner",
      name: "DeepSeek R1/V3.2 Reasoner (深度主规划)",
      reasoning: true,
      maxTokens: 16384,
      compat: {
        supportsStore: false,
        supportsDeveloperRole: false,
        supportsReasoningEffort: false,
        supportsStrictMode: false,
        maxTokensField: "max_tokens",
        requiresReasoningContentOnAssistantMessages: true,
      },
    },
  };
}

function fmtTok(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function pct(part: number, total: number): string {
  if (total <= 0) return "0.0%";
  return `${((part / total) * 100).toFixed(1)}%`;
}

function summaryItem(agent: Subagent, withAnswer: boolean) {
  const seconds = agent.startedAt ? Math.round(((agent.finishedAt ?? Date.now()) - agent.startedAt) / 1000) : 0;
  return {
    id: agent.id,
    name: agent.name,
    state: agent.state,
    write: agent.write,
    requests: agent.requests,
    toolCalls: agent.toolCalls,
    toolErrors: agent.toolErrors,
    inputTokens: agent.work.inputTokens,
    outputTokens: agent.work.outputTokens,
    seconds,
    ...(agent.lastTool && !agent.finishedAt ? { lastTool: agent.lastTool } : {}),
    ...(agent.error ? { error: agent.error } : {}),
    ...(withAnswer && agent.answer ? { answer: agent.answer.length > ANSWER_CHARS ? agent.answer.slice(0, ANSWER_CHARS) + "…(truncated)" : agent.answer } : {}),
    ...(agent.changes ? {
      changedFiles: agent.changes.map((c) => `${c.kind}: ${c.path}`),
      diffLines: `+${agent.addedLines ?? 0}/-${agent.removedLines ?? 0}`,
      applied: agent.applied === true,
    } : {}),
  };
}

const jsonResult = (value: unknown) => ({
  content: [{ type: "text" as const, text: JSON.stringify(value, null, 2) }],
  details: value,
});

export function installRwkvSubagentCommand(pi: ExtensionAPI, hostCwd: string, inspector?: RwkvInspectorStore): void {
  if (
    process.env.RWKV_IS_CHILD_SUBAGENT === "1" ||
    process.argv.some((arg) => /(?:^|[/\\])(subagent|orchestrator)-extension\.[jt]s$/.test(arg))
  ) {
    return;
  }

  const rwkvConfig = readConfig();
  const rwkvModel = createRwkvModel(rwkvConfig);
  const deepseekBaseUrl = (process.env.DEEPSEEK_BASE_URL?.trim() || "https://api.deepseek.com/v1").replace(/\/+$/, "");
  const dsModels = createDeepSeekModels(deepseekBaseUrl);
  const initialApiKey = resolveDeepSeekApiKey();
  const initialTeacher = resolveGenericTeacherEndpoint();

  let enabled = false;
  let activeVariant: OrchestratorVariant = initialTeacher ? "teacher" : "chat";
  let teacherEndpoint: GenericTeacherEndpoint | undefined = initialTeacher;
  let teacherModel: Model<"openai-completions"> | undefined = initialTeacher ? createGenericTeacherModel(initialTeacher) : undefined;
  let dsProviderRegistered = false;
  let teacherProviderRegistered = false;
  let toolsRegistered = false;

  function registerTeacherProvider(cfg: GenericTeacherEndpoint) {
    teacherEndpoint = cfg;
    teacherModel = createGenericTeacherModel(cfg);
    if (teacherProviderRegistered) return;
    teacherProviderRegistered = true;
    pi.registerProvider(createProvider({
      id: TEACHER_PROVIDER_ID,
      name: `Teacher (${cfg.modelId})`,
      baseUrl: cfg.baseUrl,
      models: [teacherModel],
      api: openAICompletionsApi(),
      auth: {
        apiKey: {
          name: "Teacher API Key",
          resolve: async () => ({ auth: { apiKey: resolveGenericTeacherEndpoint()?.apiKey || cfg.apiKey } }),
        },
      },
    }));
  }

  function registerDeepSeekProvider(apiKey: string) {
    if (dsProviderRegistered) return;
    dsProviderRegistered = true;
    pi.registerProvider(createProvider({
      id: DS_PROVIDER_ID,
      name: "DeepSeek (Orchestrator)",
      baseUrl: deepseekBaseUrl,
      models: [dsModels.chat, dsModels.reasoner],
      api: openAICompletionsApi(),
      auth: {
        apiKey: {
          name: "DeepSeek API Key",
          resolve: async () => ({ auth: { apiKey: resolveDeepSeekApiKey() || apiKey } }),
        },
      },
    }));
  }

  // Pre-register passive provider metadata at load time when configured so pi's async
  // credential snapshot (`hasConfiguredAuth`) is already ready when `/rwkv-subagent` is invoked.
  // Default model, tools, and prompts remain 100% pure RWKV unless explicitly enabled or RWKV_SUBAGENT_AUTO is set.
  if (initialTeacher) registerTeacherProvider(initialTeacher);
  if (initialApiKey) registerDeepSeekProvider(initialApiKey);

  let baselineRwkvTools: string[] | undefined;
  let manager: SubagentManager | undefined;
  let lastCtx: ExtensionContext | undefined;
  let subagentsCountAtTurnStart = 0;
  let batchRunsAtTurnStart = 0;

  const plan = new SubagentPlan();
  const reviewed = new Map<string, string>();
  const mainUsage: MainOrchestratorUsage = { responses: 0, inputMissTokens: 0, cacheHitTokens: 0, outputTokens: 0, readToolCalls: 0 };
  const directRwkv: DirectRwkvUsage = { responses: 0, inputTokens: 0, outputTokens: 0, toolCalls: 0 };
  const batchHistory: Array<{ id: string; summary: BatchGenerateSummary }> = [];
  let activeBatchStatus = "";

  function activeMainModelId(): string {
    if (activeVariant === "teacher") return teacherModel?.id ?? resolveGenericTeacherEndpoint()?.modelId ?? "teacher";
    return activeVariant === "reasoner" ? "deepseek-reasoner" : "deepseek-chat";
  }

  function activeMainLabel(): string {
    const id = activeMainModelId();
    return activeVariant === "teacher" ? `${id} (自有卡)` : id;
  }

  function computeMetrics() {
    const subs = manager?.list() ?? [];
    let subResponses = 0, subIn = 0, subOut = 0, subTools = 0;
    let appliedFiles = 0, addedLines = 0, removedLines = 0;
    for (const a of subs) {
      subResponses += a.work.responses;
      subIn += a.work.inputTokens;
      subOut += a.work.outputTokens;
      subTools += a.work.toolCalls;
      if (a.applied) {
        appliedFiles += a.appliedFiles?.length ?? a.changes?.length ?? 0;
        addedLines += a.addedLines ?? 0;
        removedLines += a.removedLines ?? 0;
      }
    }
    let batchResponses = 0, batchIn = 0, batchOut = 0, batchTools = 0;
    for (const b of batchHistory) {
      batchResponses += b.summary.total;
      batchIn += b.summary.totalInputTokens;
      batchOut += b.summary.totalOutputTokens;
      batchTools += b.summary.succeeded;
      appliedFiles += b.summary.writtenFiles.length;
      addedLines += b.summary.totalAddedLines;
    }
    const totalRwkvResponses = directRwkv.responses + subResponses + batchResponses;
    const totalRwkvIn = directRwkv.inputTokens + subIn + batchIn;
    const totalRwkvOut = directRwkv.outputTokens + subOut + batchOut;
    const totalRwkvTools = directRwkv.toolCalls + subTools + batchTools;

    const totalTools = totalRwkvTools + mainUsage.readToolCalls;
    const totalOut = totalRwkvOut + mainUsage.outputTokens;
    const mainTotalIn = mainUsage.inputMissTokens + mainUsage.cacheHitTokens;

    return {
      subs,
      subResponses, subIn, subOut, subTools,
      totalRwkvResponses, totalRwkvIn, totalRwkvOut, totalRwkvTools,
      totalTools, totalOut, mainTotalIn,
      appliedFiles, addedLines, removedLines,
    };
  }

  function refreshHud(ctx?: ExtensionContext) {
    if (inspector) {
      const modeLabel = enabled
        ? `主规划: ${activeMainLabel()} ⇄ 子执行: RWKV (${rwkvConfig.modelId})`
        : "";
      inspector.syncSubagents(manager?.list() ?? [], {
        modeLabel,
        getDiff: manager ? (id) => manager!.diff(id, 6000) : undefined,
      });
    }
    const ui = (ctx ?? lastCtx)?.ui;
    if (!ui) return;
    if (!enabled) {
      ui.setWidget(WIDGET_KEY, undefined);
      ui.setStatus(STATUS_KEY, undefined);
      return;
    }
    const m = computeMetrics();
    const running = m.subs.filter((a) => a.state === "running");
    const done = m.subs.filter((a) => a.state === "completed").length;
    const failed = m.subs.filter((a) => a.finishedAt && a.state !== "completed").length;
    const batchDone = batchHistory.reduce((n, b) => n + b.summary.succeeded, 0);
    const activeAction = activeBatchStatus
      ? activeBatchStatus
      : running[0]?.lastTool
        ? `正在执行: ${running[0].name} → ${running[0].lastTool.slice(0, 58)}`
        : m.subs.length || batchHistory.length
          ? `子Agent: ${done}/${m.subs.length} 完成${failed ? ` · ${failed} 异常` : ""}${batchDone ? ` · 批量直出 ${batchDone} 项` : ""}`
          : "等待主Agent拆解规划并派发 RWKV 任务…";

    const mainLabel = activeMainLabel();
    const lines = [
      `┌─ ◆ /rwkv-subagent 已启用 │ 主规划: ${mainLabel} ⇄ 子执行: RWKV (${rwkvConfig.modelId}) │ /rwkv-subagent off 切回纯RWKV`,
      `│ 并发状态: ${running.length} 运行中 · ${done}/${m.subs.length} 完成 │ ${activeAction}`,
      `└─ RWKV 工作量: 工具/任务 ${m.totalRwkvTools}/${m.totalTools} (${pct(m.totalRwkvTools, m.totalTools)}) │ 文件写入 +${m.addedLines}/-${m.removedLines} 行 (${m.appliedFiles} 文件) │ 生成Token ${fmtTok(m.totalRwkvOut)} (${pct(m.totalRwkvOut, m.totalOut)})`,
    ];
    ui.setWidget(WIDGET_KEY, lines, { placement: "aboveEditor" });
    ui.setStatus(STATUS_KEY, `RWKV干活 ${pct(m.totalRwkvTools, m.totalTools)} · 写入 ${m.appliedFiles} 文件 (+${m.addedLines}/-${m.removedLines}行)`);
  }

  function buildMarkdownReport(): string {
    const m = computeMetrics();
    const mainLabel = activeMainLabel();
    const modeLabel = enabled
      ? `${mainLabel} 主规划 + RWKV (${rwkvConfig.modelId}) 并发执行`
      : `纯 RWKV (${rwkvConfig.modelId}) 独立完成全部工作`;

    const batchLines = batchHistory.map((b) => {
      const s = b.summary;
      const filesTag = s.writtenFiles.length ? ` | 写入 ${s.writtenFiles.length} 文件 (+${s.totalAddedLines} 行)` : " | 内存返回";
      return `- \`${b.id}\` **并发批量直出** [${s.succeeded}/${s.total} 成功]：输入 ${fmtTok(s.totalInputTokens)} / 输出 ${fmtTok(s.totalOutputTokens)} tok · ${(s.elapsedMs / 1000).toFixed(1)}s (${s.aggregateTokPerSec} tok/s)${filesTag}`;
    });
    const detailLines = [
      ...batchLines,
      ...m.subs.map((a) => {
        const sec = a.startedAt ? Math.round(((a.finishedAt ?? Date.now()) - a.startedAt) / 1000) : 0;
        const editTag = a.write ? ` | 改动 +${a.addedLines ?? 0}/-${a.removedLines ?? 0} 行${a.applied ? " (已合入)" : ""}` : " | 只读核查";
        return `- \`${a.id}\` **${a.name}** [${a.state}]：${a.requests} 轮推理 · ${a.toolCalls} 次工具 · 输入 ${fmtTok(a.work.inputTokens)} / 输出 ${fmtTok(a.work.outputTokens)} tok · ${sec}s${editTag}`;
      }),
    ];
    const subLines = detailLines.length
      ? detailLines.join("\n")
      : "- （尚未派发子任务，所有工作均由主 RWKV 直接执行）";

    return [
      `### ◆ RWKV 工作量分担报告`,
      `- **当前模式**：${modeLabel}`,
      ``,
      `| 维度 | RWKV 执行 | ${mainLabel} 主规划 | RWKV 承担占比 |`,
      `| :--- | :---: | :---: | :---: |`,
      `| **工具 / 批量任务执行** | **${m.totalRwkvTools} 次** | ${mainUsage.readToolCalls} 次 (仅只读) | **${pct(m.totalRwkvTools, m.totalTools)}** |`,
      `| **模型推理轮数** | **${m.totalRwkvResponses} 轮** | ${mainUsage.responses} 轮 | **${pct(m.totalRwkvResponses, m.totalRwkvResponses + mainUsage.responses)}** |`,
      `| **处理上下文输入 Token** | **${fmtTok(m.totalRwkvIn)}** | ${fmtTok(m.mainTotalIn)} (缓存命中 ${fmtTok(mainUsage.cacheHitTokens)}) | **${pct(m.totalRwkvIn, m.totalRwkvIn + m.mainTotalIn)}** |`,
      `| **生成输出 Token** (含思考与产出) | **${fmtTok(m.totalRwkvOut)}** | ${fmtTok(mainUsage.outputTokens)} | **${pct(m.totalRwkvOut, m.totalOut)}** |`,
      `| **落盘文件修改** | **${m.appliedFiles} 个文件 (+${m.addedLines} / -${m.removedLines} 行)** | 0 行 (严禁代写) | **100.0%** |`,
      ``,
      `#### ❖ RWKV 执行明细`,
      subLines,
    ].join("\n");
  }

  let hudTimer: ReturnType<typeof setTimeout> | undefined;
  let lastHudAt = 0;

  function scheduleHudRefresh(ctx?: ExtensionContext, immediate = false) {
    if (immediate) {
      if (hudTimer) { clearTimeout(hudTimer); hudTimer = undefined; }
      lastHudAt = Date.now();
      refreshHud(ctx);
      return;
    }
    const elapsed = Date.now() - lastHudAt;
    if (elapsed >= 150) {
      lastHudAt = Date.now();
      refreshHud(ctx);
      return;
    }
    if (!hudTimer) {
      hudTimer = setTimeout(() => {
        hudTimer = undefined;
        lastHudAt = Date.now();
        refreshHud(ctx);
      }, 150 - elapsed);
      hudTimer.unref?.();
    }
  }

  const reportedUsage = new Set<string>();
  function getManager(ctx: ExtensionContext): SubagentManager {
    lastCtx = ctx;
    manager ??= new SubagentManager(hostCwd, undefined, resolveSubagentDataDir(), (agent) => {
      reportSubagentUsage(pi, rwkvConfig.modelId, agent, reportedUsage);
      scheduleHudRefresh(ctx, Boolean(agent.finishedAt));
      if (agent.finishedAt && ctx.isIdle()) {
        ctx.ui.notify(`RWKV 子 Agent ${agent.name} (${agent.id}) 已结束: ${agent.state}`, agent.state === "completed" ? "info" : "warning");
      }
    });
    return manager;
  }

  function ensureSubagentToolsRegistered() {
    if (toolsRegistered) return;
    toolsRegistered = true;

    pi.registerTool({
      name: "rwkv_batch_generate",
      label: "RWKV 并发批量直出",
      defaultActive: false,
      promptSnippet: "Generate up to 64 files/HTML pages/docs in parallel via single-shot RWKV calls (zero bash loops)",
      description: "高并发单步直调 RWKV 批量生成文件或文本（如批量转 HTML 幻灯片、文档章节、独立代码文件、并行文本摘要）。零多轮 bash 循环与 JSON 转义截断，支持一次 1–64 项并发执行并直接写入工作区（write=true 默认）或返回内容（write=false）。",
      parameters: Type.Object({
        sharedSystemPrompt: Type.Optional(Type.String({ description: "所有子项共享的系统提示词（如统一视觉配色、排版模板与输出规范），利于 RWKV 前缀缓存加速。" })),
        write: Type.Optional(Type.Boolean({ description: "默认 true，自动清洗并直接写入每项的 path；false 则不落盘直接返回各子项文本。" })),
        concurrency: Type.Optional(Type.Integer({ minimum: 1, maximum: 64, description: "并发度，默认取 RWKV_SUBAGENT_CONCURRENCY（上限 64）。" })),
        timeoutSeconds: Type.Optional(Type.Integer({ minimum: 10, maximum: 600, description: "单项超时秒数，默认 240。" })),
        tasks: Type.Array(Type.Object({
          name: Type.Optional(Type.String({ description: "易读名称（如 slide_01）。" })),
          path: Type.Optional(Type.String({ description: "相对工作区的输出路径（write=true 时必填，如 slides/slide_01.html）。" })),
          prompt: Type.String({ description: "完整自包含的生成指令与源素材内容。" }),
          systemPrompt: Type.Optional(Type.String({ description: "单项补充系统提示词。" })),
          format: Type.Optional(Type.Union([Type.Literal("html"), Type.Literal("markdown"), Type.Literal("code"), Type.Literal("raw")])),
          maxTokens: Type.Optional(Type.Integer({ minimum: 256, maximum: 16384 })),
          temperature: Type.Optional(Type.Number({ minimum: 0, maximum: 1.5 })),
        }), { minItems: 1, maxItems: 64 }),
      }),
      async execute(_id, params, signal, onUpdate, ctx) {
        const batchId = `batch-${batchHistory.length + 1}`;
        activeBatchStatus = `批量直出 ${batchId}: 0/${params.tasks.length} 完成…`;
        refreshHud(ctx);
        try {
          const summary = await runRwkvBatchGenerate(ctx.cwd || hostCwd, rwkvConfig, params, {
            signal,
            maxConcurrency: subagentLimits().concurrency,
            onItemComplete: (item, done, total) => {
              activeBatchStatus = `批量直出 ${batchId}: ${done}/${total} 完成 (${item.name}: ${item.status === "ok" ? `${item.outputTokens}tok` : "err"})`;
              scheduleHudRefresh(ctx, done === total);
              onUpdate?.({
                content: [{ type: "text", text: `${batchId}: ${done}/${total} — ${item.name} [${item.status}] ${item.path ?? ""} (${item.lines} 行, ${item.outputTokens} tok, ${(item.elapsedMs / 1000).toFixed(1)}s)` }],
                details: undefined,
              });
            },
          });
          batchHistory.push({ id: batchId, summary });
          if (typeof pi.appendUsage === "function" && (summary.totalInputTokens > 0 || summary.totalOutputTokens > 0)) {
            pi.appendUsage({
              kind: "subagent",
              provider: "rwkv",
              model: rwkvConfig.modelId,
              usage: {
                input: summary.totalInputTokens,
                output: summary.totalOutputTokens,
                cacheRead: 0,
                cacheWrite: 0,
                totalTokens: summary.totalInputTokens + summary.totalOutputTokens,
                cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
              },
              note: `${batchId} rwkv_batch_generate (${summary.succeeded}/${summary.total} ok)`,
            });
          }
          return jsonResult({ batchId, ...summary });
        } finally {
          activeBatchStatus = "";
          refreshHud(ctx);
        }
      },
    });

    pi.registerTool({
      name: "subagent_plan",
      label: "规划 RWKV 子任务",
      defaultActive: false,
      promptSnippet: "Record concrete parallel Chinese steps for RWKV subagents",
      description: `制定简洁目标与交给 RWKV 子 Agent 执行的具体中文步骤（1–${MAX_PLAN_STEPS} 步）。明确标记 write（写文件/改代码/跑命令设为 true，纯分析设为 false）。无依赖步骤将并发启动。`,
      parameters: Type.Object({
        goal: Type.String(),
        steps: Type.Array(Type.Object({
          name: Type.String(),
          task: Type.String({ description: "完整清晰的中文指令：指明相对路径、产出内容或目标要求以及验收方式。" }),
          write: Type.Boolean(),
          dependsOn: Type.Optional(Type.Array(Type.String())),
          maxRequests: Type.Optional(Type.Integer({ minimum: 1 })),
          timeoutSeconds: Type.Optional(Type.Integer({ minimum: 1 })),
        }), { minItems: 1, maxItems: MAX_PLAN_STEPS }),
      }),
      async execute(_id, params, _signal, _update, ctx) {
        const p = plan.set(params.goal, params.steps, getManager(ctx).list());
        refreshHud(ctx);
        return jsonResult(p);
      },
    });

    pi.registerTool({
      name: "subagent_start",
      label: "启动 RWKV 子 Agent",
      defaultActive: false,
      description: "并发派发 subagent_plan 中已就绪的步骤（省略 steps 则派发全部就绪步骤）。每个写步骤在独立 bwrap 沙盒副本中由 RWKV 并发执行。",
      promptSnippet: "Dispatch parallel RWKV subagents in isolated sandboxes",
      parameters: Type.Object({ steps: Type.Optional(Type.Array(Type.String(), { minItems: 1, maxItems: MAX_PLAN_STEPS })) }),
      async execute(_id, params, _signal, _update, ctx) {
        const m = getManager(ctx);
        const steps = plan.prepare(params.steps, m.list());
        const started = m.start(steps);
        plan.started(steps, started);
        refreshHud(ctx);
        return jsonResult({ started: started.map((a) => summaryItem(a, false)), next: "调用 subagent_wait 等待完成并获取结果。" });
      },
    });

    pi.registerTool({
      name: "subagent_status",
      label: "查询 RWKV 子 Agent 状态",
      defaultActive: false,
      promptSnippet: "Inspect live RWKV subagent status non-blockingly",
      description: "非阻塞查看各 RWKV 子 Agent 当前状态、轮数、工具调用与耗时。",
      parameters: Type.Object({ ids: Type.Optional(Type.Array(Type.String())) }),
      async execute(_id, params, _signal, _update, ctx) {
        return jsonResult(getManager(ctx).list(params.ids).map((a) => summaryItem(a, false)));
      },
    });

    pi.registerTool({
      name: "subagent_wait",
      label: "等待 RWKV 子 Agent 完成",
      defaultActive: false,
      promptSnippet: "Wait for running RWKV subagents and collect results",
      description: "等待指定（默认全部）RWKV 子 Agent 执行完毕，返回总结、Token 用量与改动文件清单。",
      parameters: Type.Object({
        ids: Type.Optional(Type.Array(Type.String())),
        timeoutSeconds: Type.Optional(Type.Integer({ minimum: 1, maximum: 3600 })),
      }),
      async execute(_id, params, signal, onUpdate, ctx) {
        const m = getManager(ctx);
        const ticker = setInterval(() => {
          const list = m.list(params.ids);
          refreshHud(ctx);
          onUpdate?.({
            content: [{ type: "text", text: list.map((a) => `${a.id} (${a.name}): ${a.state} · ${a.requests}轮 · ${a.toolCalls}次工具${a.lastTool ? ` · ${a.lastTool.slice(0, 60)}` : ""}`).join("\n") }],
            details: undefined,
          });
        }, 2500);
        try {
          const list = await m.wait(params.ids, (params.timeoutSeconds ?? 600) * 1000, signal);
          refreshHud(ctx);
          return jsonResult(list.map((a) => summaryItem(a, true)));
        } finally {
          clearInterval(ticker);
        }
      },
    });

    pi.registerTool({
      name: "subagent_diff",
      label: "审查 RWKV 子 Agent 代码改动",
      defaultActive: false,
      promptSnippet: "Review unified diff from a finished write subagent before applying",
      description: "查看已完成写子任务的 unified diff 补丁（应用修改前必须先审查 diff）。",
      parameters: Type.Object({ id: Type.String() }),
      async execute(_id, params, _signal, _update, ctx) {
        const m = getManager(ctx);
        const agent = m.list([params.id])[0]!;
        if (!agent.finishedAt) throw new Error("请先通过 subagent_wait 等待该子任务完成。");
        const fullDiff = m.diff(params.id, Infinity);
        reviewed.set(params.id, sha256(fullDiff));
        const displayDiff = fullDiff.length > 12000 ? `${fullDiff.slice(0, 12000)}\n… diff truncated (${fullDiff.length} chars)` : fullDiff;
        return { content: [{ type: "text" as const, text: displayDiff }], details: undefined };
      },
    });

    pi.registerTool({
      name: "subagent_apply",
      label: "应用 RWKV 子 Agent 修改",
      defaultActive: false,
      promptSnippet: "Merge reviewed subagent file changes into workspace",
      description: "将已通过 subagent_diff 审查的 RWKV 子任务文件修改安全合并回当前工作区。",
      parameters: Type.Object({ id: Type.String(), files: Type.Optional(Type.Array(Type.String())) }),
      async execute(_id, params, _signal, _update, ctx) {
        const m = getManager(ctx);
        if (!reviewed.has(params.id) || reviewed.get(params.id) !== sha256(m.diff(params.id, Infinity))) {
          throw new Error("请先调用 subagent_diff 审查最新补丁后再执行 subagent_apply。");
        }
        const applied = m.apply(params.id, params.files);
        reviewed.delete(params.id);
        refreshHud(ctx);
        return jsonResult(applied);
      },
    });

    pi.registerTool({
      name: "subagent_reject",
      label: "打回 RWKV 子 Agent 补丁",
      defaultActive: false,
      promptSnippet: "Reject an unapplied write step so it can be re-dispatched cleanly",
      description: "将审查未通过、尚未合入的写步骤标记为打回，随后可直接调用 subagent_start 重新派发该步，无需清空整份计划。",
      parameters: Type.Object({ step: Type.String({ description: "subagent_plan 中的步骤名。" }) }),
      async execute(_id, params, _signal, _update, ctx) {
        const m = getManager(ctx);
        const execId = plan.current?.executions[params.step];
        if (!execId) throw new Error(`当前计划中未找到步骤 "${params.step}" 的执行记录。`);
        const agent = m.list([execId])[0]!;
        if (!agent.finishedAt) throw new Error(`请先等待或取消 ${execId} 再打回步骤 "${params.step}"。`);
        if (agent.applied) throw new Error(`步骤 "${params.step}" (${execId}) 已合入主工作区，请用新计划步骤做后续修改。`);
        plan.reject(params.step);
        reviewed.delete(execId);
        refreshHud(ctx);
        return jsonResult({ rejected: params.step, previousId: execId, next: "可直接调用 subagent_start 重派该步骤，或调用 subagent_plan 调整指令。" });
      },
    });

    pi.registerTool({
      name: "subagent_cancel",
      label: "取消 RWKV 子 Agent",
      defaultActive: false,
      promptSnippet: "Cancel running or queued RWKV subagents",
      description: "终止未完成的 RWKV 子 Agent。",
      parameters: Type.Object({ ids: Type.Optional(Type.Array(Type.String())) }),
      async execute(_id, params, _signal, _update, ctx) {
        const cancelled = getManager(ctx).cancel(params.ids).map((a) => summaryItem(a, false));
        refreshHud(ctx);
        return jsonResult(cancelled);
      },
    });
  }

  // Register tool definitions at extension load time so pi's `_toolRegistry` indexes them;
  // `defaultActive: false` + `syncInactiveWhenDisabled()` keeps them 100% hidden in default pure-RWKV mode.
  ensureSubagentToolsRegistered();

  function syncInactiveWhenDisabled() {
    const active = pi.getActiveTools();
    if (!baselineRwkvTools) {
      baselineRwkvTools = active.filter((t) => !CONTROL_TOOLS.has(t));
    }
    if (!enabled && active.some((t) => CONTROL_TOOLS.has(t))) {
      pi.setActiveTools(baselineRwkvTools);
    }
  }

  function defaultVariant(): OrchestratorVariant {
    return resolveGenericTeacherEndpoint() ? "teacher" : "chat";
  }

  async function enableMode(variant: OrchestratorVariant, ctx: ExtensionContext): Promise<boolean> {
    lastCtx = ctx;
    let targetModel: Model<"openai-completions">;
    if (variant === "teacher") {
      const cfg = resolveGenericTeacherEndpoint();
      if (!cfg) {
        ctx.ui.notify("未配置主规划模型（请设置 TEACHER_BASE_URL 与 TEACHER_MODEL，例如 Qwen4-35B-A3B-Q8_0）。", "error");
        return false;
      }
      registerTeacherProvider(cfg);
      targetModel = teacherModel!;
    } else {
      const apiKey = resolveDeepSeekApiKey();
      if (!apiKey) {
        ctx.ui.notify("未找到 DEEPSEEK_API_KEY（可配置 DEEPSEEK_API_KEY，或设置 TEACHER_BASE_URL + TEACHER_MODEL 使用 Qwen4 等自有主模型）。", "error");
        return false;
      }
      registerDeepSeekProvider(apiKey);
      targetModel = variant === "reasoner" ? dsModels.reasoner : dsModels.chat;
    }
    if (!baselineRwkvTools) {
      baselineRwkvTools = pi.getActiveTools().filter((t) => !CONTROL_TOOLS.has(t));
    }
    ensureSubagentToolsRegistered();
    activeVariant = variant;
    const ok = await pi.setModel(targetModel);
    if (!ok) {
      ctx.ui.notify(`切换到 ${targetModel.id} 失败，请检查模型服务或密钥配置。`, "error");
      return false;
    }
    const readSubset = (baselineRwkvTools ?? ["read"]).filter((t) => READ_TOOLS.has(t));
    pi.setActiveTools([...readSubset, ...SUBAGENT_CMD_TOOLS]);
    enabled = true;
    refreshHud(ctx);
    ctx.ui.notify(
      `已开启 /rwkv-subagent 协同模式：主规划=${targetModel.id}，执行子Agent=RWKV (${rwkvConfig.modelId})。输入 /rwkv-subagent off 随时切回纯 RWKV。`,
      "info",
    );
    return true;
  }

  async function disableMode(ctx: ExtensionContext): Promise<void> {
    lastCtx = ctx;
    manager?.cancel();
    enabled = false;
    await pi.setModel(rwkvModel);
    if (baselineRwkvTools?.length) {
      pi.setActiveTools(baselineRwkvTools);
    }
    refreshHud(ctx);
    ctx.ui.notify(`已关闭 /rwkv-subagent：恢复纯 RWKV (${rwkvConfig.modelId}) 独立完成全部工作（零主规划模型调用）。`, "info");
  }

  pi.registerCommand("rwkv-subagent", {
    description: "开启/关闭主规划模型 (Qwen4/Teacher 或 DeepSeek) + RWKV 并发模式，或查看工作量 (on|off|teacher|qwen|chat|reasoner|status)",
    handler: async (rawArgs, ctx) => {
      lastCtx = ctx;
      const arg = (rawArgs ?? "").trim().toLowerCase();
      if (arg === "off" || arg === "disable" || arg === "stop") {
        await disableMode(ctx);
        return;
      }
      if (arg === "cost" || arg === "status" || arg === "stats" || arg === "report") {
        pi.sendMessage({ customType: "rwkv-subagent-report", content: buildMarkdownReport(), display: true });
        return;
      }
      if (arg === "teacher" || arg === "qwen" || arg === "qwen4") {
        await enableMode("teacher", ctx);
        return;
      }
      if (arg === "reasoner" || arg === "r1") {
        await enableMode("reasoner", ctx);
        return;
      }
      if (arg === "chat") {
        await enableMode("chat", ctx);
        return;
      }
      if (arg === "on" || arg === "enable") {
        await enableMode(defaultVariant(), ctx);
        return;
      }
      // Bare `/rwkv-subagent`: toggle ON if currently OFF; if already ON, show report + toggle hint
      if (!enabled) {
        await enableMode(defaultVariant(), ctx);
      } else {
        pi.sendMessage({ customType: "rwkv-subagent-report", content: buildMarkdownReport(), display: true });
        ctx.ui.notify("当前已处于 /rwkv-subagent 模式（输 /rwkv-subagent off 切回纯 RWKV，或 teacher/chat/reasoner 切换主规划模型）。", "info");
      }
    },
  });

  let autoApplied = false;
  async function maybeAutoEnable(ctx: ExtensionContext): Promise<void> {
    if (autoApplied) return;
    const auto = process.env.RWKV_SUBAGENT_AUTO?.trim().toLowerCase();
    if (!auto || auto === "0" || auto === "off" || auto === "false") return;
    autoApplied = true;
    if (auto === "reasoner" || auto === "r1") await enableMode("reasoner", ctx);
    else if (auto === "chat") await enableMode("chat", ctx);
    else if (auto === "teacher" || auto === "qwen" || auto === "qwen4") await enableMode("teacher", ctx);
    else if (auto === "1" || auto === "on" || auto === "true") await enableMode(defaultVariant(), ctx);
  }

  pi.on("session_start", async (_event, ctx) => {
    lastCtx = ctx;
    syncInactiveWhenDisabled();
    await maybeAutoEnable(ctx);
  });

  pi.on("before_agent_start", async (event, ctx) => {
    lastCtx = ctx;
    syncInactiveWhenDisabled();
    await maybeAutoEnable(ctx);
    const hasPending = manager?.list().some((a) => !a.finishedAt || (a.write && a.state === "completed" && !a.applied && (a.changes?.length ?? 0) > 0)) ?? false;
    if (!hasPending) {
      plan.reset();
      reviewed.clear();
    }
    subagentsCountAtTurnStart = manager?.list().length ?? 0;
    batchRunsAtTurnStart = batchHistory.length;
    const liveTools = pi.getActiveTools();
    if (event?.systemPromptOptions && Array.isArray(event.systemPromptOptions.selectedTools)) {
      event.systemPromptOptions.selectedTools = liveTools;
    }
    if (!enabled) return;
    const basePrompt = typeof event?.systemPrompt === "string" ? event.systemPrompt : "";
    const suffix = buildDelegationPromptSuffix(activeMainModelId(), rwkvConfig.modelId);
    return {
      systemPrompt: basePrompt ? `${basePrompt}\n\n${suffix}` : suffix,
    };
  });

  pi.on("tool_call", (event) => {
    if (!enabled) return;
    if (!READ_TOOLS.has(event.toolName) && !CONTROL_TOOLS.has(event.toolName)) {
      return { block: true, reason: `/rwkv-subagent 模式下主模型仅负责只读定位、规划与审查；请调用 subagent_plan / subagent_start 派发给 RWKV (${rwkvConfig.modelId}) 并发执行。` };
    }
  });

  pi.on("message_end", (event, ctx) => {
    lastCtx = ctx;
    const msg: any = event.message;
    if (msg?.role !== "assistant") return;
    const usage = msg.usage ?? {};
    if (msg.provider === DS_PROVIDER_ID || msg.provider === TEACHER_PROVIDER_ID) {
      mainUsage.responses++;
      const inMiss = Number.isSafeInteger(usage.input) && usage.input > 0 ? usage.input : 0;
      const cacheHit = Number.isSafeInteger(usage.cacheRead) && usage.cacheRead > 0 ? usage.cacheRead : 0;
      const outTok = Number.isSafeInteger(usage.output) && usage.output > 0 ? usage.output : 0;
      mainUsage.inputMissTokens += inMiss;
      mainUsage.cacheHitTokens += cacheHit;
      mainUsage.outputTokens += outTok;
    } else if (msg.provider === "rwkv") {
      directRwkv.responses++;
      for (const k of ["input", "cacheRead", "cacheWrite"]) {
        if (Number.isSafeInteger(usage[k]) && usage[k] > 0) directRwkv.inputTokens += usage[k];
      }
      if (Number.isSafeInteger(usage.output) && usage.output > 0) directRwkv.outputTokens += usage.output;
    }
    refreshHud(ctx);
  });

  pi.on("tool_execution_end", (event, ctx) => {
    lastCtx = ctx;
    if (CONTROL_TOOLS.has(event.toolName)) return;
    if (enabled || ctx.model?.provider === DS_PROVIDER_ID || ctx.model?.provider === TEACHER_PROVIDER_ID) {
      if (READ_TOOLS.has(event.toolName)) mainUsage.readToolCalls++;
    } else {
      directRwkv.toolCalls++;
    }
    refreshHud(ctx);
  });

  pi.on("agent_end", (_event, ctx) => {
    lastCtx = ctx;
    refreshHud(ctx);
    const currentSubs = manager?.list().length ?? 0;
    const currentBatches = batchHistory.length;
    if (enabled && (currentSubs > subagentsCountAtTurnStart || currentBatches > batchRunsAtTurnStart)) {
      subagentsCountAtTurnStart = currentSubs;
      batchRunsAtTurnStart = currentBatches;
      const report = buildMarkdownReport();
      if ((ctx as { hasUI?: boolean }).hasUI) {
        pi.sendMessage({ customType: "rwkv-subagent-report", content: report, display: true });
      } else {
        process.stderr.write(`\n${report}\n`);
      }
    }
  });

  pi.on("session_shutdown", () => {
    manager?.shutdown();
  });
}
