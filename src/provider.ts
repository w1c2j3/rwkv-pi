import { randomUUID } from "node:crypto";
import { createProvider, type Model, type Provider } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { isContinuationBackend, readConfig, type RwkvConfig } from "./config.js";
import { withRwkvTransport } from "./transport.js";

export { readConfig, type RwkvConfig } from "./config.js";

export function createRwkvModel(config: RwkvConfig = readConfig()): Model<"openai-completions"> {
  // The author's tokenizer has no BOS. Override our converted tokenizer's EOS-as-BOS default.
  const templateKwargs = (thinking: boolean) => ({ fake_cot_mode: !thinking, thinking, bos_token: "" });
  return {
    id: config.modelId,
    name: `RWKV (${config.modelId})`,
    provider: "rwkv",
    api: "openai-completions",
    baseUrl: config.baseUrl,
    reasoning: true,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: config.contextWindow,
    maxTokens: config.maxTokens,
    // The continuation adapter supplies the recorded RWKV sampling profile.
    samplingParams: { chat_template_kwargs: templateKwargs(true),
      ...(config.backend === "openai" && config.sampling?.temperature !== undefined ? { temperature: config.sampling.temperature } : {}),
      ...(config.backend === "openai" && config.sampling?.topP !== undefined ? { top_p: config.sampling.topP } : {}),
      ...(config.adapterId ? { adapter_id: config.adapterId } : {}),
      ...(config.adapterVersion ? { adapter_version: config.adapterVersion } : {}),
      ...(config.adapterScale !== undefined ? { adapter_scale: config.adapterScale } : {}),
    },
    samplingParamsByThinkingLevel: {
      off: { chat_template_kwargs: templateKwargs(false) },
    },
    compat: {
      supportsStore: false,
      supportsDeveloperRole: false,
      supportsReasoningEffort: false,
      supportsStrictMode: false,
      maxTokensField: "max_tokens",
    },
  };
}

export interface CreateRwkvProviderOptions {
  readonly onPayloadMessages?: (messages: readonly Record<string, any>[]) => void;
}

export function createRwkvProvider(
  config: RwkvConfig = readConfig(),
  options?: CreateRwkvProviderOptions,
): Provider<"openai-completions"> & {
  rwkvPiSessionId: string;
  rwkvPiToolFormat: RwkvConfig["toolFormat"]; rwkvPiRepeatFailureLimit: number; rwkvPiToolCallRecovery: boolean; rwkvPiIdenticalCallLimit: number;
  rwkvPiTargetFailureLimit: number; rwkvPiToolTolerance: boolean; rwkvPiHistoryMode: RwkvConfig["historyMode"]; rwkvPiTransportFolded: boolean;
  rwkvPiHistoryModeOverride?: RwkvConfig["historyMode"] | undefined;
  rwkvPiResultTokenBudget?: number;
} {
  const sessionId = config.sessionId ?? randomUUID();
  let providerRef: { rwkvPiHistoryModeOverride?: RwkvConfig["historyMode"] | undefined } | undefined;
  const api = withRwkvTransport(
    openAICompletionsApi(),
    config.repeatFailureLimit,
    config,
    options?.onPayloadMessages,
    () => providerRef?.rwkvPiHistoryModeOverride,
    sessionId,
  );
  const built = Object.assign(createProvider({
    id: "rwkv",
    name: config.backend === "lightning" ? "RWKV / Lightning CUDA" : config.backend === "irwkv" ? "RWKV / iRWKV" : "RWKV / OpenAI compatibility",
    baseUrl: config.baseUrl,
    auth: {
      apiKey: {
        name: "RWKV API key",
        async resolve({ credential, signal }) {
          signal.throwIfAborted();
          return {
            auth: { apiKey: credential?.key || config.apiKey },
            source: credential?.key ? "stored credential" : "RWKV configuration",
          };
        },
      },
    },
    models: [createRwkvModel(config)],
    api,
  }), { rwkvPiSessionId: sessionId, rwkvPiToolFormat: config.toolFormat, rwkvPiRepeatFailureLimit: config.repeatFailureLimit,
    rwkvPiToolCallRecovery: isContinuationBackend(config.backend) && config.toolCallRecovery, rwkvPiIdenticalCallLimit: config.identicalCallLimit,
    rwkvPiTargetFailureLimit: config.targetFailureLimit, rwkvPiToolTolerance: config.toolTolerance,
    rwkvPiHistoryMode: config.historyMode, rwkvPiTransportFolded: true,
    rwkvPiHistoryModeOverride: undefined as RwkvConfig["historyMode"] | undefined,
    ...(config.resultTokenBudget !== undefined ? { rwkvPiResultTokenBudget: config.resultTokenBudget } : {}) });
  providerRef = built;
  return built;
}
