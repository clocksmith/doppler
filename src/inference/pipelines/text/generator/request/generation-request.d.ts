import type { SelfSpeculationConfig } from "../../../../../config/schema/execution/speculation-self.schema.js";
import type { ResolvedSamplingConfig, SamplingCallOptions } from "../sampling/sampling-config.js";

export interface GenerationRequestOptions extends SamplingCallOptions {
  maxTokens?: number;
  seed?: number;
  useSpeculative?: boolean;
  speculation?: Partial<SelfSpeculationConfig> | null;
  useChatTemplate?: boolean;
  thinking?: boolean;
  stopSequences?: readonly string[];
  logitMaskFn?: unknown;
}
export interface GenerationRequestRuntime {
  inference: {
    generation: { maxTokens: number; useSpeculative?: boolean };
    sampling: ResolvedSamplingConfig;
    session?: { speculation: SelfSpeculationConfig | null };
    chatTemplate?: { enabled?: boolean | null };
  };
}
export type ResolvedTextGenerationRequest = Readonly<Omit<ResolvedSamplingConfig, 'suppressTokenIds'> & {
  suppressTokenIds: readonly number[];
  maxTokens: number;
  seed: number | undefined;
  useSpeculative: boolean | undefined;
  speculation: Readonly<SelfSpeculationConfig> | null;
  useChatTemplate: boolean;
  thinking?: boolean | undefined;
  stopSequences: readonly string[];
}>;
export type GenerationRequestEvidence = Omit<ResolvedTextGenerationRequest, 'seed' | 'useSpeculative'> & {
  readonly seed: number | null; readonly useSpeculative: boolean | null;
};
export function resolveChatTemplateSetting(options: Pick<GenerationRequestOptions, 'useChatTemplate'>,
  runtimeConfig: GenerationRequestRuntime, modelConfig?: { chatTemplateEnabled?: boolean }): boolean;
export function resolveTextGenerationRequest(options: GenerationRequestOptions, runtimeConfig: GenerationRequestRuntime,
  modelConfig?: { chatTemplateEnabled?: boolean }): ResolvedTextGenerationRequest;
export function generationRequestEvidence(request: ResolvedTextGenerationRequest): GenerationRequestEvidence;
