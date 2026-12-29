import type {
  RuntimeConfigSchema,
  KernelWarmupConfigSchema,
  KernelPathSchema,
} from "../../../../config/schema/index.js";
import type { KernelPathPolicy, KernelPathSource } from "../../../../config/kernel-path-loader.js";
import type { ParsedModelConfig, Manifest } from "../config.js";
import type { Tokenizer } from "../../../tokenizer.js";
import type { PipelineStorageContext } from "../init.js";
import type { ExecutionV1CompiledState } from "../execution/execution-v1.js";

export interface KernelWarmupOptions {
  useGPU: boolean;
  kernelWarmup?: KernelWarmupConfigSchema | null;
}

export interface KernelPathResolutionOptions {
  manifest: Manifest;
  runtimeConfig: RuntimeConfigSchema;
  modelConfig: ParsedModelConfig;
  runtimeOverrides?: Record<string, unknown> | null;
  executionV1State?: ExecutionV1CompiledState | null;
  kernelCapabilities?: {
    hasSubgroups?: boolean;
    hasF16?: boolean;
  } | null;
}

export interface KernelPathResolutionResult {
  resolvedKernelPath: KernelPathSchema | null;
  kernelPathSource: KernelPathSource;
  kernelPathPolicy: KernelPathPolicy;
  runtimeConfig: RuntimeConfigSchema;
}

export function runKernelWarmup(options: KernelWarmupOptions): Promise<void>;

export function applyModelBatchingRuntimeDefaults(
  runtimeConfig: RuntimeConfigSchema,
  manifest: Manifest,
  modelConfig: ParsedModelConfig | null | undefined,
  runtimeOverrides?: Record<string, unknown> | null
): RuntimeConfigSchema;

export function resolveKernelPathState(
  options: KernelPathResolutionOptions
): KernelPathResolutionResult;

/**
 * Refuses at load a KV cache that can hold more tokens than a decode shader of the graph has room
 * for. An answer would otherwise end with an error once it passes that length.
 */
export function assertDecodeLengthLimits(
  modelConfig: {
    slidingWindow?: number | null;
    layerTypes?: readonly string[] | null;
    numLayers: number;
  },
  kernelPath: KernelPathSchema | null,
  maxSeqLen: number
): void;

export function assertKernelPathSubgroupRequirements(
  modelConfig: {
    layerTypes?: readonly string[] | null;
    numLayers?: number | null;
  } | null | undefined,
  kernelPath: KernelPathSchema | null | undefined,
  capabilities: {
    hasSubgroups?: boolean;
    adapterInfo?: { subgroupMinSize?: number | null; subgroupMaxSize?: number | null } | null;
  } | null | undefined,
  partition?: {
    layerRange: readonly number[];
    hasEmbedding: boolean;
    hasLmHead: boolean;
  } | null
): void;

export function activateKernelPathState(
  kernelPathState: KernelPathResolutionResult | null | undefined
): void;

export function initTokenizerFromManifest(
  manifest: Manifest,
  baseUrl?: string | null,
  storageContext?: PipelineStorageContext | null
): Promise<Tokenizer>;

export function assertManifestComputeLaneBinding(options: {
  manifest: Manifest;
  runtimeConfig: RuntimeConfigSchema;
}): void;
