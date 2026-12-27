import type { FP8Policy } from './fp8.schema.js';
import type { W8A8Policy } from './w8a8.schema.js';
/**
 * Converter Config Schema Definitions
 *
 * Converter configuration for GGUF/SafeTensors -> RDRR output.
 *
 * @module config/schema/converter
 */

import type {
  HashAlgorithm,
  QuantizationValue,
  SourceQuantizationFormat,
  SourceQuantizationTarget,
  SourceTrainingQuantization,
  RuntimeOptimizationsSchema,
  ConversionInfoSchema,
  ManifestArtifactIdentitySchema,
  ManifestWeightsRefSchema,
  MoEConfigSchema,
  ArchitectureSchema,
  ModelType,
  ManifestEmbeddingPostprocessorSchema,
  TensorRole,
  WeightLayout,
  QuantizationInfoSchema,
} from './manifest.schema.js';
import type {
  ExecutionV1GraphSchema,
  ExecutionV1SessionSchema,
} from "../execution/execution-v1.schema.js";
import type { SourceTensorPolicy } from "../../../converter/source-tensor-rules.js";
import type { SourceRotaryFrequencyPolicy } from "../../../converter/source-rotary-frequencies.js";
import type { SourceTokenizerPolicy } from "../../../converter/source-tokenizer.js";

export type ComputePrecision = 'f16' | 'f32' | 'auto' | null;
/** Q4K layout: 'row' = fused kernel (fast), 'col' = dequant fallback */
export type Q4KLayout = 'row' | 'col' | null;
export type ConverterWorkerCountPolicy = 'cap' | 'error';

export interface ConverterQuantizationConfigSchema {
  weights: QuantizationValue | null;
  w8a8: W8A8Policy | null;
  fp8: FP8Policy | null;
  embeddings: QuantizationValue | null;
  lmHead: QuantizationValue | null;
  sourceTrainingQuantization: SourceTrainingQuantization | null;
  sourceQuantizationTarget: SourceQuantizationTarget | null;
  preserveSourceTensors: boolean;
  sourceQuantizationFormat: SourceQuantizationFormat | null;
  vision: QuantizationValue | null;
  audio: QuantizationValue | null;
  projector: QuantizationValue | null;
  perLayerEmbeddings: 'int4-per-row' | null;
  modulesToNotConvert: string[] | null;
  q4kLayout: Q4KLayout;
  computePrecision: ComputePrecision;
}

export interface ConverterShardingConfigSchema {
  shardSizeBytes: number;
}

export interface ConverterStreamingConfigSchema {
  chunkSizeBytes: number;
}

export interface ConverterHttpConfigSchema {
  allowDownloadFallback: boolean;
  maxDownloadBytes: number | null;
}

export interface ConverterWeightLayoutConfigSchema {
  transposeWeights: boolean;
  fuseGateUp: boolean;
}

export interface ConverterManifestConfigSchema {
  hashAlgorithm: HashAlgorithm;
  eosTokenId: number | number[] | null;
  optimizations: RuntimeOptimizationsSchema | null;
  conversion: ConversionInfoSchema | null;
  artifactIdentity: ManifestArtifactIdentitySchema | null;
  weightsRef: ManifestWeightsRefSchema | null;
  visionConfig?: Record<string, unknown> | null;
  audioConfig?: Record<string, unknown> | null;
}

export interface ConverterInferenceConfigSchema {
  session: ExecutionV1SessionSchema | null;
  execution: ExecutionV1GraphSchema | null;
}

export interface ConverterOutputConfigSchema {
  modelBaseId: string | null;
  dir: string | null;
  baseDir: string | null;
  textOnly: boolean;
  fast: boolean;
}

export interface GGUFParserDefaultsSchema {
  contextLength: number;
  attentionLayerNormEpsilon: number;
  attentionLayerNormRMSEpsilon: number;
  ropeFreqBase: number;
}

/** Node convert command execution defaults (worker scheduling policy) */
export interface ConverterExecutionConfigSchema {
  workers: number;
  workerCountPolicy: ConverterWorkerCountPolicy;
  rowChunkRows: number | null;
  rowChunkMinTensorBytes: number;
  maxInFlightJobs: number | null;
  useGpuCast: boolean;
  gpuCastMinTensorBytes: number;
  /** How retained source files become artifact shards; the bytes are identical either way. */
  retainedSourceFiles: 'link' | 'copy';
}

export interface ConverterConfigSchema {
  quantization: ConverterQuantizationConfigSchema;
  sharding: ConverterShardingConfigSchema;
  streaming: ConverterStreamingConfigSchema;
  http: ConverterHttpConfigSchema;
  weightLayout: ConverterWeightLayoutConfigSchema;
  manifest: ConverterManifestConfigSchema;
  inference: ConverterInferenceConfigSchema;
  output: ConverterOutputConfigSchema;
  /** Explicit architecture for custom checkpoints whose source config omits standard HF fields. */
  architecture: ArchitectureSchema | null;
  sourceTensors: SourceTensorPolicy | null;
  sourceTokenizer: SourceTokenizerPolicy | null;
  sourceRotaryFrequencies: SourceRotaryFrequencyPolicy | null;
  moeConfig?: MoEConfigSchema | null;
  execution?: ExecutionV1GraphSchema;
  session?: ExecutionV1SessionSchema;
  largeWeights?: { gpuResidentOverrides?: string[] | null } | null;
  /** Required for v1 conversion plans: runtime pipeline ID, not source model_type. */
  modelType?: string;
}

export declare const DEFAULT_CONVERTER_QUANTIZATION_CONFIG: ConverterQuantizationConfigSchema;
export declare const DEFAULT_CONVERTER_SHARDING_CONFIG: ConverterShardingConfigSchema;
export declare const DEFAULT_CONVERTER_STREAMING_CONFIG: ConverterStreamingConfigSchema;
export declare const DEFAULT_CONVERTER_HTTP_CONFIG: ConverterHttpConfigSchema;
export declare const DEFAULT_CONVERTER_WEIGHT_LAYOUT_CONFIG: ConverterWeightLayoutConfigSchema;
export declare const DEFAULT_CONVERTER_MANIFEST_CONFIG: ConverterManifestConfigSchema;
export declare const DEFAULT_CONVERTER_INFERENCE_CONFIG: ConverterInferenceConfigSchema;
export declare const DEFAULT_CONVERTER_OUTPUT_CONFIG: ConverterOutputConfigSchema;
export declare const DEFAULT_GGUF_PARSER_DEFAULTS: GGUFParserDefaultsSchema;
export declare const DEFAULT_CONVERTER_EXECUTION_CONFIG: ConverterExecutionConfigSchema;
export declare const DEFAULT_CONVERTER_CONFIG: ConverterConfigSchema;

export declare function createConverterConfig(
  overrides?: Partial<ConverterConfigSchema>
): ConverterConfigSchema;

/** Tensor information from source format */
export interface TensorInfoSchema {
  name: string;
  shape: number[];
  dtype: string;
  size: number;
  offset?: number;
  role?: TensorRole;
  group?: string | null;
  layout?: WeightLayout | null;
  sourcePath?: string;
  /** Platform-specific source reference */
  _source?: unknown;
}

/** Parsed model ready for conversion */
export interface ParsedModelSchema {
  tensors: TensorInfoSchema[];
  config: RawModelConfigSchema;
  architecture?: string;
  quantization?: string;
  generationConfig?: unknown;
  tokenizerJson?: unknown;
  tokenizerConfig?: unknown;
  tokenizerModel?: unknown;
  embeddingPostprocessor?: ManifestEmbeddingPostprocessorSchema | null;
}

/** Raw config from source (HuggingFace or GGUF style) */
export interface RawModelConfigSchema {
  // HuggingFace style
  architectures?: string[];
  model_type?: string;
  hidden_size?: number;
  num_hidden_layers?: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  intermediate_size?: number;
  vocab_size?: number;
  max_position_embeddings?: number;
  rope_theta?: number;
  rms_norm_eps?: number;
  head_dim?: number;
  attn_output_gate?: boolean;
  _name_or_path?: string;

  // GGUF style
  n_layer?: number;
  n_embd?: number;
  n_head?: number;
  n_inner?: number;
  n_positions?: number;

  // MoE
  num_local_experts?: number;
  num_experts?: number;
  n_shared_experts?: number;

  // Allow additional fields
  [key: string]: unknown;
}

/** Quantization target types */
export type QuantizationType = 'q4_k_m' | 'q6_k' | 'q8_0' | 'f16' | 'f32' | null;

/** Conversion options */
export interface ConversionOptionsSchema {
  /** Output model ID */
  modelId?: string;
  /** Target quantization */
  quantize?: QuantizationType;
  /** Also quantize embeddings */
  quantizeEmbeddings?: boolean;
  /** Shard size in bytes */
  shardSize?: number;
  /** Converter config overrides */
  converterConfig?: ConverterConfigSchema;
  /** Optional tensor transform adapter (e.g., worker pool) */
  tensorTransformer?: (input: {
    tensor: TensorInfoSchema;
    tensorData: Uint8Array;
    transformContext: Record<string, unknown>;
    reportProgress?: (currentBytes: number, totalBytes: number) => void;
  }) => Promise<{
    tensorData: Uint8Array;
    outDtype?: string;
    outLayout?: string | null;
  }>;
  /** Progress callback */
  onProgress?: (progress: ConversionProgressSchema) => void;
  /** Abort signal */
  signal?: AbortSignal;
}

/** Conversion stages */
export declare const ConversionStage: {
  readonly DETECTING: 'detecting';
  readonly PARSING: 'parsing';
  readonly QUANTIZING: 'quantizing';
  readonly WRITING: 'writing';
  readonly MANIFEST: 'manifest';
  readonly COMPLETE: 'complete';
  readonly ERROR: 'error';
};

export type ConversionStageType = (typeof ConversionStage)[keyof typeof ConversionStage];

/** Conversion progress */
export interface ConversionProgressSchema {
  stage: ConversionStageType;
  message: string;
  format?: string;
  modelId?: string;
  tensorCount?: number;
  totalSize?: string;
  current?: number;
  total?: number;
  percent?: number;
  tensorName?: string;
  tensorBytesCurrent?: number;
  tensorBytesTotal?: number;
  shardCount?: number;
  error?: Error;
}

/** RDRR writer options */
export interface WriterOptionsSchema {
  shardSize?: number;
  hashAlgorithm?: HashAlgorithm;
  modelId?: string;
  modelType?: ModelType;
  architecture?: ArchitectureSchema;
  quantization?: string;
  quantizationInfo?: QuantizationInfoSchema;
  /** Pre-transpose weights for column-major access */
  transposeWeights?: boolean;
  /** Fuse gate+up projections for FFN */
  fuseGateUp?: boolean;
}

/** Tensor location after writing */
export interface TensorLocationSchema {
  shardIndex: number;
  offset: number;
  size: number;
  shape: number[];
  dtype: string;
  spans?: Array<{ shardIndex: number; offset: number; size: number }>;
  layout?: WeightLayout;
  originalShape?: number[];
  group?: string;
}

/** Result of RDRR write operation */
export interface WriteResultSchema {
  manifestPath: string;
  shardCount: number;
  totalSize: number;
  tensorCount: number;
}

/** Platform-specific I/O adapter */
export interface ConversionIOSchema {
  /** Fail before packing when the surface cannot retain the declared files. */
  preflightRetainedSources?(sourcePaths: string[]): Promise<void>;
  /** Bind pinned source bytes as a shard without copying them. An in-root file
   * may retain its relative filename instead of acquiring another link. */
  retainSourceFile?(sourcePath: string, index: number, sha256: string): Promise<{ size: number; hash: string; filename?: string }>;
  /** Read tensor data from source */
  readTensorData(tensor: TensorInfoSchema): Promise<ArrayBuffer>;
  /** Write shard data, returns hash */
  writeShard(index: number, data: Uint8Array): Promise<string>;
  /** Write manifest JSON */
  writeManifest(manifest: unknown): Promise<void>;
  /** Optional: compute hash */
  computeHash?(data: Uint8Array): Promise<string>;
}
