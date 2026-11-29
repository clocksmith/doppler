import type { CompiledExecutionSchedule } from '../config/schema/execution/execution-schedule.schema.js';

export interface Inkling2LoopSourceConfig {
  model_type?: unknown;
  num_hidden_layers?: unknown;
  n_layers_per_attn_res_block?: unknown;
  hidden_size?: unknown;
  vocab_size?: unknown;
  unpadded_vocab_size?: unknown;
  intermediate_size?: unknown;
  n_routed_experts?: unknown;
  num_attention_heads?: unknown;
  num_key_value_heads?: unknown;
  head_dim?: unknown;
  d_rel?: unknown;
  rel_extent?: unknown;
  sconv_kernel_size?: unknown;
  sliding_window_size?: unknown;
  local_layer_ids?: unknown;
  layer_types?: unknown;
  loop_config?: {
    core_start?: unknown;
    core_end?: unknown;
    num_passes?: unknown;
    gate_rank?: unknown;
    is_varloop?: unknown;
  };
  text_config?: Inkling2LoopSourceConfig;
  vision_config?: Record<string, unknown>;
  mtp_config?: Record<string, unknown>;
  quantization_config?: Record<string, unknown>;
}

export interface Inkling2LoopSchedule {
  weightLayers: number;
  executionLayers: number;
  blockSize: number;
  coreStart: number;
  coreEnd: number;
  passes: number;
  gateRank: number;
}

export interface Inkling2LayerAttentionTypes {
  slidingWindow: number;
  weightLayerTypes: Array<'sliding_attention' | 'full_attention'>;
  slotLayerTypes: Array<'sliding_attention' | 'full_attention'>;
  slotCounts: { sliding: number; full: number };
}

export interface Inkling2MappedTensor {
  sourceName: string;
  component: 'text' | 'vision' | 'drafter';
  lowered: boolean;
  role: string;
  targetName: string;
  layerIndex?: number;
  unpadVocabRows?: number;
  rowInterleaved?: boolean;
}

export interface Inkling2HeaderTensorInfo {
  dtype: string;
  shape: readonly number[];
  data_offsets?: readonly [number, number];
}

export interface Inkling2SourceHeaderValidation {
  totalTensors: number;
  textTensors: number;
  visionTensors: number;
  drafterTensors: number;
  expertFormatByLayer: Array<'nvfp4' | 'mxfp8'>;
  slotCounts: { sliding: number; full: number };
  slidingWindow: number;
}

export declare function resolveInkling2LoopSchedule(config?: Inkling2LoopSourceConfig | null): Inkling2LoopSchedule | null;
export declare function resolveInkling2LoopLayer(schedule: Inkling2LoopSchedule, executionIndex: number): {
  weightIndex: number;
  cacheIndex: number;
  loopPass: number | null;
};
export declare function resolveInkling2LayerAttentionTypes(
  config?: Inkling2LoopSourceConfig | null
): Inkling2LayerAttentionTypes | null;
export declare function buildInkling2ExecutionSchedule(
  config?: Inkling2LoopSourceConfig | null
): CompiledExecutionSchedule | null;
export declare function mapInkling2SourceTensor(
  tensorName: string,
  config: Inkling2LoopSourceConfig
): Inkling2MappedTensor;
export declare function validateInkling2SourceHeader(
  config: Inkling2LoopSourceConfig,
  headerTensors: Record<string, Inkling2HeaderTensorInfo>
): Inkling2SourceHeaderValidation;
export declare function assertSupportedInkling2LoopConversion(
  config?: Inkling2LoopSourceConfig | null,
  conversionRecipe?: { inference?: { executionSchedule?: { kind?: string; weightLayers?: number; executionLayers?: number } } } | null
): void;
