interface Inkling2LoopSourceConfig {
  model_type?: unknown;
  num_hidden_layers?: unknown;
  n_layers_per_attn_res_block?: unknown;
  loop_config?: {
    core_start?: unknown;
    core_end?: unknown;
    num_passes?: unknown;
    gate_rank?: unknown;
    is_varloop?: unknown;
  };
  text_config?: Inkling2LoopSourceConfig;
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

export declare function resolveInkling2LoopSchedule(config?: Inkling2LoopSourceConfig | null): Inkling2LoopSchedule | null;
export declare function resolveInkling2LoopLayer(schedule: Inkling2LoopSchedule, executionIndex: number): {
  weightIndex: number;
  cacheIndex: number;
  loopPass: number | null;
};
export declare function assertSupportedInkling2LoopConversion(config?: Inkling2LoopSourceConfig | null): void;
