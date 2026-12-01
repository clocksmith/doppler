import type { KernelConfig } from '../../../config/kernel-registry-contract.js';
import type { CommandRecorder } from '../../command-recorder.js';
import { KernelBase } from '../kernel-base.js';

export type AttentionWorkgroups = number | [number, number, number];

/** One attention execution: recorded when a recorder is present, immediate otherwise. */
export interface AttentionExecution {
  recorder: CommandRecorder | null;
  /** The recorder's device, else the current device (null when none is active). */
  device: GPUDevice | null;
}

/** A kernel that both dispatches immediately and records into a recorder. */
export interface AttentionDispatcher {
  dispatch(pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups): void;
  record(recorder: CommandRecorder, pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups): void;
}

/** Registry field names of the attention layouts; each variant encodes the ones it declares. */
export type AttentionUniformValues = {
  num_heads: number;
  num_kv_heads: number;
  head_dim: number;
  /** Key count, in layouts that declare it. */
  kv_len: number;
  /** See attentionSeqLenWord. */
  seq_len: number;
  /** Query count, in layouts that declare it. */
  query_len: number;
  scale: number;
  is_causal: number;
  causal: number;
  start_pos: number;
  /** Gemma 2: 50; 0 disables it. */
  attn_softcap: number;
  /** 0 disables it. */
  sliding_window: number;
  /** 0 reads the key count from the uniform, 1 from the kvLen buffer. */
  kv_len_source: number;
  kv_start: number;
  page_size: number;
  /** 0 contiguous, 1 ring, 2 paged. */
  kv_layout: number;
  bidirectional_span_start: number;
  bidirectional_span_length: number;
};

export declare let kvLenFallbackBuffer: GPUBuffer | null;
export declare let kvLenFallbackBufferEpoch: number;
export declare const U32_BYTES: number;
export declare const F32_BYTES: number;
/** A one-word zero kvLen binding, recreated for each device epoch. */
export declare function getKvLenFallbackBuffer(device: GPUDevice): GPUBuffer;
export declare let pageTableFallbackBuffer: GPUBuffer | null;
export declare let pageTableFallbackBufferEpoch: number;
/** A one-word zero page-table binding, recreated for each device epoch. */
export declare function getPageTableFallbackBuffer(device: GPUDevice): GPUBuffer;

export declare class AttentionKernel extends KernelBase implements AttentionDispatcher {
  getPipeline(variant: string, constants?: Record<string, number | boolean> | null): Promise<GPUComputePipeline>;
  dispatch(pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups): void;
  record(recorder: CommandRecorder, pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups): void;
}

export declare class AttentionBDPAKernel extends KernelBase implements AttentionDispatcher {
  getPipeline(variant: string): Promise<GPUComputePipeline>;
  dispatch(pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups): void;
  record(recorder: CommandRecorder, pipeline: GPUComputePipeline, bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups): void;
}

/**
 * The word a layout calls seq_len. Decode layouts name the key and query counts kv_len and
 * seq_len; prefill layouts name the same two words seq_len and query_len.
 */
export declare function attentionSeqLenWord(config: KernelConfig, seqLen: number, kvLen: number): number;
export declare function createAttentionUniformBuffer(
  device: GPUDevice | null, recorder: CommandRecorder | null, config: KernelConfig, values: AttentionUniformValues
): GPUBuffer;
export declare function resolveAttentionExecution(recorder: CommandRecorder | null | undefined): AttentionExecution;
/** Throws unless `buffer` is a GPUBuffer, naming the kernel, variant and binding. */
export declare function assertAttentionBindGroupBuffer(
  kernelName: string, variant: string, bindingIndex: number, bindingLabel: string, buffer: unknown,
  details?: Array<string | null | undefined | false>
): void;
/** Immediate executions release their uniform; recorded ones leave it to the recorder. */
export declare function releaseAttentionUniform(execution: AttentionExecution, uniformBuffer: GPUBuffer): void;
export declare function dispatchAttentionKernel(
  execution: AttentionExecution, kernel: AttentionDispatcher, pipeline: GPUComputePipeline,
  bindGroup: GPUBindGroup, workgroups: AttentionWorkgroups
): void;
