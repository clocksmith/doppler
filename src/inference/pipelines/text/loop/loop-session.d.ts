export type LoopConvBufferKind = 'kConv' | 'vConv' | 'postAttnConv' | 'postMlpConv';

export declare const LOOP_CONV_BUFFER_KINDS: readonly ['kConv', 'vConv', 'postAttnConv', 'postMlpConv'];

export interface LoopConvSnapshot {
  buffers: Record<LoopConvBufferKind, GPUBuffer> | null;
  slotSeqLens: Int32Array;
}

export interface LoopSlotSessionConfig {
  stateSlotCount: number;
  hiddenSize: number;
  kvWidth: number;
  convKernelSize: number;
}

export declare class LoopSlotSession {
  readonly device: GPUDevice;
  readonly stateSlotCount: number;
  readonly hiddenSize: number;
  readonly kvWidth: number;
  readonly convKernelSize: number;
  readonly historyLen: number;
  readonly slotSeqLens: Int32Array;
  readonly strides: Readonly<Record<LoopConvBufferKind, number>>;
  readonly widths: Readonly<Record<LoopConvBufferKind, number>>;
  readonly buffers: Record<LoopConvBufferKind, GPUBuffer | null>;
  readonly memoryBytes: number;
  destroyed: boolean;
  constructor(config: LoopSlotSessionConfig);
  assertAlive(): void;
  assertSlotId(stateSlotId: number): void;
  getBuffer(kind: LoopConvBufferKind): GPUBuffer;
  getSlotOffsetFloats(kind: LoopConvBufferKind, stateSlotId: number): number;
  reset(): void;
  snapshot(): Promise<LoopConvSnapshot>;
  restore(snapshot: LoopConvSnapshot): Promise<void>;
  releaseSnapshot(snapshot: LoopConvSnapshot): void;
  getMemoryBytes(): number;
  getDecodeBindGroupCache(): import('../../../../gpu/bind-group-cache.js').BindGroupCache;
  takeDecodeBufferReserve(): GPUBuffer[];
  setDecodeBufferReserve(buffers: GPUBuffer[]): void;
  releaseDecodeReuse(): void;
  destroy(): void;
}

export declare function createLoopSlotSession(
  modelConfig: {
    executionSchedule?: { kind?: string; stateSlotCount?: number } | null;
    loopArchitecture?: { sconvKernelSize?: number } | null;
    numKVHeads: number;
    headDim: number;
    hiddenSize: number;
  } | null | undefined
): LoopSlotSession | null;
