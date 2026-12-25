import type { Tensor } from '../tensor.js';
import type { WeightBuffer } from '../weight-buffer.js';
import type { CommandRecorder } from '../command-recorder.js';

export type KernelDispatchTarget = CommandRecorder | GPUDevice | null;
export type BufferLike = Tensor | GPUBuffer | WeightBuffer;

export interface InklingMessageGateWeights {
  downProj: WeightBuffer | GPUBuffer;
  forgetGateProj: WeightBuffer | GPUBuffer;
  messageGateProj: WeightBuffer | GPUBuffer;
}

export interface InklingNVFP4ExpertWeight {
  format: 'nvfp4';
  weights: BufferLike;
  scales: BufferLike;
  amax: BufferLike;
  outerScaleDenom: BufferLike;
  rowInterleaved?: boolean;
}

export interface InklingMXFP8ExpertWeight {
  format: 'mxfp8';
  weights: BufferLike;
  scales: BufferLike;
  rowInterleaved?: boolean;
}

export interface InklingF32ExpertWeight {
  format: 'f32';
  weights: BufferLike;
}

export type InklingExpertWeight =
  | BufferLike
  | InklingF32ExpertWeight
  | InklingNVFP4ExpertWeight
  | InklingMXFP8ExpertWeight;

export interface InklingMoEWeights {
  routerWeight: WeightBuffer | GPUBuffer;
  correctionBias: GPUBuffer;
  gateUpProj: InklingExpertWeight;
  downProj: InklingExpertWeight;
  /** Set when the expert planes hold slots of a shared pool: loads the routed experts and returns their slots. */
  placeExperts?: (indices: Uint32Array) => Promise<Uint32Array>;
}

export declare function runInklingPackDepthState(
  target: KernelDispatchTarget,
  src: BufferLike,
  dst: BufferLike,
  options: { numTokens: number; numStates: number; stateIdx: number; hiddenSize: number }
): Promise<void>;

export declare function runInklingExtractQuery(
  target: KernelDispatchTarget,
  src: BufferLike,
  options: { numTokens: number; numQueries: number; queryIdx: number; hiddenSize: number; outputBuffer?: GPUBuffer | null }
): Promise<Tensor>;

export declare function runInklingDepthMixer(
  target: KernelDispatchTarget,
  stateBuffers: readonly BufferLike[],
  queryBuffer: BufferLike,
  options: {
    numTokens: number;
    numQueries?: number;
    hiddenSize: number;
    queryOffset?: number;
    eps?: number;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingMessageGate(
  target: KernelDispatchTarget,
  hiddenBuf: BufferLike,
  messageBuf: BufferLike,
  weights: InklingMessageGateWeights,
  options: { numTokens: number; hiddenSize: number; gateRank: number; eps?: number }
): Promise<Tensor>;

export declare function runInklingStaticShortConv(
  target: KernelDispatchTarget,
  inputBuf: BufferLike,
  historyBuf: BufferLike,
  weightBuf: BufferLike,
  options: {
    numTokens: number;
    width: number;
    kernelSize: number;
    slotOffset: number;
    updateHistory?: boolean;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingDynamicShortConv(
  target: KernelDispatchTarget,
  inputBuf: BufferLike,
  historyBuf: BufferLike,
  staticWeightBuf: BufferLike,
  dynamicWeightsBuf: BufferLike,
  options: {
    numTokens: number;
    width: number;
    kernelSize: number;
    slotOffset: number;
    numHeads: number;
    headDim: number;
    updateHistory?: boolean;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingHeadNorm(
  target: KernelDispatchTarget,
  inputBuf: BufferLike,
  options: {
    numTokens: number;
    numHeads: number;
    headDim: number;
    mode: 'l2_clip' | 'rmsnorm';
    param: number;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingScaledL2Clip(
  target: KernelDispatchTarget,
  inputBuf: BufferLike,
  scaleBuf: BufferLike,
  options: {
    numTokens: number;
    numHeads: number;
    headDim: number;
    startPos: number;
    useLogScale: boolean;
    threshold: number;
    logAlpha?: number;
    logNFloor?: number;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingSigmoidGate(
  target: KernelDispatchTarget,
  attnOutBuf: BufferLike,
  gateLogitsBuf: BufferLike,
  options: { count: number; outputBuffer?: GPUBuffer | null }
): Promise<Tensor>;

export declare function runInklingAttention(
  target: KernelDispatchTarget,
  buffers: {
    qBuf: BufferLike;
    kCache: BufferLike;
    vCache: BufferLike;
    kNew?: BufferLike;
    vNew?: BufferLike;
    relStates: BufferLike;
    relProj: BufferLike;
    sinks: BufferLike;
  },
  options: {
    numTokens: number;
    startPos: number;
    numHeads: number;
    numKVHeads: number;
    headDim: number;
    kvCapacity: number;
    windowSize: number;
    isSliding: boolean;
    isRing: boolean;
    dRel: number;
    relExtent: number;
    kvDtype?: 'f16' | 'f32';
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingExpertDequant(
  target: KernelDispatchTarget,
  packedWeight: InklingNVFP4ExpertWeight | InklingMXFP8ExpertWeight,
  options: {
    expertIdx: number;
    outDim: number;
    inDim: number;
    rowInterleaved?: boolean;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;

export declare function runInklingMoE(
  target: KernelDispatchTarget,
  inputBuf: BufferLike,
  moeWeights: InklingMoEWeights,
  options: {
    numTokens: number;
    hiddenSize: number;
    intermediateSize: number;
    numExperts: number;
    topK: number;
    routeScale?: number;
    gateSoftcap?: number;
    upSoftcap?: number;
    outputBuffer?: GPUBuffer | null;
  }
): Promise<Tensor>;
