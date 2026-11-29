import type { CompiledExecutionScheduleStep } from '../../../../config/schema/execution/execution-schedule.schema.js';
import type { CommandRecorder } from '../../../../gpu/command-recorder.js';

export declare function processInklingLoopLayer(
  step: CompiledExecutionScheduleStep,
  hiddenBuffer: GPUBuffer,
  blockStates: readonly GPUBuffer[],
  messagesBuffer: GPUBuffer | null,
  numTokens: number,
  startPos: number,
  context: Record<string, unknown>
): Promise<GPUBuffer>;

export declare function runInklingEmbedNorm(
  target: CommandRecorder | GPUDevice | null,
  embedBuf: GPUBuffer,
  embedNormWeight: GPUBuffer,
  numTokens: number,
  hiddenSize: number,
  eps: number
): Promise<GPUBuffer>;

export declare function runInklingFinalReadout(
  target: CommandRecorder | GPUDevice | null,
  blockStates: readonly GPUBuffer[],
  hiddenBuf: GPUBuffer,
  finalInputQuery: GPUBuffer,
  numTokens: number,
  hiddenSize: number,
  eps: number
): Promise<GPUBuffer>;

export declare function runInklingMessageReadout(
  target: CommandRecorder | GPUDevice | null,
  prevBlockStates: readonly GPUBuffer[],
  prevHiddenBuf: GPUBuffer,
  messageInputQuery: GPUBuffer,
  loopLayerIndex: number,
  numTokens: number,
  hiddenSize: number,
  eps: number
): Promise<GPUBuffer>;

export declare function cloneBufferGPU(
  target: CommandRecorder | GPUDevice | null,
  srcBuffer: GPUBuffer,
  label: string
): GPUBuffer;
