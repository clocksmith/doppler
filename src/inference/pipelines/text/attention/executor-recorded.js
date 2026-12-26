import { interpretAttentionWithRecorder } from './interpreter.js';

/**
 * @param {import('../../../../gpu/command-recorder.js').CommandRecorder} recorder
 * @param {import('../../../../gpu/tensor.js').Tensor} input
 * @param {import('../types.js').LayerWeights | null} layerWeights
 * @param {import('./types.js').AttentionConfig} config
 * @param {import('./types.js').AttentionState} state
 * @param {boolean | undefined} debug
 * @param {import('./types.js').AttentionDebugFlags | undefined} debugFlags
 * @param {((weight: GPUBuffer | import('../../../../gpu/weight-buffer.js').WeightBuffer | Float32Array | ArrayBuffer | import('../../../../gpu/weight-buffer.js').CpuWeightBuffer, label: string) => GPUBuffer | import('../../../../gpu/weight-buffer.js').WeightBuffer) | undefined} getWeightBuffer
 * @param {((weight: GPUBuffer | Float32Array | ArrayBuffer | import('../../../../gpu/weight-buffer.js').CpuWeightBuffer, label: string) => GPUBuffer) | undefined} getNormWeightBuffer
 * @param {((buffer: GPUBuffer, label: string, numTokens: number, expectedDim?: number) => Promise<void>) | undefined} debugCheckBuffer
 * @param {import('../lora-types.js').LoRAAdapter | null | undefined} lora
 */
export async function recordLayerAttentionGPU(
  recorder,
  input,
  layerWeights,
  config,
  state,
  debug,
  debugFlags,
  getWeightBuffer,
  getNormWeightBuffer,
  debugCheckBuffer,
  lora
) {
  return interpretAttentionWithRecorder(
    recorder,
    input,
    layerWeights,
    config,
    state,
    debug,
    debugFlags,
    getWeightBuffer,
    getNormWeightBuffer,
    debugCheckBuffer,
    lora
  );
}
