import { getDevice, getDeviceEpoch } from '../../device.js';
import { KernelBase } from '../kernel-base.js';
import { createKernelUniformBuffer } from '../uniform-utils.js';
import { releaseUniformBuffer } from '../../uniform-cache.js';

/** @typedef {import('../../command-recorder.js').CommandRecorder} CommandRecorder */
/** @typedef {import('./executors-components.js').AttentionWorkgroups} AttentionWorkgroups */

// Attention execution components shared by the attention executors: device-epoch
// fallback bindings, the kernel classes, uniform construction and the immediate or
// recorded dispatch and uniform release of one execution.

/** @type {GPUBuffer | null} */
export let kvLenFallbackBuffer = null;
export let kvLenFallbackBufferEpoch = -1;
export const U32_BYTES = Uint32Array.BYTES_PER_ELEMENT;
export const F32_BYTES = Float32Array.BYTES_PER_ELEMENT;
/** @type {typeof import('./executors-components.js').getKvLenFallbackBuffer} */
export function getKvLenFallbackBuffer(device) {
  const epoch = getDeviceEpoch();
  if (!kvLenFallbackBuffer || kvLenFallbackBufferEpoch !== epoch) {
    const buffer = device.createBuffer({
      label: 'attention_kv_len_fallback',
      size: U32_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, new Uint32Array([0]));
    kvLenFallbackBuffer = buffer;
    kvLenFallbackBufferEpoch = epoch;
    return buffer;
  }
  return kvLenFallbackBuffer;
}

/** @type {GPUBuffer | null} */
export let pageTableFallbackBuffer = null;
export let pageTableFallbackBufferEpoch = -1;
/** @type {typeof import('./executors-components.js').getPageTableFallbackBuffer} */
export function getPageTableFallbackBuffer(device) {
  const epoch = getDeviceEpoch();
  if (!pageTableFallbackBuffer || pageTableFallbackBufferEpoch !== epoch) {
    const buffer = device.createBuffer({
      label: 'attention_page_table_fallback',
      size: U32_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, new Uint32Array([0]));
    pageTableFallbackBuffer = buffer;
    pageTableFallbackBufferEpoch = epoch;
    return buffer;
  }
  return pageTableFallbackBuffer;
}

export class AttentionKernel extends KernelBase {
  /**
   * @param {string} variant
   * @param {Record<string, number | boolean> | null} [constants]
   */
  async getPipeline(variant, constants = null) {
    return this.getPipelineFor('attention', variant, null, constants);
  }

  /**
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBindGroup} bindGroup
   * @param {AttentionWorkgroups} workgroups
   */
  dispatch(
    pipeline,
    bindGroup,
    workgroups
  ) {
    this.dispatchKernel(pipeline, bindGroup, workgroups, 'attention');
  }

  /**
   * @param {CommandRecorder} recorder
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBindGroup} bindGroup
   * @param {AttentionWorkgroups} workgroups
   */
  record(
    recorder,
    pipeline,
    bindGroup,
    workgroups
  ) {
    this.recordKernel(recorder, pipeline, bindGroup, workgroups, 'attention');
  }
}

export class AttentionBDPAKernel extends KernelBase {
  /** @param {string} variant */
  async getPipeline(variant) {
    return this.getPipelineFor('attention_bdpa', variant);
  }

  /**
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBindGroup} bindGroup
   * @param {AttentionWorkgroups} workgroups
   */
  dispatch(
    pipeline,
    bindGroup,
    workgroups
  ) {
    this.dispatchKernel(pipeline, bindGroup, workgroups, 'attention_bdpa');
  }

  /**
   * @param {CommandRecorder} recorder
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBindGroup} bindGroup
   * @param {AttentionWorkgroups} workgroups
   */
  record(
    recorder,
    pipeline,
    bindGroup,
    workgroups
  ) {
    this.recordKernel(recorder, pipeline, bindGroup, workgroups, 'attention_bdpa');
  }
}

// One buffer size for every attention layout, so their uniforms share cache entries.
const ATTENTION_UNIFORM_BYTES = 80;

/** @type {typeof import('./executors-components.js').attentionSeqLenWord} */
export function attentionSeqLenWord(config, seqLen, kvLen) {
  const fields = config.uniforms?.fields ?? [];
  for (let i = 0; i < fields.length; i++) {
    if (fields[i].name === 'kv_len') return seqLen;
  }
  return kvLen;
}

/** @type {typeof import('./executors-components.js').createAttentionUniformBuffer} */
export function createAttentionUniformBuffer(device, recorder, config, values) {
  return createKernelUniformBuffer('attention_uniforms', config, values, recorder, device, ATTENTION_UNIFORM_BYTES);
}

/** @type {typeof import('./executors-components.js').resolveAttentionExecution} */
export function resolveAttentionExecution(recorder) {
  return {
    recorder: recorder || null,
    device: recorder?.device || getDevice(),
  };
}

/** @type {typeof import('./executors-components.js').assertAttentionBindGroupBuffer} */
export function assertAttentionBindGroupBuffer(kernelName, variant, bindingIndex, bindingLabel, buffer, details = []) {
  const isGpuBuffer = buffer && (
    typeof GPUBuffer === 'undefined'
      ? true
      : buffer instanceof GPUBuffer
  );
  if (isGpuBuffer) {
    return;
  }
  const detailText = details.filter(Boolean).join(', ');
  throw new Error(
    `[${kernelName}] variant="${variant}" binding ${bindingIndex} "${bindingLabel}" requires a GPUBuffer` +
    (detailText ? ` (${detailText})` : '') +
    '.'
  );
}

/** @type {typeof import('./executors-components.js').releaseAttentionUniform} */
export function releaseAttentionUniform(execution, uniformBuffer) {
  if (!execution.recorder) {
    releaseUniformBuffer(uniformBuffer);
  }
}

/** @type {typeof import('./executors-components.js').dispatchAttentionKernel} */
export function dispatchAttentionKernel(execution, kernel, pipeline, bindGroup, workgroups) {
  if (execution.recorder) {
    kernel.record(execution.recorder, pipeline, bindGroup, workgroups);
    return;
  }
  kernel.dispatch(pipeline, bindGroup, workgroups);
}
