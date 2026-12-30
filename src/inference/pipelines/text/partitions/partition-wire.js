import { createCommandRecorder } from "../../../../gpu/command-recorder.js";
import { createTensor } from "../../../../gpu/tensor.js";
import { recordCastF32ToF16 } from "../../../../gpu/kernels/cast.js";
import { recordCheckFinitenessF32 } from "../../../../gpu/kernels/check-finiteness-f32.js";
import { allowReadback } from "../../../../debug/perf-guards.js";
import { acquireBuffer, createStagingBuffer, releaseBuffer, uploadData } from "../../../../memory/buffer-pool.js";

const GPU_MAP_MODE_READ = typeof GPUMapMode === 'object' && GPUMapMode ? GPUMapMode.READ : 1;

/** Record explicit GPU f32->f16 narrowing + finiteness guard copy into a tracked
 * pooled staging buffer on `recorder`. Input is borrowed; all acquired buffers are
 * tracked on `recorder` (or released immediately on pre-track failure).
 * @type {import('./partition-wire.js').recordPartitionF16BoundaryReadback} */
export async function recordPartitionF16BoundaryReadback(recorder, input, shape) {
  if (!Array.isArray(shape) || shape.length !== 3 || shape.some(value => !Number.isSafeInteger(value) || value < 1)) {
    throw new Error('Partition wire conversion requires explicit three-dimensional geometry.');
  }
  const size = shape.reduce((product, value) => product * value, 1);
  if (!Number.isSafeInteger(size) || size > 0xffffffff || input.size < size * 4) {
    throw new Error('Partition wire conversion exceeds its input allocation.');
  }
  const byteLength = size * 2;
  const guardOffset = Math.ceil(byteLength / 4) * 4;
  const readbackSize = guardOffset + 16;

  let wireOut = null;
  let wireOutTracked = false;
  let status = null;
  let statusTracked = false;
  let staging = null;
  let stagingTracked = false;
  try {
    wireOut = acquireBuffer(readbackSize, undefined, 'resident_partition_wire_output');
    recorder.trackTemporaryBuffer(wireOut);
    wireOutTracked = true;
    status = acquireBuffer(16, undefined, 'resident_partition_wire_status');
    recorder.trackTemporaryBuffer(status);
    statusTracked = true;
    staging = createStagingBuffer(readbackSize);
    recorder.trackTemporaryBuffer(staging);
    stagingTracked = true;
  } catch (error) {
    if (!stagingTracked && staging) releaseBuffer(staging);
    if (!statusTracked && status) releaseBuffer(status);
    if (!wireOutTracked && wireOut) releaseBuffer(wireOut);
    throw error;
  }

  uploadData(status, new Uint32Array(4));
  await recordCheckFinitenessF32(recorder, input, size, status, 0, 0, 65504);
  await recordCastF32ToF16(recorder, createTensor(input, 'f32', shape, 'resident_partition_boundary'), { outputBuffer: wireOut });
  const encoder = recorder.getEncoder();
  encoder.copyBufferToBuffer(status, 0, wireOut, guardOffset, 16);
  encoder.copyBufferToBuffer(wireOut, 0, staging, 0, readbackSize);
  return { staging, byteLength, guardOffset, readbackSize };
}

/** Validate the finiteness guard word at `guardOffset` and return owned f16 wire bytes.
 * @type {import('./partition-wire.js').decodePartitionF16BoundaryBytes} */
export function decodePartitionF16BoundaryBytes(bytes, byteLength, guardOffset) {
  if (new DataView(bytes).getUint32(guardOffset, true) !== 0) {
    throw new Error('Partition f16 transport rejected nonfinite or overflowing activations.');
  }
  return bytes.slice(0, byteLength);
}

/** Explicit GPU narrowing at a partition boundary, not a model-layer precision fallback.
 * Input is borrowed; the output bytes own their storage. Guard and activation share
 * one readback. The f32 guard rejects NaN, infinity and values outside finite binary16.
 * @type {import('./partition-wire.js').readPartitionF16Boundary} */
export async function readPartitionF16Boundary(input, shape, signal) {
  signal.throwIfAborted();
  if (!allowReadback('pipeline.partition.activation')) {
    throw new Error('[Pipeline] GPU readback disabled for partition activation');
  }
  const recorder = createCommandRecorder('resident_partition_wire');
  let deferredCleanupPending = false;
  try {
    const { staging, byteLength, guardOffset, readbackSize } = await recordPartitionF16BoundaryReadback(
      recorder,
      input,
      shape
    );
    signal.throwIfAborted();
    recorder.submit({ cleanup: 'deferred' });
    deferredCleanupPending = true;
    let mapped = false;
    let bytes;
    try {
      await staging.mapAsync(GPU_MAP_MODE_READ, 0, readbackSize);
      mapped = true;
      bytes = staging.getMappedRange(0, readbackSize).slice(0);
    } finally {
      if (mapped) {
        staging.unmap();
        mapped = false;
      }
    }
    deferredCleanupPending = false;
    await recorder.completeDeferredCleanup();
    signal.throwIfAborted();
    return decodePartitionF16BoundaryBytes(bytes, byteLength, guardOffset);
  } finally {
    if (deferredCleanupPending) {
      deferredCleanupPending = false;
      try { await recorder.device.queue.onSubmittedWorkDone(); } catch {}
      try { await recorder.completeDeferredCleanup({ discardPooled: true }); } catch {}
    } else {
      await recorder.abort();
    }
  }
}
