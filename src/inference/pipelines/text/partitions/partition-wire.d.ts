import type { CommandRecorder } from '../../../../gpu/command-recorder.js';

export interface PartitionF16BoundaryReadback {
  staging: GPUBuffer;
  byteLength: number;
  guardOffset: number;
  readbackSize: number;
}

/** Record explicit GPU f32->f16 narrowing and finiteness guard into a tracked pooled staging buffer. */
export function recordPartitionF16BoundaryReadback(
  recorder: CommandRecorder,
  input: GPUBuffer,
  shape: readonly number[]
): Promise<PartitionF16BoundaryReadback>;

/** Validate the finiteness guard word at guardOffset and return owned f16 wire bytes. */
export function decodePartitionF16BoundaryBytes(
  bytes: ArrayBuffer,
  byteLength: number,
  guardOffset: number
): ArrayBuffer;

/** Borrowed f32 GPU activation -> owned finite f16 wire bytes through declared GPU casts.
 * Throws on nonfinite/out-of-range input, cancellation or failed completion. */
export function readPartitionF16Boundary(input: GPUBuffer, shape: readonly number[], signal: AbortSignal): Promise<ArrayBuffer>;
