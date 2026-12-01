import type { CommandRecorder } from '../../command-recorder.js';
import type { Tensor } from '../../tensor.js';

export interface BackwardKernelOptions {
  count?: number;
  outputBuffer?: GPUBuffer | null;
}

export declare function runBackwardKernel(
  opName: string,
  input: Tensor,
  gradOutput: Tensor,
  uniformSize: number,
  writeUniforms: (view: DataView, count: number) => void,
  options?: BackwardKernelOptions
): Promise<Tensor>;

export declare function recordBackwardKernel(
  recorder: CommandRecorder,
  opName: string,
  input: Tensor,
  gradOutput: Tensor,
  uniformSize: number,
  writeUniforms: (view: DataView, count: number) => void,
  options?: BackwardKernelOptions
): Promise<Tensor>;

export declare function createBackwardKernel(
  opName: string,
  spec: Record<string, unknown>
): {
  run: (...args: unknown[]) => Promise<Tensor>;
  record: (recorder: CommandRecorder, ...args: unknown[]) => Promise<Tensor>;
};

export declare function createElementwiseBackwardKernel(
  opName: string,
  overrides?: Record<string, unknown>
): {
  run: (input: Tensor, gradOutput: Tensor, options?: Record<string, unknown>) => Promise<Tensor>;
  record: (recorder: CommandRecorder, input: Tensor, gradOutput: Tensor, options?: Record<string, unknown>) => Promise<Tensor>;
};
