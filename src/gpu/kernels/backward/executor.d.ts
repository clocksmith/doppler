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

/** How one backward kernel fills its uniforms and sizes its output. */
export interface BackwardKernelSpec<Options extends object> {
  uniformSize: number;
  writeUniforms: (view: DataView, options: Options) => void;
  calcWorkgroups: (options: Options) => number | [number, number, number];
  outputBytes: (options: Options) => number;
  outputShape: (options: Options) => number[];
  dtype?: (options: Options, inputs: Tensor[]) => Tensor['dtype'];
  validate?: (options: Options) => void;
  getDevice?: boolean;
}

export interface BackwardKernel {
  /** The last argument is the kernel's options; the tensors before it are its inputs, in binding order. */
  run: (...args: [...Tensor[], object]) => Promise<Tensor>;
  record: (recorder: CommandRecorder, ...args: [...Tensor[], object]) => Promise<Tensor>;
}

export declare function createBackwardKernel<Options extends object>(
  opName: string,
  spec: BackwardKernelSpec<Options>
): BackwardKernel;

export declare function createElementwiseBackwardKernel<Options extends BackwardKernelOptions>(
  opName: string,
  overrides?: Pick<BackwardKernelSpec<Options>, 'writeUniforms' | 'validate'>
): {
  run: (input: Tensor, gradOutput: Tensor, options?: Options) => Promise<Tensor>;
  record: (recorder: CommandRecorder, input: Tensor, gradOutput: Tensor, options?: Options) => Promise<Tensor>;
};
