import type { CommandRecorder } from '../../command-recorder.js';
import type { Tensor } from '../../tensor.js';
import type { BackwardKernelOptions } from './executor.js';

export interface SoftmaxBackwardOptions extends BackwardKernelOptions {
  rows: number;
  cols: number;
}

export declare function runSoftmaxBackward(
  input: Tensor,
  gradOutput: Tensor,
  options: SoftmaxBackwardOptions
): Promise<Tensor>;

export declare function recordSoftmaxBackward(
  recorder: CommandRecorder,
  input: Tensor,
  gradOutput: Tensor,
  options: SoftmaxBackwardOptions
): Promise<Tensor>;
