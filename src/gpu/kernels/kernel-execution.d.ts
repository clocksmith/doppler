export declare function unifiedKernelWrapper(
  opName: string,
  target: GPUDevice | { device: GPUDevice; beginComputePass: unknown } | null,
  variant: string,
  bindings: unknown[],
  uniforms: Record<string, number>,
  workgroups: number | number[] | { indirectBuffer: GPUBuffer; indirectOffset?: number },
  constants?: Record<string, number | boolean> | null,
  extraBindings?: unknown[] | null,
  dispatchLabel?: string | null,
  signal?: AbortSignal | null
): Promise<boolean>;

export interface KernelOutputSpec {
  supplied?: GPUBuffer | null;
  bytes?: number;
  usage?: number;
  label?: string;
}

export declare function withKernelOutputs<T, Names extends string>(
  target: import('../command-recorder.js').CommandRecorder | GPUDevice | null,
  specs: Record<Names, KernelOutputSpec>,
  execute: (outputs: Record<Names, GPUBuffer>) => Promise<T>
): Promise<T>;

export declare function withKernelOutput<T>(
  target: import('../command-recorder.js').CommandRecorder | GPUDevice | null,
  supplied: GPUBuffer | null, bytes: number, label: string,
  execute: (output: GPUBuffer) => Promise<T>
): Promise<T>;

export declare function resolveExecution(recorder?: import('../command-recorder.js').CommandRecorder | null): {
  recorder: import('../command-recorder.js').CommandRecorder | null; device: GPUDevice;
};

/** A recorder releases its own uniform buffers after submission. */
export declare function destroyImmediateUniformBuffer(execution: ReturnType<typeof resolveExecution>, uniformBuffer: GPUBuffer): void;

export declare function releaseRunResources(uniformBuffer: GPUBuffer | null | undefined, ownedBuffers: Iterable<GPUBuffer | null | undefined>): void;

/** Return a buffer to the pool, or let the recorder do so once its commands no longer need it. */
export declare function retireOrReleaseBuffer(recorder: import('../command-recorder.js').CommandRecorder | null | undefined, buffer: GPUBuffer | null | undefined): void;

export declare function destroyAfterSubmit(device: GPUDevice, buffer: GPUBuffer | null | undefined): void;
