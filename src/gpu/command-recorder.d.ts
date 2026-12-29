/**
 * CommandRecorder - Batched GPU Command Recording
 *
 * Enables recording multiple GPU operations into a single command buffer,
 * avoiding per-kernel submit overhead. Manages temporary buffers automatically.
 */

/** Options for CommandRecorder */
export interface RecorderOptions {
  /** Enable GPU timestamp profiling (requires 'timestamp-query' feature) */
  profile?: boolean;
  /** Explicit observation phase; null leaves timings unattributed. */
  profilePhase?: 'prefill' | 'decode' | null;
  /** Collect per-label operation counts for diagnostics. Defaults to true. */
  recordLabels?: boolean;
  /** Collect per-dispatch geometry for evidence ledgers. Defaults to true. */
  recordDispatches?: boolean;
  /** Aggregate identical label/kind/geometry records in-place to reduce observer overhead. */
  aggregateDispatches?: boolean;
}

/** Profiling result - maps kernel label to time in milliseconds */
export type ProfileTimings = Record<string, number>;

export interface RecorderProfile {
  status: 'pending' | 'unavailable' | 'failed' | 'complete' | 'incomplete';
  recorderLabel: string;
  computePasses: number;
  measuredPasses: number;
  unmeasuredPasses: number;
  /** Compute-only coverage; no claim about copies, other queues or complete-request wall time. */
  scope: string;
  intervals: Array<{
    label: string;
    /** Dispatch invocations; unknown for a manually recorded raw pass. */
    count: number | null;
    durationMs: number;
    /** Null for raw passes whose dispatches the recorder does not own. */
    dispatch: null | {
      kind: 'direct' | 'indirect';
      workgroups: number[] | null;
      pipelineLabel: string | null;
      pipeline: import('./kernels/pipeline-cache.js').PipelineProvenance | null;
    };
  }>;
}

/**
 * CommandRecorder wraps a GPUCommandEncoder and manages temporary resources.
 */
export declare class CommandRecorder {
  readonly device: GPUDevice;
  readonly label: string;
  decodeWorkspace: import('./prepared-decode-workspace.js').PreparedDecodeWorkspace | null;

  /**
   */
  constructor(device?: GPUDevice | null, label?: string, options?: RecorderOptions);

  /**
   * Check if profiling is enabled and available.
   */
  isProfilingEnabled(): boolean;

  /** Attribute subsequent timestamped passes without changing computation. */
  setProfilePhase(phase: 'prefill' | 'decode' | null): void;

  /**
   * Create a temporary buffer that will be destroyed after submit.
   * Use for uniform buffers and other per-operation temporaries.
   *
   */
  createTempBuffer(size: number, usage: GPUBufferUsageFlags, label?: string): GPUBuffer;

  /**
   * Create an indirect dispatch buffer initialized with workgroup counts.
   * Buffer usage includes STORAGE so GPU kernels can update counts.
   */
  createIndirectDispatchBuffer(
    workgroups?: [number, number, number] | Uint32Array,
    label?: string
  ): GPUBuffer;

  /**
   * Update an indirect dispatch buffer with new workgroup counts.
   */
  writeIndirectDispatchBuffer(
    buffer: GPUBuffer,
    workgroups: [number, number, number] | Uint32Array,
    offset?: number
  ): void;

  /**
   * Create a uniform buffer, write data, and track for cleanup.
   * Uses content-addressed caching for identical uniform data.
   *
   */
  createUniformBuffer(data: ArrayBuffer | ArrayBufferView, label?: string): GPUBuffer;

  /**
   * Begin a compute pass on the encoder.
   * When profiling is enabled, injects timestampWrites to measure GPU execution time.
   *
   */
  beginComputePass(label?: string): GPUComputePassEncoder;

  /**
   * Close the active coalesced compute pass, if one is open.
   */
  closeActiveComputePass(): void;

  /**
   * Record a simple dispatch. Non-profiling recorders coalesce consecutive
   * dispatches into one compute pass until a raw encoder boundary.
   */
  recordDispatch(
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    workgroups: [number, number, number],
    label?: string
  ): void;

  /**
   * Record an indirect dispatch with the same pass coalescing behavior.
   */
  recordDispatchIndirect(
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    indirectBuffer: GPUBuffer,
    indirectOffset?: number,
    label?: string
  ): void;

  /**
   * Get the raw encoder for advanced use cases.
   */
  getEncoder(): GPUCommandEncoder;

  /**
   * Track a buffer for cleanup after submit.
   * Pooled buffers are released back to the pool; non-pooled buffers are destroyed.
   *
   */
  trackTemporaryBuffer(buffer: GPUBuffer): void;

  /**
   * Acquire a recorder-local pooled scratch buffer keyed by (key, exact byteLength, usage)
   * on this recorder's device. Owned until submit/abort and immune to early retirement.
   */
  acquireScratchBuffer(
    key: string,
    byteLength: number,
    usage?: GPUBufferUsageFlags,
    label?: string
  ): GPUBuffer;

  /** Guard sequential recorder-local scratch reuse against overlapping async invocations. */
  withScratchLease<T>(scope: string, fn: () => Promise<T>): Promise<T>;

  /**
   * Track a pooled buffer that no later recorded command uses. After `submitPartial()` and a wait for that
   * work, `reclaimRetiredBuffers()` returns it to the pool; otherwise it is released with the other buffers.
   */
  retireBuffer(buffer: GPUBuffer): void;

  /** Return buffers retired before the last `submitPartial()`. Call only once that submission has finished. */
  reclaimRetiredBuffers(): void;

  /**
   * Schedule async work that must run after GPU submission completes but before
   * recorder-owned cleanup makes the captured data unavailable.
   * Diagnostic failures are logged and do not invalidate output.
   */
  enqueueCompletionTask(task: () => Promise<void> | void): void;

  /**
   * Validate submitted results before they may be consumed. All tasks drain and
   * owned resources settle; submitAndWait/completeDeferredCleanup then reject
   * with the first validation failure. Repeated waits preserve that failure.
   */
  enqueueValidationTask(task: () => Promise<void> | void): void;

  /** Submit the recorded prefix and continue recording without readback or cleanup. */
  submitPartial(): void;

  /**
   * Submit all recorded commands and clean up temporary buffers.
   * After calling this, the recorder cannot be reused.
   */
  submit(options?: { cleanup?: 'queue' | 'deferred' }): void;

  /**
   * Finalize a deferred-cleanup submit after another wait condition
   * has already established GPU completion.
   */
  completeDeferredCleanup(options?: { discardPooled?: boolean }): Promise<void>;

  /**
   * Submit and wait for GPU to complete (useful for debugging/profiling).
   * Also flushes the uniform cache's pending destruction queue to clean up
   * any evicted buffers that were referenced by this command buffer.
   */
  submitAndWait(): Promise<void>;

  /**
   * Get statistics about recorded operations.
   */
  getStats(): {
    opCount: number;
    opLabelCounts: Record<string, number>;
    dispatches: Array<{
      label: string;
      kind: 'direct' | 'indirect';
      workgroups: number[] | null;
      count?: number;
    }>;
    computePassCount: number;
    profiling: {
      timingClass: 'instrumented-diagnostic' | 'ordinary-request';
      enabled: boolean;
      phase: 'prefill' | 'decode' | null;
      timestampedPassCount: number;
      untimestampedPassCount: number;
    };
    /** Present only for explicitly requested profiling; available after timing resolution. */
    profile?: RecorderProfile;
    tempBufferCount: number;
    pooledBufferCount: number;
    submitted: boolean;
    submissionCount: number;
  };

  /**
   * Final submit to completion in milliseconds (null until resolved).
   */
  getSubmitLatencyMs(): number | null;

  /**
   * Abort the unsubmitted suffix. Cleanup waits for any submitted prefix.
   */
  abort(): Promise<void> | null;

  /**
   * Resolve profiling timestamps and return per-kernel timings.
   * Must be called after submit() and GPU work is done.
   *
   * Returns a map of kernel label to execution time in milliseconds.
   * Labels with multiple invocations are aggregated (e.g., 'matmul' across all layers).
   *
   */
  resolveProfileTimings(options: {
    /** Group timings by explicit phase. Unscoped passes remain unattributed.
     * Timestamps split compute passes and are diagnostic evidence, not ordinary request latency.
     * Resolving consumes the timestamp resources; choose one aggregation per recorder. */
    groupByPhase: true;
    requireComplete?: boolean;
  }): Promise<Partial<Record<'prefill' | 'decode' | 'unattributed', ProfileTimings>> | null>;
  resolveProfileTimings(options?: {
    groupByPhase?: false;
    /** Reject absent, incomplete, invalid, or unavailable timestamp evidence.
     * Valid durations above 60 seconds remain observable in this mode. */
    requireComplete?: boolean;
  }): Promise<ProfileTimings | null>;

  /**
   * Get a formatted profiling report.
   * Must be called after resolveProfileTimings().
   *
   */
  static formatProfileReport(timings: ProfileTimings): string;
}

/**
 * Create a new CommandRecorder.
 */
export function createCommandRecorder(
  label?: string,
  options?: RecorderOptions,
  device?: GPUDevice | null
): CommandRecorder;

/**
 * Create a profiling-enabled CommandRecorder.
 * Falls back to non-profiling if timestamp-query not available.
 *
 */
export function createProfilingRecorder(
  label?: string,
  device?: GPUDevice | null,
  options?: Omit<RecorderOptions, 'profile'>
): CommandRecorder;

export default CommandRecorder;

export declare function isCommandRecorder(target: unknown): target is CommandRecorder;
