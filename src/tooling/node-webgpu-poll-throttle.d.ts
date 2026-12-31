export interface NodeWebGpuPollThrottleHandle {
  readonly active: boolean;
  readonly intervalMs: number;
  readonly reason: 'active' | 'disabled' | 'missing-gpu' | 'global-not-writable' | 'provider-not-webgpu';
  uninstall(): void;
}

export interface NodeWebGpuPollThrottleOptions {
  gpu: unknown;
  adapter?: unknown;
  intervalMs?: number | null;
  targetGlobal?: typeof globalThis | Record<string, unknown>;
  scheduleImmediate?: (cb: (...args: unknown[]) => void, ...args: unknown[]) => unknown;
  nowMs?: () => number;
}

export declare function installNodeWebGpuPollThrottle(
  options?: NodeWebGpuPollThrottleOptions,
): NodeWebGpuPollThrottleHandle;
