import type { KernelPathPolicy, KernelPathSource } from '../../config/kernel-path-loader.js';
import type { KernelPathSchema, RuntimeConfigSchema } from '../../config/schema/index.js';

export interface RuntimeStateSnapshot {
  runtimeConfig: RuntimeConfigSchema | null;
  activeKernelPath: KernelPathSchema | null;
  activeKernelPathSource: KernelPathSource | null;
  activeKernelPathPolicy: KernelPathPolicy | null;
}

export declare function cloneRuntimeConfig<T extends object>(runtimeConfig: T | null | undefined): T | null;
export declare function snapshotRuntimeState(): RuntimeStateSnapshot;
export declare function restoreRuntimeState(snapshot: RuntimeStateSnapshot | null | undefined): void;
export declare function runWithRuntimeIsolationForSuite<T>(run: () => Promise<T>): Promise<T>;
