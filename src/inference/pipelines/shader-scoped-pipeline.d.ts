export { createRuleRegistry } from '../../rules/rule-registry.js';
import type { ShaderSourceScope } from '../../gpu/kernels/shader-source-scope.js';
export type PipelineOperationKind = 'execution' | 'streaming' | 'mutation' | 'live-setting' | 'reset' | 'inspection' | 'shutdown';
export type PipelineOperationContract = Readonly<Record<string, PipelineOperationKind
  | Readonly<{ kind: 'execution'; context: 'explicit' }>>>;
export declare const PIPELINE_OPERATIONS: PipelineOperationContract;
/** One owner per pipeline; unload seals it immediately and drains queued cleanup. */
export declare function scopePipelineShaders<T extends object>(pipeline: T, scope?: ShaderSourceScope | null,
  operations?: PipelineOperationContract, registries?: {
    ruleRegistry: import('../../rules/rule-registry.js').RuleRegistry;
    kernelRegistry: import('../../config/kernel-registry-contract.js').KernelRegistry;
  }, observer?: import('../../debug/log.js').DiagnosticObserver | null): T;
/** Retain the session through a host operation and its evidence construction. */
export declare function runPipelineOperation<P extends object, T>(pipeline: P, action: (pipeline: P) => T | Promise<T>, signal?: AbortSignal): Promise<T>;
/** Prepare and activate an adapter exclusively; closing prevents late activation. */
export declare function updatePipelineAdapter<T>(
  pipeline: { setLoRAAdapter(adapter: T): void },
  prepare: () => T | Promise<T>
): Promise<T>;
/** Prepare exclusively without activation; closing drains preparation before cleanup. */
export declare function preparePipelineAdapter<T>(pipeline: object, prepare: () => T | Promise<T>): Promise<T>;

export declare function resolvePipelineRegistries(registries?: Partial<import('../../config/execution-registry-contract.js').ExecutionRegistries>):
  import('../../config/execution-registry-contract.js').ResolvedExecutionRegistries & { readonly isCanonical: boolean };
