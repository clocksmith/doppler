import type {
  NodeWebGPUGlobalMode,
  NodeWebGPUModuleProvider,
  NodeWebGPUProvider,
  NodeWebGPUProviderOptions,
  NodeWebGPUProviderReceipt,
  NodeWebGPUProviderSession,
} from './provider-v1-contract.js';

export declare const DEFAULT_CREATE_ARGS: readonly string[];

export class DopplerNodeWebGPUError extends Error {
  readonly code: string;
  readonly stage: string;
  readonly receipt: NodeWebGPUProviderReceipt | null;
}

export interface DopplerNodeWebGPUContractOptions {
  providerContractModule?: string;
  runtimeConfig?: { shared?: { tooling?: { nodeWebGpuPollIntervalMs?: number | null } | null } | null } | null;
  pollIntervalMs?: number | null;
}

export interface BootstrapNodeWebGPUOptions extends DopplerNodeWebGPUContractOptions {
  providerOptions?: NodeWebGPUProviderOptions;
}

export interface BootstrapNodeWebGPUProviderOptions extends DopplerNodeWebGPUContractOptions {
  provider?: NodeWebGPUProvider;
  id?: string;
  gpu?: NodeWebGPUModuleProvider['gpu'];
  globals?: NodeWebGPUModuleProvider['globals'];
  createArgs?: unknown[];
  adapterOptions?: GPURequestAdapterOptions | null;
  globalMode?: NodeWebGPUGlobalMode;
}

export interface BootstrapNodeWebGPUResult {
  ok: boolean;
  provider: string | null;
  detail: string | null;
  module: unknown;
  session: NodeWebGPUProviderSession | null;
  receipt: NodeWebGPUProviderReceipt | null;
  error?: Error;
}

export interface ReleaseNodeWebGPUResult {
  released: boolean;
  provider: string | null;
  reason: 'not-owned' | null;
  receipt: NodeWebGPUProviderReceipt | null;
}

export interface NodeWebGpuPollThrottleState {
  active: boolean;
  intervalMs: number;
  reason: 'active' | 'disabled' | 'missing-gpu' | 'global-not-writable' | 'provider-not-webgpu';
}

export interface EnsureNodeWebGPUAvailableResult {
  ok: boolean;
  owned: boolean;
  result: BootstrapNodeWebGPUResult | null;
}

export declare function getNodeWebGpuPollThrottleState(): NodeWebGpuPollThrottleState | null;

export declare function assertNodeWebGpuPollThrottleCompatibility(
  options?: Pick<DopplerNodeWebGPUContractOptions, 'runtimeConfig' | 'pollIntervalMs'>,
): void;

export declare function ensureNodeWebGPUAvailable(
  options?: BootstrapNodeWebGPUOptions,
): Promise<EnsureNodeWebGPUAvailableResult>;

export declare function openNodeWebGPU(
  providerOptions: NodeWebGPUProviderOptions,
  options?: DopplerNodeWebGPUContractOptions,
): Promise<NodeWebGPUProviderSession>;

export declare function bootstrapNodeWebGPU(
  options?: BootstrapNodeWebGPUOptions,
): Promise<BootstrapNodeWebGPUResult>;

export declare function releaseNodeWebGPU(): Promise<ReleaseNodeWebGPUResult>;

export declare function bootstrapNodeWebGPUProvider(
  providerSpecifier: string,
  options?: BootstrapNodeWebGPUProviderOptions,
): Promise<BootstrapNodeWebGPUResult>;
