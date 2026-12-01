/**
 * Doppler Provider — governed local-first inference with policy-routed fallback.
 *
 * @module client/provider
 */

/** Canonical four routing modes. */
export type PolicyMode = 'local-only' | 'prefer-local' | 'prefer-cloud' | 'cloud-only';

export type InferenceSource = 'local' | 'fallback';

/**
 * Fine-grained failure class vocabulary. Single taxonomy shared between
 * the failure classifier, receipt payloads, and the `fallbackOn` policy list.
 */
/** Spellings accepted in fallbackOn before the kebab-case rename; never emitted. */
export type LegacyFailureClass =
  | 'gpu_device_lost'
  | 'gpu_oom'
  | 'gpu_timeout'
  | 'gpu_unsupported'
  | 'gpu_unavailable'
  | 'model_load_failed'
  | 'policy_denied'
  | 'runtime_internal'
  | 'fallback_failed';

export type FailureClass =
  | 'cancelled'
  | 'gpu-device-lost'
  | 'gpu-oom'
  | 'gpu-timeout'
  | 'gpu-unsupported'
  | 'gpu-unavailable'
  | 'model-load-failed'
  | 'policy-denied'
  | 'runtime-internal'
  | 'fallback-failed'
  | 'unknown';

export interface ModelHandle {
  loaded: boolean;
  modelId: string;
  logicalModelId?: string;
  resolvedArtifactVariantId?: `sha256:${string}` | null;
  manifestHash?: string | null;
  manifest: object | null;
  deviceInfo: object | null;
  generateText(prompt: unknown, opts?: object): Promise<string>;
  generateWithEvidence?(prompt: unknown, opts?: object): Promise<{
    outputText: string;
    resolution: ResolutionIdentity;
  }>;
  unload(): Promise<void>;
}

export interface ProviderLocalConfig {
  model?: string;
  handle?: ModelHandle;
  runtimeConfig?: object | null;
  onProgress?: ((progress: { phase: string; percent: number; message: string }) => void) | null;
}

export interface ProviderFallbackConfig {
  provider: string;
  model: string;
  apiKey?: string | null;
  baseUrl?: string | null;
}

export interface ProviderPolicyConfig {
  mode?: PolicyMode;
  id?: string | null;
  fallbackOn?: Array<FailureClass | LegacyFailureClass> | null;
}

export interface FaultInjectionConfig {
  enabled: boolean;
  failureCode?: string;
  stage?: string;
  probability?: number;
}

export interface ProviderDiagnosticsConfig {
  receipts?: boolean;
  faultInjection?: FaultInjectionConfig;
}

export interface ProviderConfig {
  local?: ProviderLocalConfig;
  fallback?: ProviderFallbackConfig;
  policy?: ProviderPolicyConfig;
  diagnostics?: ProviderDiagnosticsConfig;
}

export interface ReceiptModel {
  id: string;
  hash: string | null;
  fallbackId: string | null;
}

export interface ReceiptDevice {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  hasF16: boolean;
  hasSubgroups: boolean;
  maxBufferSize: number;
  submitProbeMs: number | null;
  deviceEpoch: number;
}

export interface ReceiptFailure {
  failureClass: FailureClass;
  failureCode: string;
  stage: string;
  surface: string;
  device: string | null;
  modelId: string | null;
  runtimeProfile: string | null;
  kernelPathId: string | null;
  isSimulated: boolean;
  message: string;
}

export interface ReceiptFallbackDecision {
  reason: string;
  eligible: boolean;
  executed: boolean;
  deniedReason: string | null;
}

export interface ResolutionIdentity {
  schema: 'doppler.resolution-identity/v1';
  logicalModelId: string;
  resolvedArtifactVariantId: `sha256:${string}`;
  resolvedExecutionId: `sha256:${string}`;
}

export interface ProviderReceiptV1 {
  receiptVersion: 'doppler-provider-receipt-v1';
  receiptId: string;
  source: InferenceSource;
  policyMode: string;
  policyId: string | null;
  model: ReceiptModel;
  device: ReceiptDevice | null;
  failure: ReceiptFailure | null;
  fallbackDecision: ReceiptFallbackDecision | null;
  localDurationMs: number | null;
  fallbackDurationMs: number | null;
  totalDurationMs: number;
  timestamp: string;
  diagnoseArtifactRef: string | null;
  resolutionStatus: 'resolved' | 'unavailable';
  resolution: ResolutionIdentity | null;
  resolutionUnavailableReason: string | null;
}

export interface ProviderResult {
  text: string;
  inferenceSource: InferenceSource;
  receipt: ProviderReceiptV1 | null;
}

export interface ProviderGenerateOptions {
  prompt?: string;
  temperature?: number;
  maxTokens?: number;
  /**
   * Cancels the call. A cancelled call rejects with the cancellation error and never
   * runs, or continues running, on the other provider.
   */
  signal?: AbortSignal;
}

export interface DopplerProvider {
  generate(promptOrOptions: string | ProviderGenerateOptions): Promise<ProviderResult>;
  unload(): Promise<void>;
}

export function createDopplerProvider(config: ProviderConfig): DopplerProvider;

export { wrapPipelineAsHandle, wrapPipelineAsDreamProvider } from './wrap-pipeline-handle.js';
