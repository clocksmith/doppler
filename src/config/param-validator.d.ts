/** Public validation failures carry DOPPLER_CONFIG_INVALID and actionable messages. */
export function validateCallTimeOptions(options?: Record<string, unknown> | null): void;

export function validateRuntimeOverrides(overrides?: {
  inference?: {
    kernelPath?: Record<string, unknown> | null;
    modelOverrides?: Record<string, unknown> | null;
  } | null;
} | null): void;

export function validateModelOverrides(
  modelOverrides?: Record<string, unknown> | null,
  label?: string
): void;

export function validateRuntimeConfig(runtimeConfig?: {
  shared?: {
    debug?: {
      pipeline?: { enabled?: boolean | null } | null;
      trace?: { enabled?: boolean | null } | null;
      logLevel?: { defaultLogLevel?: string | null } | null;
    } | null;
  } | null;
  loading?: {
    expertPreparation?: import("./schema/runtime/loading.schema.js").ExpertPreparationConfigSchema | null;
    allowF32UpcastNonMatmul?: boolean | null;
  } | null;
  inference?: {
    compute?: {
      keepF32Weights?: boolean | null;
      activationDtype?: string | null;
    } | null;
    kernelPath?: Record<string, unknown> | null;
  } | null;
} | null): void;

export function createConfigInvalidError(message: string): Error & { code: string };

export function normalizeNodeWebGpuPollIntervalMs(value: unknown): number | undefined;

export function assertNodeWebGpuPollIntervalUnsupportedInBrowser(
  runtimeConfig?: { shared?: { tooling?: { nodeWebGpuPollIntervalMs?: unknown } | null } | null } | null,
  globalRuntimeConfig?: { shared?: { tooling?: { nodeWebGpuPollIntervalMs?: unknown } | null } | null } | null
): void;

export function validateUnsupportedSessionOptions(
  session?: { useOrtFlashPrefillAttention?: unknown } | null,
  label?: string
): void;
