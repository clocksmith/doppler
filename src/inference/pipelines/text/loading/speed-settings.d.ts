import type { RuntimeConfigSchema, ManifestSchema } from '../../../../config/schema/index.js';
import type { KernelCapabilities } from '../../../../gpu/device.js';

/**
 * Settles the session fields that only say how fast to run: the caller's value, else the library's
 * rule for the model and the GPU. What the manifest asks for is logged when something else runs.
 */
export function settleSpeedSettings<Overrides extends Partial<RuntimeConfigSchema> | null>(
  runtimeConfig: RuntimeConfigSchema,
  runtimeOverrides: Overrides,
  manifest: ManifestSchema,
  /** The GPU's; null without a device. */
  capabilities: KernelCapabilities | null
): { runtimeConfig: RuntimeConfigSchema; runtimeOverrides: Overrides; manifest: ManifestSchema };
