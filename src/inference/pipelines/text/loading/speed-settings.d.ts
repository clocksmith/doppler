import type { RuntimeConfigSchema, ManifestSchema } from '../../../../config/schema/index.js';

/**
 * Settles the session fields that only say how fast to run: the caller's value, else the library's
 * rule for the model and the GPU. What the manifest asks for is logged when something else runs.
 */
export function settleSpeedSettings<Overrides extends Partial<RuntimeConfigSchema> | null>(
  runtimeConfig: RuntimeConfigSchema,
  runtimeOverrides: Overrides,
  manifest: ManifestSchema,
  /** As the adapter reports it, such as "amd"; null without a device. */
  gpuVendor: string | null
): { runtimeConfig: RuntimeConfigSchema; runtimeOverrides: Overrides; manifest: ManifestSchema };
