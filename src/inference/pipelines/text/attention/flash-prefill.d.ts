import type { RuntimeConfigSchema } from '../../../../config/schema/index.js';
import type { getKernelPathAttentionVariant } from '../../../../config/kernel-path-loader.js';

/**
 * Settles inference.session.useFlashPrefillAttention with the model's graph, which alone decides
 * the shader that runs. A true from the manifest without a flash kernel in the graph becomes false,
 * with one log line; a caller's true is refused there, before any weights are read.
 */
export declare function resolveFlashPrefill(
  runtimeConfig: RuntimeConfigSchema,
  /** What the caller passed to the load, or null when nothing was passed. */
  runtimeOverrides: Partial<RuntimeConfigSchema> | null,
  modelConfig: { numLayers: number },
  kernelPath: Parameters<typeof getKernelPathAttentionVariant>[2]
): RuntimeConfigSchema;
