import type { InferenceConfigSchema } from "../config/schema/execution/inference.schema.js";
import type { ManifestInferenceSchema } from "../config/schema/manifest/manifest.schema.js";

/**
 * Build RoPE configuration from explicit converter config and HF config.
 *
 * HF rope_scaling is treated as source of truth when present.
 * If absent, Gemma 3 style rope_parameters are mapped from:
 * - full_attention: ropeTheta + global scaling
 * - sliding_attention: ropeLocalTheta + local scaling
 * - proportional RoPE: explicit frequency-base dims for non-uniform head geometry
 */
export declare function buildRoPEConfig(
  converterInference: InferenceConfigSchema,
  config: Record<string, unknown>
): ManifestInferenceSchema['rope'];

/**
 * Explicit inverse frequencies (f32) for a source config with `rope_type: "llama3"`.
 * Any other config returns `configured` unchanged; a different configured list is refused.
 */
export declare function resolveLlama3InverseFrequencies(
  config: Record<string, unknown>,
  configured?: number[] | null
): number[] | null;
