import { getKernelPathAttentionVariant } from '../../../../config/kernel-path-loader.js';
import { isSlidingLayerType } from '../../../../config/schema/execution/execution-schedule.schema.js';
import { assertTwoSidedWindowVariant } from '../../../../gpu/kernels/attention/plan.js';

/** @type {typeof import('./window-shaders.js').assertAttentionWindowShaders} */
export function assertAttentionWindowShaders(modelConfig, kernelPath) {
  if (modelConfig.causalAttention !== false || !(Number(modelConfig.slidingWindow) > 0)) return;
  const { layerTypes } = modelConfig;
  for (let layer = 0; layer < modelConfig.numLayers; layer += 1) {
    if (Array.isArray(layerTypes) && !isSlidingLayerType(layerTypes[layer])) continue;
    for (const phase of /** @type {const} */ (['prefill', 'decode'])) {
      const variant = getKernelPathAttentionVariant(phase, layer, kernelPath ?? null);
      if (!variant) {
        throw new Error(
          `Layer ${layer} has a two-sided attention window, but the model's ${phase} graph names no attention shader.`
        );
      }
      assertTwoSidedWindowVariant(variant);
    }
  }
}
