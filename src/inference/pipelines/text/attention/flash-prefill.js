import { getKernelPathAttentionVariant } from '../../../../config/kernel-path-loader.js';
import { getKernelConfig } from '../../../../gpu/kernels/kernel-configs.js';
import { log } from '../../../../debug/index.js';

const SETTING = 'inference.session.useFlashPrefillAttention';

/** @type {typeof import('./flash-prefill.js').resolveFlashPrefill} */
export function resolveFlashPrefill(runtimeConfig, runtimeOverrides, modelConfig, kernelPath) {
  const { session } = runtimeConfig.inference;
  if (session.useFlashPrefillAttention !== true) return runtimeConfig;
  const variants = Array.from({ length: modelConfig.numLayers }, (_, layer) => (
    getKernelPathAttentionVariant('prefill', layer, kernelPath ?? null)
  )).filter((variant) => variant != null);
  const flash = variants.filter((variant) => getKernelConfig('attention', variant).variantMetadata?.tier === 'flash_prefill');
  if (flash.length > 0 && flash.length === variants.length) return runtimeConfig;
  // The model's file wins only over a load that passes a configuration, so without one a true
  // comes from the caller's global configuration.
  const isChosen = runtimeOverrides == null || runtimeOverrides.inference?.session?.useFlashPrefillAttention === true;
  if (isChosen || flash.length > 0) {
    throw new Error(
      `${SETTING} is true, but the model's graph names the flash prefill kernel for ` +
      `${flash.length} of its ${variants.length} attention layers. It needs all of them.`
    );
  }
  log.info('Pipeline', `${SETTING}=false: the model's manifest asks for true, but its graph names no flash prefill kernel.`);
  return {
    ...runtimeConfig,
    inference: { ...runtimeConfig.inference, session: { ...session, useFlashPrefillAttention: false } },
  };
}
