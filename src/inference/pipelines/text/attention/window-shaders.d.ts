import type { getKernelPathAttentionVariant } from '../../../../config/kernel-path-loader.js';

/**
 * Refuses, before any weights are read, a model that is not causal and has a sliding window unless
 * every shader its windowed layers would run can cut the window on both sides. A one-token input
 * runs the decode graph, so both phases are checked.
 */
export declare function assertAttentionWindowShaders(
  modelConfig: {
    causalAttention?: boolean;
    slidingWindow?: number | null;
    layerTypes?: readonly string[] | null;
    numLayers: number;
  },
  kernelPath: Parameters<typeof getKernelPathAttentionVariant>[2]
): void;
