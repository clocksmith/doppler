import type { KernelConfig } from './kernel-configs.js';

export declare function validateMatmulWorkgroupCapacity(config: KernelConfig): void;
export declare function validateMulticolF16aConstants(
  config: KernelConfig,
  workgroupSize: readonly number[],
  variantMetadata: KernelConfig['variantMetadata'],
  constants: Record<string, unknown> | null | undefined,
): void;
