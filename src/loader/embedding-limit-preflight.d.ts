export const MAX_SPLIT4_EMBEDDING_SECTIONS: 4;
export const MAX_SPLIT8_EMBEDDING_SECTIONS: 8;
export const MAX_SPLIT_EMBEDDING_SECTIONS: 8;
export const SPLIT_EMBEDDING_STORAGE_BUFFER_OVERHEAD: 2;

export function resolveEmbeddingKernel(manifest: unknown, resolvedKernelPaths?: readonly unknown[]): { kernel: string; entry: string } | null;

export function getEmbeddingFloatDtype(location: unknown, embeddingKernel?: unknown): string;

export function expectsPackedF16SplitGpuEmbeddingKernel(embeddingKernel: unknown): boolean;

export function expectsSplitGpuEmbeddingKernel(embeddingKernel: unknown): boolean;

export function getSplitGpuEmbeddingKernelSectionCount(embeddingKernel: unknown): number;

export function getSplitGpuEmbeddingRequiredStorageBuffers(sectionCount: number): number;

export function canAutoSplitGpuEmbedding(options?: {
  location?: unknown;
  embeddingKernel?: unknown;
  materializedDtype?: string | null;
  hostHasShaderF16?: boolean | null;
  preserveF32Embeddings?: boolean;
}): boolean;

export function resolveAutoSplitSectionCap(
  requiredSplitSections: number | null,
  device?: unknown
): number;

export function getMaxSplitGpuEmbeddingSectionsForDevice(
  embeddingKernel?: unknown,
  device?: unknown
): number;

export function createGpuResidentEmbeddingLimitError(options: {
  name: string;
  location: unknown;
  embeddingKernel?: unknown;
  materializedDtype?: string | null;
}): Error | null;

export function resolveManifestGpuResidentEmbeddingLimitError(
  manifest: unknown,
  options?: {
    storageManifest?: unknown;
    resolvedKernelPaths?: unknown[];
    runtimeConfig?: unknown;
  }
): Error | null;
