export interface SourceAttentionWindow {
  causal: false;
  slidingWindow: number | null;
  slidingWindowSides: 'both' | null;
}

/** The window of a source that attends in both directions, or null for one that does not. */
export declare function resolveSourceAttentionWindow(
  rawConfig: Record<string, unknown> | null | undefined
): SourceAttentionWindow | null;

/**
 * The attention section with the fields that a source attending in both directions gives. Fields a
 * conversion config leaves out are filled in; one that states another value is refused.
 */
export declare function applySourceAttentionWindow<T extends Record<string, unknown> | null | undefined>(
  attention: T,
  rawConfig: Record<string, unknown> | null | undefined,
  modelId: string
): T;
