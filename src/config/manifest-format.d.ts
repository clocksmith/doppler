/** The format this release writes and reads. */
export declare const RDRR_VERSION: number;

/** The window as a manifest file states it. */
export interface ManifestAttentionWindow {
  /** Tokens: with "past" the last `size` ending with the token itself, with "both" |query - key| < size. */
  size: number;
  sides: 'past' | 'both';
}

/**
 * Refuses a manifest of a version other than RDRR_VERSION before anything else in it is read; one without a
 * version is left to the validator. Returns the manifest with inference.attention.window turned into slidingWindow and slidingWindowSides, which is
 * what everything after the parser reads. A manifest without that field is returned as it is.
 */
export declare function readManifestFormat<T>(manifest: T): T;

/**
 * The manifest as it goes into a file: one that has a window states it as inference.attention.window. One
 * without a window keeps slidingWindow: null, which every release reads.
 */
export declare function writeManifestFormat<T>(manifest: T): T;
