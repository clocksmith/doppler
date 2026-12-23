export declare function logKernelSelectionOnce(
  operation: string,
  payload: { variant?: string; reason?: string }
): void;

/** Record once that the first forward pass completed. */
export declare function markWarmed(): void;
