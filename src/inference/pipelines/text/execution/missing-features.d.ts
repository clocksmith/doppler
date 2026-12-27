/** Adds to a compile error the absent WebGPU features with which the compile succeeds, if any. */
export function nameMissingFeatures<T extends { capabilities?: object | null }>(
  error: unknown, options: T, compile: (options: T) => unknown
): unknown;
