export declare const DEFAULT_KERNEL_PATH_POLICY: {
  readonly mode: 'locked';
  readonly sourceScope: readonly ['model', 'manifest'];
  readonly onIncompatible: 'error';
};

export declare function mergeKernelPathPolicy<T extends {
  mode?: unknown;
  sourceScope?: unknown;
  allowSources?: unknown;
  onIncompatible?: unknown;
}>(
  basePolicy: T | null | undefined,
  overridePolicy: T | null | undefined
): {
  mode: unknown;
  sourceScope: unknown;
  allowSources: unknown;
  onIncompatible: unknown;
};

/** True when the policy lets a capability transform replace kernels that `source` chose. */
export declare function allowsKernelRemap(
  policy: { mode?: unknown; sourceScope?: unknown; allowSources?: unknown; onIncompatible?: unknown },
  source: string
): boolean;
