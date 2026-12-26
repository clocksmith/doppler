// Return the value, or throw `<label> must be ...`.
export declare function requirePlainObject<T>(value: T, label: string): NonNullable<T>;

export declare function requireNonEmptyString(value: unknown, label: string): string;

export declare function requirePositiveInteger(value: unknown, label: string): number;

// Also accept numeric strings.
export declare function parsePositiveInteger(value: unknown, label: string): number;

// Also accept numeric strings and fractions, which are rounded down.
export declare function floorPositiveInteger(value: unknown, label: string): number;

export declare function parseFiniteNumber(value: unknown, label: string): number;

// The trimmed text; throws `<label> is required.`
export declare function requireText(value: unknown, label: string): string;

export declare function finiteNumberOr<T>(value: unknown, fallback: T): number | T;

// '' for anything that is not a string.
export declare function trimmedText(value: unknown): string;

// null for an empty string, and for anything that is not a string.
export declare function trimmedTextOrNull(value: unknown): string | null;

// Like trimmedTextOrNull, but a number or another value becomes its text.
export declare function stringifiedTextOrNull(value: unknown): string | null;
