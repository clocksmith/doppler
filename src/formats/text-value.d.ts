// '' for anything that is not a string.
export declare function trimmedText(value: unknown): string;

// null for an empty string, and for anything that is not a string.
export declare function trimmedTextOrNull(value: unknown): string | null;

// Like trimmedTextOrNull, but a number or another value becomes its text.
export declare function stringifiedTextOrNull(value: unknown): string | null;
