export declare function requireObject(value: unknown, label: string, errors: string[]): boolean;
export declare function requireExactKeys(value: unknown, allowed: ReadonlySet<string>, label: string, errors: string[]): void;
export declare function requireString(value: unknown, label: string, errors: string[]): void;
export declare function requireDigest(value: string | null | undefined, label: string, errors: string[]): void;

export declare function isSha256Digest(value: unknown): value is string;

export declare function requireId(value: unknown, label: string, errors: string[]): void;

export declare function requireInstant(value: unknown, label: string, errors: string[]): void;

// An object with exactly an `id` and a SHA-256 `digest`.
export declare function requireIdentity(value: unknown, label: string, errors: string[]): void;
