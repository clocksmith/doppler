// Each throws `runtime optimization: <label> ...` and returns the value.
export declare function assertObject<T>(value: T, label: string): NonNullable<T>;
export declare function assertExactKeys(value: object, keys: Iterable<string>, label: string): void;
export declare function assertString(value: unknown, label: string): string;
export declare function assertIntegerRange(value: unknown, label: string, minimum: number, maximum: number): number;
