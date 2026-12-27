/** True for a value that starts with a protocol; false for a path, a Windows drive path included. */
export declare function isAbsoluteUrl(value: unknown): value is string;
export declare function isWindowsDrivePath(value: unknown): value is string;
export declare function windowsDrivePathToFileUrl(value: string): string;
