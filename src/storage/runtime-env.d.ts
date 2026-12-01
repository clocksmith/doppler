export function isNodeRuntime(): boolean;
export function hasNodeVersion(): boolean;
export function importNodeModule(specifier: 'node:fs/promises'): Promise<typeof import('node:fs/promises')>;
export function importNodeModule(specifier: 'node:fs'): Promise<typeof import('node:fs')>;
export function importNodeModule(specifier: 'node:path'): Promise<typeof import('node:path')>;
export function importNodeModule(specifier: 'node:url'): Promise<typeof import('node:url')>;
export function importNodeModule(specifier: 'node:crypto'): Promise<typeof import('node:crypto')>;
export function importNodeModule(specifier: string): Promise<Record<string, unknown>>;
