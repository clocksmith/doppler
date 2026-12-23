export interface NodeFileReader {
  readRange(offset?: number, length?: number | null): Promise<ArrayBuffer>;
  getSize(): Promise<number>;
  close(): Promise<void>;
}

export interface NodeFileAccess {
  readRange(fileRef: string | URL, offset?: number, length?: number | null): Promise<ArrayBuffer>;
  getSize(fileRef: string | URL): Promise<number>;
  close(): Promise<void>;
}

export declare function createNodeFileAccess(): NodeFileAccess;

/**
 * Opens a regular file for reading; the caller closes the descriptor. Refuses a link at the name, a pipe,
 * and a file replaced while it opens. `platform` is for tests.
 */
export function openRegularFile(
  fs: Pick<typeof import('node:fs'), 'constants' | 'openSync' | 'closeSync' | 'fstatSync' | 'lstatSync'>,
  filename: string, platform?: NodeJS.Platform): number;
