import { realpathSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** @type {typeof import('./main-module.js').isMainModule} */
export function isMainModule(metaUrl) {
  const entryPath = process.argv[1];
  if (!entryPath) return false;
  return realpathSync(path.resolve(fileURLToPath(metaUrl))) === realpathSync(path.resolve(entryPath));
}
