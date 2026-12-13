import { importNodeModule } from './runtime-env.js';

// A shard file whose hash this process already verified is not hashed again
// while its size and mtime are unchanged. The record lives only in this
// process, keyed by the resolved file, so a new process verifies again.
/** @type {Map<string, string>} */
const verifiedByFile = new Map();

/** @type {typeof import('./node-stat-verification.js').createNodeStatVerification} */
export function createNodeStatVerification(resolveFile) {
  /** @param {string} relativePath @param {string} expectedHash @param {number} expectedSize */
  const statKey = async (relativePath, expectedHash, expectedSize) => {
    const fileRef = await resolveFile(relativePath);
    const fs = await importNodeModule('node:fs/promises');
    const st = await fs.stat(fileRef);
    if (st.size !== expectedSize) return { fileRef, key: null };
    return { fileRef, key: `${fileRef}|${st.size}|${st.mtimeMs}|${expectedHash}` };
  };
  return {
    async isSourceVerified(relativePath, expectedHash, expectedSize) {
      try {
        const { fileRef, key } = await statKey(relativePath, expectedHash, expectedSize);
        return key !== null && verifiedByFile.get(fileRef) === key;
      } catch {
        return false;
      }
    },
    async markSourceVerified(relativePath, expectedHash, expectedSize) {
      try {
        const { fileRef, key } = await statKey(relativePath, expectedHash, expectedSize);
        if (key !== null) verifiedByFile.set(fileRef, key);
      } catch {}
    },
  };
}
