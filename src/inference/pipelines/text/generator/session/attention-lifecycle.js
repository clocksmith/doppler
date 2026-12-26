import { releaseBuffer } from "../../../../../memory/buffer-pool.js";

/** @type {typeof import('./attention-lifecycle.js').releaseSharedAttentionState} */
export function releaseSharedAttentionState(sharedAttentionState, recorder = null) {
  if (!(sharedAttentionState instanceof Map) || sharedAttentionState.size === 0) {
    return;
  }
  const released = new Set();
  const releaseOnce = (/** @type {GPUBuffer | null} */ buffer) => {
    if (!buffer || released.has(buffer)) {
      return;
    }
    released.add(buffer);
    if (recorder) {
      recorder.trackTemporaryBuffer(buffer);
      return;
    }
    releaseBuffer(buffer);
  };
  /** @typedef {{ kTensor?: { buffer: GPUBuffer } | null, vTensor?: { buffer: GPUBuffer } | null } | null | undefined} SharedEntry */
  for (const entry of /** @type {Iterable<SharedEntry>} */ (sharedAttentionState.values())) {
    releaseOnce(entry?.kTensor?.buffer ?? null);
    releaseOnce(entry?.vTensor?.buffer ?? null);
  }
  sharedAttentionState.clear();
}
