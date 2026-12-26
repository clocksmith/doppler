import { readBuffer } from '../../../../memory/buffer-pool.js';

/** @type {typeof import('./readback.js').readBufferWithCleanup} */
export async function readBufferWithCleanup(buffer, byteLength, cleanup, reader = readBuffer) {
  try {
    return await /** @type {typeof readBuffer} */ (reader)(buffer, byteLength);
  } finally {
    cleanup?.();
  }
}
