// Module Web Worker that fetches one HTTP RDRR shard range and verifies its
// SHA-256 digest off the main thread, transferring the verified ArrayBuffer
// back with zero copy. Never weakens or skips hash verification.

/** @param {string} hash */
function isHexSha256(hash) {
  return typeof hash === 'string' && /^[a-f0-9]{64}$/.test(hash);
}

/** @param {ArrayBuffer} buffer */
async function digestSha256Hex(buffer) {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

/** @param {import('./http-verified-shard.worker.js').HttpVerifiedShardWorkerRequest} request */
async function handleRequest(request) {
  const { id, url, path, offset, length, expectedHash } = request;
  const label = typeof path === 'string' && path.length > 0 ? path : String(url);
  let httpCompleted = false;
  let status = 0;
  let rawByteLength = 0;
  try {
    if (
      typeof url !== 'string'
      || url.length === 0
      || !Number.isSafeInteger(offset)
      || offset < 0
      || !Number.isSafeInteger(length)
      || length <= 0
      || !isHexSha256(expectedHash)
    ) {
      throw new Error(`Invalid HTTP verified shard request for ${label}.`);
    }
    const end = offset + length - 1;
    self.postMessage({ id, event: 'fetch-start' });
    const response = await fetch(url, {
      cache: 'no-store',
      headers: { Range: `bytes=${offset}-${end}` },
    });
    if (!response.ok) {
      throw new Error(`Failed to fetch ${url}: ${response.status}`);
    }
    const rawBuffer = await response.arrayBuffer();
    status = response.status;
    rawByteLength = rawBuffer.byteLength;
    httpCompleted = true;

    /** @type {ArrayBuffer} */
    let buffer = rawBuffer;
    if (status !== 206 && rawByteLength > length) {
      const sliceEnd = offset + length;
      if (rawByteLength < sliceEnd) {
        throw new Error(
          `Range response for ${url} ignored offset and was too small: ` +
          `offset=${offset}, expectedEnd=${sliceEnd}, got=${rawByteLength}`
        );
      }
      buffer = rawBuffer.slice(offset, sliceEnd);
    }

    if (buffer.byteLength !== length) {
      throw new Error(
        `Artifact shard short read for verification (${label}): ` +
        `expected=${length}, got=${buffer.byteLength}.`
      );
    }

    const computedHash = await digestSha256Hex(buffer);
    if (computedHash !== expectedHash) {
      throw new Error(
        `Artifact shard hash mismatch for ${label}. ` +
        `Expected ${expectedHash}, got ${computedHash}.`
      );
    }

    /** @type {import('./http-verified-shard.worker.js').HttpVerifiedShardWorkerSuccess} */
    const reply = {
      id,
      ok: true,
      status,
      rawByteLength,
      byteLength: buffer.byteLength,
      buffer,
    };
    self.postMessage(reply, [buffer]);
  } catch (error) {
    const err = /** @type {{ name?: unknown; message?: unknown } | null} */ (error);
    /** @type {import('./http-verified-shard.worker.js').HttpVerifiedShardWorkerFailure} */
    const reply = {
      id,
      ok: false,
      httpCompleted,
      status,
      rawByteLength,
      error: {
        name: typeof err?.name === 'string' && err.name.length > 0 ? err.name : 'Error',
        message: typeof err?.message === 'string' ? err.message : String(error),
      },
    };
    self.postMessage(reply);
  }
}

self.onmessage = ({ data }) => {
  if (!data || typeof data !== 'object' || typeof data.id !== 'number') return;
  void handleRequest(data);
};
