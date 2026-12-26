const UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024;

/** @type {typeof import('./chunked-upload.js').writeBufferInChunks} */
export function writeBufferInChunks(queue, buffer, bytes) {
  for (let offset = 0; offset < bytes.byteLength; offset += UPLOAD_CHUNK_BYTES) {
    const end = Math.min(offset + UPLOAD_CHUNK_BYTES, bytes.byteLength);
    queue.writeBuffer(buffer, offset, bytes, offset, end - offset);
  }
}
