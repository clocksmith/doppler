import { getDevice } from '../../gpu/device.js';

// Row journal: rollback state for one fixed-loop sequence transaction that writes positions
// [startPos, startPos + numTokens) of a MixedGeometryKVCache. Capture records, into the
// caller's encoder, copies of only the rows those writes can overwrite: the ring rows the
// positions map to, and full-cache rows that already hold valid entries. The caller submits
// the encoder ahead of the transaction's own work, so queue order keeps the copies before the
// writes and no wait is needed. The journal buffer belongs to the cache and is reused by the
// next transaction. Until endRowJournal, the cache refuses writes outside the declared positions.

const DEFAULT_RETAIN_BYTES = 64 * 1024 * 1024;

/** @type {typeof import('./mixed-row-journal.js').captureRowJournal} */
export function captureRowJournal(cache, encoder, startPos, numTokens) {
  if (!Number.isInteger(startPos) || startPos < 0) {
    throw new Error('Row journal requires a non-negative integer startPos.');
  }
  if (!Number.isInteger(numTokens) || numTokens <= 0) {
    throw new Error('Row journal requires a positive integer token count.');
  }
  if (cache._journalWindow) {
    throw new Error('MixedGeometryKVCache already has an open row journal.');
  }
  const device = getDevice();
  if (!device) {
    throw new Error('Row journal requires an initialized GPU device.');
  }
  /** @type {import('./mixed-row-journal.js').MixedKVRowJournal['ranges']} */
  const ranges = [];
  let bytesTotal = 0;
  for (let slotId = 0; slotId < cache.numLayers; slotId += 1) {
    const spec = cache.layerSpecs[slotId];
    /** @param {number} row @param {number} rows */
    const push = (row, rows) => {
      if (rows <= 0) return;
      const bytes = rows * spec.bytesPerToken;
      ranges.push({ slotId, byteOffset: row * spec.bytesPerToken, bytes, journalOffset: bytesTotal });
      bytesTotal += bytes * 2;
    };
    if (spec.layout === 'ring') {
      const windowSize = spec.capacityTokens;
      const written = Math.min(numTokens, windowSize);
      const firstRow = (startPos + numTokens - written) % windowSize;
      const firstRows = Math.min(written, windowSize - firstRow);
      push(firstRow, firstRows);
      push(0, written - firstRows);
    } else {
      push(startPos, Math.min(startPos + numTokens, cache.layers[slotId].seqLen) - startPos);
    }
  }
  if (bytesTotal > 0 && (!cache._journalBuffer || cache._journalBuffer.size < bytesTotal)) {
    cache._journalBuffer?.destroy();
    cache._journalBuffer = null;
    cache._journalBuffer = device.createBuffer({
      label: 'mixed_kv_row_journal',
      size: bytesTotal,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
  }
  for (const range of ranges) {
    const layer = cache.layers[range.slotId];
    const journal = /** @type {GPUBuffer} */ (cache._journalBuffer);
    encoder.copyBufferToBuffer(layer.keysGPU, range.byteOffset, journal, range.journalOffset, range.bytes);
    encoder.copyBufferToBuffer(layer.valuesGPU, range.byteOffset, journal, range.journalOffset + range.bytes, range.bytes);
  }
  cache._journalWindow = { start: startPos, end: startPos + numTokens };
  return {
    startPos,
    numTokens,
    ranges,
    bytes: bytesTotal,
    currentSeqLen: cache.currentSeqLen,
    totalTokensSeen: cache.totalTokensSeen,
    slotSeqLens: cache.layers.map((layer) => layer.seqLen),
  };
}

/** @type {typeof import('./mixed-row-journal.js').recordRowJournalRestore} */
export function recordRowJournalRestore(cache, encoder, journal) {
  if (!journal || !Array.isArray(journal.ranges)) {
    throw new Error('Row journal restore requires a valid journal.');
  }
  const buffer = cache._journalBuffer;
  if (journal.bytes > 0 && (!buffer || buffer.size < journal.bytes)) {
    throw new Error('Row journal buffer no longer holds the journal.');
  }
  for (const range of journal.ranges) {
    const layer = cache.layers[range.slotId];
    const source = /** @type {GPUBuffer} */ (buffer);
    encoder.copyBufferToBuffer(source, range.journalOffset, layer.keysGPU, range.byteOffset, range.bytes);
    encoder.copyBufferToBuffer(source, range.journalOffset + range.bytes, layer.valuesGPU, range.byteOffset, range.bytes);
  }
}

/** @type {typeof import('./mixed-row-journal.js').restoreRowJournalMetadata} */
export function restoreRowJournalMetadata(cache, journal) {
  cache.currentSeqLen = journal.currentSeqLen;
  cache.totalTokensSeen = journal.totalTokensSeen;
  for (let slotId = 0; slotId < cache.numLayers; slotId += 1) {
    cache.layers[slotId].seqLen = journal.slotSeqLens[slotId];
  }
}

// Closes the journal. The buffer stays for the next transaction unless it grew past
// `retainBytes` (a long prefill), so ordinary decode steps allocate nothing.
/** @type {typeof import('./mixed-row-journal.js').endRowJournal} */
export function endRowJournal(cache, retainBytes = DEFAULT_RETAIN_BYTES) {
  cache._journalWindow = null;
  if (cache._journalBuffer && cache._journalBuffer.size > retainBytes) {
    cache._journalBuffer.destroy();
    cache._journalBuffer = null;
  }
}

/** @type {typeof import('./mixed-row-journal.js').getRowJournalBufferBytes} */
export function getRowJournalBufferBytes(cache) {
  return cache._journalBuffer?.size ?? 0;
}
