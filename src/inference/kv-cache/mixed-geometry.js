import { getDevice } from '../../gpu/device.js';
import { recordKVCacheWriteF32ToF16 } from '../../gpu/kernels/kv-cache-write.js';
import { isSlidingLayerType } from '../../config/schema/execution/execution-schedule.schema.js';

function buildLayerSpecs(config, bytesPerElem) {
  const layerTypes = Array.isArray(config.layerTypes) ? config.layerTypes : null;
  if (!layerTypes || layerTypes.length !== config.numLayers) {
    throw new Error(
      'MixedGeometryKVCache requires explicit layerTypes for every layer so per-layer KV geometry stays manifest-owned.'
    );
  }
  const slidingLayerLayout = config.slidingLayerLayout;
  if (slidingLayerLayout !== 'ring' && slidingLayerLayout !== 'contiguous') {
    throw new Error(
      'MixedGeometryKVCache requires slidingLayerLayout to be "ring" or "contiguous".'
    );
  }

  const baseHeadDim = Number(config.headDim);
  const globalHeadDim = Number.isFinite(config.globalHeadDim) && config.globalHeadDim > 0
    ? Math.trunc(config.globalHeadDim)
    : baseHeadDim;
  const numHeads = Number(config.numHeads);
  const globalNumHeads = Number.isFinite(config.globalNumHeads) && config.globalNumHeads > 0
    ? Math.trunc(config.globalNumHeads)
    : numHeads;
  const maxSeqLen = Number(config.maxSeqLen);
  const slidingWindow = Number.isFinite(config.slidingWindow) && config.slidingWindow > 0
    ? Math.min(Math.trunc(config.slidingWindow), maxSeqLen)
    : null;

  if (!Number.isFinite(baseHeadDim) || baseHeadDim <= 0) {
    throw new Error('MixedGeometryKVCache requires a positive headDim.');
  }
  if (!Number.isFinite(numHeads) || numHeads <= 0) {
    throw new Error('MixedGeometryKVCache requires a positive numHeads.');
  }
  if (!Number.isFinite(maxSeqLen) || maxSeqLen <= 0) {
    throw new Error('MixedGeometryKVCache requires a positive maxSeqLen.');
  }

  return layerTypes.map((layerType, layerIdx) => {
    const isSliding = isSlidingLayerType(layerType);
    const headDim = isSliding ? baseHeadDim : globalHeadDim;
    const layout = isSliding && slidingWindow != null && slidingLayerLayout === 'ring'
      ? 'ring'
      : 'contiguous';
    const capacityTokens = layout === 'ring'
      ? slidingWindow
      : maxSeqLen;
    const layerNumHeads = isSliding ? numHeads : globalNumHeads;
    const kvSize = layerNumHeads * headDim;
    const bytesPerToken = kvSize * bytesPerElem;
    return {
      layerIdx,
      layerType,
      layout,
      headDim,
      numHeads: layerNumHeads,
      kvSize,
      capacityTokens,
      bytesPerToken,
      capacityBytes: capacityTokens * bytesPerToken,
    };
  });
}

function createLayerBuffers(device, spec, kvDtype) {
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const keysGPU = device.createBuffer({
    label: `mixed_kv_keys_layer_${spec.layerIdx}`,
    size: spec.capacityBytes,
    usage,
  });
  let valuesGPU;
  try {
    valuesGPU = device.createBuffer({
      label: `mixed_kv_values_layer_${spec.layerIdx}`,
      size: spec.capacityBytes,
      usage,
    });
  } catch (error) {
    // The caller only cleans up slots it has received; this pair is not one yet.
    destroyLayerBuffers({ keysGPU });
    throw error;
  }
  return {
    keysGPU,
    valuesGPU,
    seqLen: 0,
    kvDtype,
  };
}

function destroyLayerBuffers(layer) {
  try {
    layer?.keysGPU?.destroy?.();
  } catch {
    // Ignore already-destroyed buffers during rollback.
  }
  try {
    layer?.valuesGPU?.destroy?.();
  } catch {
    // Ignore already-destroyed buffers during rollback.
  }
}

export class MixedGeometryKVCache {
  constructor(config) {
    if (!config || typeof config !== 'object') {
      throw new Error('MixedGeometryKVCache requires a config object.');
    }
    if (config.useGPU !== true) {
      throw new Error(
        'MixedGeometryKVCache requires GPU execution. ' +
        'Mixed-head-dim incremental decode is not supported on CPU.'
      );
    }
    if (!Number.isFinite(config.pageSize) || config.pageSize <= 0) {
      throw new Error('MixedGeometryKVCache requires a positive pageSize.');
    }
    if (config.kvDtype !== 'f16' && config.kvDtype !== 'f32') {
      throw new Error('MixedGeometryKVCache requires kvDtype to be "f16" or "f32".');
    }

    const device = getDevice();
    if (!device) {
      throw new Error('MixedGeometryKVCache requires an initialized GPU device.');
    }

    this.numLayers = Math.trunc(config.numLayers);
    this.numHeads = Math.trunc(config.numHeads);
    this.globalNumHeads = Number.isFinite(config.globalNumHeads) && config.globalNumHeads > 0
      ? Math.trunc(config.globalNumHeads)
      : this.numHeads;
    this.headDim = Math.max(
      Math.trunc(config.headDim),
      Number.isFinite(config.globalHeadDim) ? Math.trunc(config.globalHeadDim) : Math.trunc(config.headDim)
    );
    this.maxSeqLen = Math.trunc(config.maxSeqLen);
    this.useGPU = true;
    this.layout = 'contiguous';
    this.pageSize = Math.trunc(config.pageSize);
    this.kvDtype = config.kvDtype;
    this.bytesPerElem = this.kvDtype === 'f16' ? 2 : 4;
    this.kvSize = this.numHeads * this.headDim;
    this.windowSize = Number.isFinite(config.slidingWindow) && config.slidingWindow > 0
      ? Math.min(Math.trunc(config.slidingWindow), this.maxSeqLen)
      : undefined;
    this.currentSeqLen = 0;
    this.totalTokensSeen = 0;
    this.memoryUsage = 0;
    this._journalBuffer = null;
    this._journalWindow = null;
    this.gpuContext = { device };
    this._config = {
      ...config,
      numLayers: this.numLayers,
      numHeads: this.numHeads,
      globalNumHeads: this.globalNumHeads,
      headDim: Math.trunc(config.headDim),
      globalHeadDim: Number.isFinite(config.globalHeadDim) ? Math.trunc(config.globalHeadDim) : null,
      maxSeqLen: this.maxSeqLen,
      pageSize: this.pageSize,
      slidingLayerLayout: config.slidingLayerLayout,
    };
    this.layerSpecs = buildLayerSpecs(this._config, this.bytesPerElem);
    this.layers = new Array(this.numLayers);

    try {
      for (let layerIdx = 0; layerIdx < this.numLayers; layerIdx++) {
        const spec = this.layerSpecs[layerIdx];
        this.layers[layerIdx] = createLayerBuffers(device, spec, this.kvDtype);
        this.memoryUsage += spec.capacityBytes * 2;
      }
    } catch (error) {
      for (const layer of this.layers) {
        destroyLayerBuffers(layer);
      }
      throw error;
    }
  }

  _assertLayerIndex(layerIdx) {
    if (!Number.isInteger(layerIdx) || layerIdx < 0 || layerIdx >= this.numLayers) {
      throw new Error(`MixedGeometryKVCache layer index out of range: ${layerIdx}`);
    }
  }

  _assertStartPos(startPos) {
    if (!Number.isInteger(startPos) || startPos < 0) {
      throw new Error('MixedGeometryKVCache startPos must be a non-negative integer.');
    }
  }

  _assertTokenCount(numTokens, label) {
    if (!Number.isInteger(numTokens) || numTokens < 0) {
      throw new Error(`${label} requires a non-negative integer token count.`);
    }
  }

  _recordContiguousCopy(encoder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens) {
    const endPos = startPos + numTokens;
    if (endPos > spec.capacityTokens) {
      throw new Error(
        `MixedGeometryKVCache overflow at layer ${spec.layerIdx}: ${endPos} > ${spec.capacityTokens}.`
      );
    }
    const byteOffset = startPos * spec.bytesPerToken;
    const byteSize = numTokens * spec.bytesPerToken;
    if (byteSize > keysBuffer.size || byteSize > valuesBuffer.size) {
      throw new Error('MixedGeometryKVCache contiguous copy buffer is smaller than the requested write.');
    }
    encoder.copyBufferToBuffer(keysBuffer, 0, layer.keysGPU, byteOffset, byteSize);
    encoder.copyBufferToBuffer(valuesBuffer, 0, layer.valuesGPU, byteOffset, byteSize);
  }

  async _recordContiguousF32ToF16(recorder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens) {
    const endPos = startPos + numTokens;
    if (endPos > spec.capacityTokens) {
      throw new Error(
        `MixedGeometryKVCache overflow at layer ${spec.layerIdx}: ${endPos} > ${spec.capacityTokens}.`
      );
    }
    await recordKVCacheWriteF32ToF16(
      recorder,
      keysBuffer,
      valuesBuffer,
      layer.keysGPU,
      layer.valuesGPU,
      {
        srcOffset: 0,
        dstOffset: startPos * spec.kvSize,
        elementCount: numTokens * spec.kvSize,
      }
    );
  }

  _recordRingCopy(encoder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens) {
    const windowSize = spec.capacityTokens;
    const bytesPerToken = spec.bytesPerToken;
    const fullStart = startPos;
    const fullTokens = numTokens;
    let srcByteOffset = 0;

    if (numTokens > windowSize) {
      const dropTokens = numTokens - windowSize;
      startPos += dropTokens;
      numTokens = windowSize;
      srcByteOffset = dropTokens * bytesPerToken;
    }

    const bytesNeeded = srcByteOffset + (numTokens * bytesPerToken);
    if (bytesNeeded > keysBuffer.size || bytesNeeded > valuesBuffer.size) {
      throw new Error('MixedGeometryKVCache ring copy buffer is smaller than the requested write.');
    }

    const writePos = startPos % windowSize;
    const firstChunkTokens = Math.min(numTokens, windowSize - writePos);
    const firstChunkBytes = firstChunkTokens * bytesPerToken;
    const secondChunkTokens = numTokens - firstChunkTokens;
    const secondChunkBytes = secondChunkTokens * bytesPerToken;
    const destByteOffset1 = writePos * bytesPerToken;

    encoder.copyBufferToBuffer(keysBuffer, srcByteOffset, layer.keysGPU, destByteOffset1, firstChunkBytes);
    encoder.copyBufferToBuffer(valuesBuffer, srcByteOffset, layer.valuesGPU, destByteOffset1, firstChunkBytes);

    if (secondChunkTokens > 0) {
      const srcByteOffset2 = srcByteOffset + firstChunkBytes;
      encoder.copyBufferToBuffer(keysBuffer, srcByteOffset2, layer.keysGPU, 0, secondChunkBytes);
      encoder.copyBufferToBuffer(valuesBuffer, srcByteOffset2, layer.valuesGPU, 0, secondChunkBytes);
    }

    const seen = Math.max(this.totalTokensSeen, fullStart + fullTokens);
    layer.seqLen = Math.min(windowSize, Math.max(layer.seqLen, seen));
  }

  async _recordRingF32ToF16(recorder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens) {
    const windowSize = spec.capacityTokens;
    const fullStart = startPos;
    const fullTokens = numTokens;
    let srcElementOffset = 0;

    if (numTokens > windowSize) {
      const dropTokens = numTokens - windowSize;
      startPos += dropTokens;
      numTokens = windowSize;
      srcElementOffset = dropTokens * spec.kvSize;
    }

    const sourceBytesNeeded = (srcElementOffset + (numTokens * spec.kvSize)) * 4;
    if (sourceBytesNeeded > keysBuffer.size || sourceBytesNeeded > valuesBuffer.size) {
      throw new Error('MixedGeometryKVCache ring f32-to-f16 write buffer is smaller than the requested write.');
    }

    const writePos = startPos % windowSize;
    const firstChunkTokens = Math.min(numTokens, windowSize - writePos);
    const secondChunkTokens = numTokens - firstChunkTokens;

    await recordKVCacheWriteF32ToF16(
      recorder,
      keysBuffer,
      valuesBuffer,
      layer.keysGPU,
      layer.valuesGPU,
      {
        srcOffset: srcElementOffset,
        dstOffset: writePos * spec.kvSize,
        elementCount: firstChunkTokens * spec.kvSize,
      }
    );

    if (secondChunkTokens > 0) {
      await recordKVCacheWriteF32ToF16(
        recorder,
        keysBuffer,
        valuesBuffer,
        layer.keysGPU,
        layer.valuesGPU,
        {
          srcOffset: srcElementOffset + (firstChunkTokens * spec.kvSize),
          dstOffset: 0,
          elementCount: secondChunkTokens * spec.kvSize,
        }
      );
    }

    const seen = Math.max(this.totalTokensSeen, fullStart + fullTokens);
    layer.seqLen = Math.min(windowSize, Math.max(layer.seqLen, seen));
  }

  _updateMetadata(layer, spec, startPos, numTokens) {
    if (spec.layout !== 'ring') {
      layer.seqLen = Math.max(layer.seqLen, Math.min(startPos + numTokens, spec.capacityTokens));
    }
    this.totalTokensSeen = Math.max(this.totalTokensSeen, startPos + numTokens);
    this.currentSeqLen = Math.max(this.currentSeqLen, startPos + numTokens);
  }

  update() {
    throw new Error(
      'MixedGeometryKVCache requires GPU-buffer updateFromGPU()/recordUpdateFromGPU() writes. ' +
      'CPU shadow copies are intentionally unsupported.'
    );
  }

  updateFromGPU(layerIdx, keysBuffer, valuesBuffer, startPos, numTokens) {
    this._assertLayerIndex(layerIdx);
    this._assertStartPos(startPos);
    this._assertTokenCount(numTokens, 'MixedGeometryKVCache updateFromGPU');
    this._assertJournaled(startPos, numTokens);
    if (numTokens === 0) {
      return;
    }

    const device = getDevice();
    if (!device) {
      throw new Error('MixedGeometryKVCache updateFromGPU requires an initialized GPU device.');
    }

    const spec = this.layerSpecs[layerIdx];
    const layer = this.layers[layerIdx];
    const encoder = device.createCommandEncoder({ label: `mixed_kv_update_${layerIdx}` });
    if (spec.layout === 'ring') {
      this._recordRingCopy(encoder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens);
    } else {
      this._recordContiguousCopy(encoder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens);
    }
    device.queue.submit([encoder.finish()]);
    this._updateMetadata(layer, spec, startPos, numTokens);
  }

  recordUpdateFromGPU(recorder, layerIdx, keysBuffer, valuesBuffer, startPos, numTokens) {
    this._assertLayerIndex(layerIdx);
    this._assertStartPos(startPos);
    this._assertTokenCount(numTokens, 'MixedGeometryKVCache recordUpdateFromGPU');
    this._assertJournaled(startPos, numTokens);
    if (numTokens === 0) {
      return;
    }

    const spec = this.layerSpecs[layerIdx];
    const layer = this.layers[layerIdx];
    const encoder = recorder.getEncoder();
    if (spec.layout === 'ring') {
      this._recordRingCopy(encoder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens);
    } else {
      this._recordContiguousCopy(encoder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens);
    }
    this._updateMetadata(layer, spec, startPos, numTokens);
  }

  async recordUpdateF32ToF16FromGPU(recorder, layerIdx, keysBuffer, valuesBuffer, startPos, numTokens) {
    this._assertLayerIndex(layerIdx);
    this._assertStartPos(startPos);
    if (this.kvDtype !== 'f16') {
      throw new Error('MixedGeometryKVCache recordUpdateF32ToF16FromGPU requires an f16 KV cache.');
    }
    this._assertTokenCount(numTokens, 'MixedGeometryKVCache recordUpdateF32ToF16FromGPU');
    this._assertJournaled(startPos, numTokens);
    if (numTokens === 0) {
      return;
    }

    const spec = this.layerSpecs[layerIdx];
    const layer = this.layers[layerIdx];
    if (spec.layout === 'ring') {
      await this._recordRingF32ToF16(recorder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens);
    } else {
      await this._recordContiguousF32ToF16(recorder, layer, spec, keysBuffer, valuesBuffer, startPos, numTokens);
    }
    this._updateMetadata(layer, spec, startPos, numTokens);
  }

  get() {
    throw new Error('MixedGeometryKVCache CPU get() is not implemented.');
  }

  getKeyCache(layerIdx) {
    this._assertLayerIndex(layerIdx);
    return this.layers[layerIdx]?.keysGPU ?? null;
  }

  getValueCache(layerIdx) {
    this._assertLayerIndex(layerIdx);
    return this.layers[layerIdx]?.valuesGPU ?? null;
  }

  getGPUBuffers(layerIdx) {
    this._assertLayerIndex(layerIdx);
    const layer = this.layers[layerIdx];
    if (!layer?.keysGPU || !layer?.valuesGPU) {
      return null;
    }
    const spec = this.layerSpecs[layerIdx];
    return {
      layout: spec.layout,
      keysGPU: layer.keysGPU,
      valuesGPU: layer.valuesGPU,
      seqLen: layer.seqLen,
      capacityTokens: spec.capacityTokens,
      headDim: spec.headDim,
      numHeads: spec.numHeads,
    };
  }

  getSlotGeometrySummary() {
    let ringSlots = 0;
    let contiguousSlots = 0;
    let ringCapacityBytes = 0;
    let contiguousCapacityBytes = 0;
    for (const spec of this.layerSpecs) {
      const slotBytes = spec.capacityBytes * 2;
      if (spec.layout === 'ring') {
        ringSlots += 1;
        ringCapacityBytes += slotBytes;
      } else {
        contiguousSlots += 1;
        contiguousCapacityBytes += slotBytes;
      }
    }
    return {
      totalSlots: this.layerSpecs.length,
      ringSlots,
      contiguousSlots,
      ringCapacityBytes,
      contiguousCapacityBytes,
      totalBytes: ringCapacityBytes + contiguousCapacityBytes,
    };
  }

  async captureRingSnapshot() {
    const device = getDevice();
    if (!device) {
      throw new Error('MixedGeometryKVCache captureRingSnapshot requires an initialized GPU device.');
    }
    const ringEntries = [];
    const encoder = device.createCommandEncoder({ label: 'mixed_kv_ring_snapshot' });
    const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    try {
      for (let slotId = 0; slotId < this.numLayers; slotId += 1) {
        const spec = this.layerSpecs[slotId];
        if (spec.layout !== 'ring') continue;
        const layer = this.layers[slotId];
        // Register the entry before each allocation so the catch below
        // releases whatever this slot already holds.
        const entry = {
          slotId,
          keysGPU: null,
          valuesGPU: null,
          seqLen: layer.seqLen,
          capacityBytes: spec.capacityBytes,
        };
        ringEntries.push(entry);
        entry.keysGPU = device.createBuffer({
          label: `mixed_kv_ring_snap_k_${slotId}`,
          size: spec.capacityBytes,
          usage,
        });
        entry.valuesGPU = device.createBuffer({
          label: `mixed_kv_ring_snap_v_${slotId}`,
          size: spec.capacityBytes,
          usage,
        });
        encoder.copyBufferToBuffer(layer.keysGPU, 0, entry.keysGPU, 0, spec.capacityBytes);
        encoder.copyBufferToBuffer(layer.valuesGPU, 0, entry.valuesGPU, 0, spec.capacityBytes);
      }
      if (ringEntries.length > 0) {
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      return {
        currentSeqLen: this.currentSeqLen,
        totalTokensSeen: this.totalTokensSeen,
        slotSeqLens: this.layers.map((layer) => layer.seqLen),
        ringEntries,
      };
    } catch (error) {
      this.releaseRingSnapshot({ ringEntries });
      throw error;
    }
  }

  async restoreRingSnapshot(snapshot) {
    if (!snapshot || !Array.isArray(snapshot.ringEntries)) {
      throw new Error('MixedGeometryKVCache restoreRingSnapshot requires a valid snapshot.');
    }
    const device = getDevice();
    if (!device) {
      throw new Error('MixedGeometryKVCache restoreRingSnapshot requires an initialized GPU device.');
    }
    const encoder = device.createCommandEncoder({ label: 'mixed_kv_ring_restore' });
    for (const entry of snapshot.ringEntries) {
      const layer = this.layers[entry.slotId];
      const spec = this.layerSpecs[entry.slotId];
      if (!layer || !spec || spec.layout !== 'ring' || spec.capacityBytes !== entry.capacityBytes) {
        throw new Error(`MixedGeometryKVCache ring restore geometry mismatch at slot ${entry.slotId}.`);
      }
      encoder.copyBufferToBuffer(entry.keysGPU, 0, layer.keysGPU, 0, entry.capacityBytes);
      encoder.copyBufferToBuffer(entry.valuesGPU, 0, layer.valuesGPU, 0, entry.capacityBytes);
    }
    if (snapshot.ringEntries.length > 0) {
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    this.currentSeqLen = snapshot.currentSeqLen;
    this.totalTokensSeen = snapshot.totalTokensSeen;
    for (let slotId = 0; slotId < this.numLayers; slotId += 1) {
      this.layers[slotId].seqLen = snapshot.slotSeqLens[slotId];
    }
  }

  // Writes outside an open row journal's positions (see mixed-row-journal.js) are refused
  // before they are recorded, so rollback never meets a row it did not save.
  _assertJournaled(startPos, numTokens) {
    const window = this._journalWindow;
    if (window && (startPos < window.start || startPos + numTokens > window.end)) {
      throw new Error(
        `MixedGeometryKVCache write [${startPos}, ${startPos + numTokens}) is outside the row journal ` +
        `[${window.start}, ${window.end}); refusing a write rollback could not undo.`
      );
    }
  }

  releaseRingSnapshot(snapshot) {
    if (!snapshot || !Array.isArray(snapshot.ringEntries)) return;
    for (const entry of snapshot.ringEntries) {
      try { entry.keysGPU?.destroy?.(); } catch { /* already destroyed */ }
      try { entry.valuesGPU?.destroy?.(); } catch { /* already destroyed */ }
    }
    snapshot.ringEntries.length = 0;
  }

  hasGPUCache() {
    return this.layers[0]?.keysGPU != null && this.layers[0]?.valuesGPU != null;
  }

  clear() {
    this.currentSeqLen = 0;
    this.totalTokensSeen = 0;
    for (let layerIdx = 0; layerIdx < this.numLayers; layerIdx++) {
      this.layers[layerIdx].seqLen = 0;
    }
  }

  async copyFrom(source) {
    if (!(source instanceof MixedGeometryKVCache) || this.kvDtype !== source.kvDtype
      || this.maxSeqLen !== source.maxSeqLen || JSON.stringify(this.layerSpecs) !== JSON.stringify(source.layerSpecs)) {
      throw new Error('Mixed KV copy requires identical geometry.');
    }
    const device = getDevice();
    if (!device || this.gpuContext.device !== source.gpuContext.device || device !== this.gpuContext.device) {
      throw new Error('Mixed KV copy requires the same live device.');
    }
    const encoder = device.createCommandEncoder({ label: 'resident_mixed_kv_copy' });
    for (let i = 0; i < this.numLayers; i++) {
      for (const field of ['keysGPU', 'valuesGPU']) {
        const src = source.layers[i][field], dst = this.layers[i][field];
        if (!src || !dst || src.size !== dst.size || src === dst) throw new Error('Mixed KV copy ownership mismatch.');
        encoder.copyBufferToBuffer(src, 0, dst, 0, src.size);
      }
    }
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    this.currentSeqLen = source.currentSeqLen;
    this.totalTokensSeen = source.totalTokensSeen;
    for (let i = 0; i < this.numLayers; i++) this.layers[i].seqLen = source.layers[i].seqLen;
  }

  clone() {
    const cloned = new MixedGeometryKVCache(this._config);
    try {
      cloned.currentSeqLen = this.currentSeqLen;
      cloned.totalTokensSeen = this.totalTokensSeen;

      const device = getDevice();
      if (!device) {
        throw new Error('MixedGeometryKVCache clone requires an initialized GPU device.');
      }

      const encoder = device.createCommandEncoder({ label: 'mixed_kv_clone' });
      let hasCopies = false;
      for (let layerIdx = 0; layerIdx < this.numLayers; layerIdx++) {
        const spec = this.layerSpecs[layerIdx];
        const srcLayer = this.layers[layerIdx];
        const dstLayer = cloned.layers[layerIdx];
        dstLayer.seqLen = srcLayer.seqLen;
        const copyBytes = spec.layout === 'ring'
          ? spec.capacityBytes
          : srcLayer.seqLen * spec.bytesPerToken;
        if (copyBytes <= 0) {
          continue;
        }
        encoder.copyBufferToBuffer(srcLayer.keysGPU, 0, dstLayer.keysGPU, 0, copyBytes);
        encoder.copyBufferToBuffer(srcLayer.valuesGPU, 0, dstLayer.valuesGPU, 0, copyBytes);
        hasCopies = true;
      }

      if (hasCopies) {
        device.queue.submit([encoder.finish()]);
      }

      return cloned;
    } catch (error) {
      cloned.destroy();
      throw error;
    }
  }

  truncate(length) {
    if (!Number.isInteger(length) || length < 0) {
      throw new Error('MixedGeometryKVCache truncate length must be a non-negative integer.');
    }

    this.currentSeqLen = Math.min(length, this.maxSeqLen);
    this.totalTokensSeen = Math.min(this.totalTokensSeen, this.currentSeqLen);
    for (let layerIdx = 0; layerIdx < this.numLayers; layerIdx++) {
      const spec = this.layerSpecs[layerIdx];
      this.layers[layerIdx].seqLen = Math.min(this.currentSeqLen, spec.capacityTokens);
    }
  }

  getMemoryStats() {
    let used = 0;
    for (let layerIdx = 0; layerIdx < this.numLayers; layerIdx++) {
      const spec = this.layerSpecs[layerIdx];
      const layer = this.layers[layerIdx];
      used += Math.min(layer.seqLen, spec.capacityTokens) * spec.bytesPerToken * 2;
    }
    return {
      theoretical: this.memoryUsage,
      allocated: this.memoryUsage,
      used,
      efficiency: this.memoryUsage > 0 ? used / this.memoryUsage : 1,
      seqLen: this.currentSeqLen,
      maxSeqLen: this.maxSeqLen,
      layout: this.layout,
      kvDtype: this.kvDtype,
      counters: null,
    };
  }

  setGPUContext(gpuContext) {
    this.gpuContext = gpuContext ?? null;
  }

  async syncToCPU() {
    throw new Error(
      'MixedGeometryKVCache does not support syncToCPU(). ' +
      'Use layer readback helpers directly when debugging mixed-geometry KV state.'
    );
  }

  destroy() {
    for (const layer of this.layers) {
      destroyLayerBuffers(layer);
    }
    this._journalBuffer?.destroy();
    this._journalBuffer = null;
    this._journalWindow = null;
  }
}
