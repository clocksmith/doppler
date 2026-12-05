import { getDevice } from '../../../../gpu/device.js';
import { BindGroupCache } from '../../../../gpu/bind-group-cache.js';
import { getBufferPool } from '../../../../memory/buffer-pool.js';

/** @typedef {import('./loop-session.js').LoopConvBufferKind} LoopConvBufferKind */
/** @typedef {import('./loop-session.js').LoopConvSnapshot} LoopConvSnapshot */
/** @typedef {import('./loop-session.js').LoopConvShadow} LoopConvShadow */
/** @typedef {import('./loop-session.js').LoopSlotSessionConfig} LoopSlotSessionConfig */

/** @type {readonly LoopConvBufferKind[]} */
export const LOOP_CONV_BUFFER_KINDS = Object.freeze(/** @type {const} */ ([
  'kConv',
  'vConv',
  'postAttnConv',
  'postMlpConv',
]));

/** @param {unknown} value @param {string} label */
function assertPositiveSafeInt(value, label) {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`LoopSlotSession requires a positive safe integer ${label}; got ${String(value)}.`);
  }
}

export class LoopSlotSession {
  /** @param {LoopSlotSessionConfig} config */
  constructor(config) {
    if (!config || typeof config !== 'object') {
      throw new Error('LoopSlotSession requires a config object.');
    }
    const {
      stateSlotCount,
      hiddenSize,
      kvWidth,
      convKernelSize,
    } = config;
    assertPositiveSafeInt(stateSlotCount, 'stateSlotCount');
    assertPositiveSafeInt(hiddenSize, 'hiddenSize');
    assertPositiveSafeInt(kvWidth, 'kvWidth');
    assertPositiveSafeInt(convKernelSize, 'convKernelSize');
    if (convKernelSize < 2) {
      throw new Error(`LoopSlotSession requires convKernelSize >= 2; got ${convKernelSize}.`);
    }

    const device = getDevice();
    if (!device) {
      throw new Error('LoopSlotSession requires an initialized GPU device.');
    }

    this.device = device;
    this.stateSlotCount = stateSlotCount;
    this.hiddenSize = hiddenSize;
    this.kvWidth = kvWidth;
    this.convKernelSize = convKernelSize;
    this.historyLen = convKernelSize - 1;
    this.slotSeqLens = new Int32Array(stateSlotCount);
    this.destroyed = false;
    /** @type {BindGroupCache | null} */
    this.decodeBindGroupCache = null;
    /** @type {GPUBuffer[]} */
    this.decodeBufferReserve = [];
    /** @type {Record<LoopConvBufferKind, GPUBuffer> | null} */
    this.shadowBuffers = null;

    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const kvSlotFloats = this.historyLen * this.kvWidth;
    const hiddenSlotFloats = this.historyLen * this.hiddenSize;

    this.strides = Object.freeze({
      kConv: kvSlotFloats,
      vConv: kvSlotFloats,
      postAttnConv: hiddenSlotFloats,
      postMlpConv: hiddenSlotFloats,
    });
    this.widths = Object.freeze({
      kConv: this.kvWidth,
      vConv: this.kvWidth,
      postAttnConv: this.hiddenSize,
      postMlpConv: this.hiddenSize,
    });

    const kvBytes = this.stateSlotCount * kvSlotFloats * 4;
    const hiddenBytes = this.stateSlotCount * hiddenSlotFloats * 4;
    /** @type {Record<LoopConvBufferKind, GPUBuffer | null>} */
    this.buffers = {
      kConv: null,
      vConv: null,
      postAttnConv: null,
      postMlpConv: null,
    };

    try {
      this.buffers.kConv = device.createBuffer({
        label: 'loop_packed_k_conv_history',
        size: kvBytes,
        usage,
      });
      this.buffers.vConv = device.createBuffer({
        label: 'loop_packed_v_conv_history',
        size: kvBytes,
        usage,
      });
      this.buffers.postAttnConv = device.createBuffer({
        label: 'loop_packed_post_attn_conv_history',
        size: hiddenBytes,
        usage,
      });
      this.buffers.postMlpConv = device.createBuffer({
        label: 'loop_packed_post_mlp_conv_history',
        size: hiddenBytes,
        usage,
      });
    } catch (error) {
      this.destroy();
      throw error;
    }

    this.memoryBytes = kvBytes * 2 + hiddenBytes * 2;
    try {
      this.reset();
    } catch (error) {
      // No caller holds this session yet, so nothing else can free its buffers.
      this.destroy();
      throw error;
    }
  }

  assertAlive() {
    if (this.destroyed) {
      throw new Error('LoopSlotSession has been destroyed.');
    }
  }

  /** @param {number} stateSlotId */
  assertSlotId(stateSlotId) {
    if (!Number.isInteger(stateSlotId) || stateSlotId < 0 || stateSlotId >= this.stateSlotCount) {
      throw new Error(`LoopSlotSession stateSlotId out of range: ${stateSlotId}`);
    }
  }

  /** @param {LoopConvBufferKind} kind @returns {GPUBuffer} */
  getBuffer(kind) {
    this.assertAlive();
    const buf = this.buffers[kind];
    if (!buf) {
      throw new Error(`LoopSlotSession unknown conv buffer kind "${String(kind)}".`);
    }
    return buf;
  }

  /** @param {LoopConvBufferKind} kind @param {number} stateSlotId @returns {number} */
  getSlotOffsetFloats(kind, stateSlotId) {
    this.assertSlotId(stateSlotId);
    const stride = this.strides[kind];
    if (stride === undefined) {
      throw new Error(`LoopSlotSession unknown conv buffer kind "${String(kind)}".`);
    }
    return stateSlotId * stride;
  }

  reset() {
    this.assertAlive();
    const encoder = this.device.createCommandEncoder({ label: 'loop_conv_history_reset' });
    for (const kind of LOOP_CONV_BUFFER_KINDS) {
      const buf = this.buffers[kind];
      if (buf) {
        encoder.clearBuffer(buf, 0, buf.size);
      }
    }
    this.device.queue.submit([encoder.finish()]);
    this.slotSeqLens.fill(0);
  }

  /** @returns {Promise<LoopConvSnapshot>} */
  async snapshot() {
    this.assertAlive();
    const usage = GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    /** @type {Partial<Record<LoopConvBufferKind, GPUBuffer>>} */
    const copies = {};
    const encoder = this.device.createCommandEncoder({ label: 'loop_conv_history_snapshot' });
    try {
      for (const kind of LOOP_CONV_BUFFER_KINDS) {
        const src = this.buffers[kind];
        if (!src) throw new Error(`LoopSlotSession missing buffer "${kind}" during snapshot.`);
        const copy = this.device.createBuffer({
          label: `loop_conv_snap_${kind}`,
          size: src.size,
          usage,
        });
        copies[kind] = copy;
        encoder.copyBufferToBuffer(src, 0, copy, 0, src.size);
      }
      this.device.queue.submit([encoder.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      return {
        buffers: /** @type {Record<LoopConvBufferKind, GPUBuffer>} */ (copies),
        slotSeqLens: new Int32Array(this.slotSeqLens),
      };
    } catch (error) {
      this.releaseSnapshot({
        buffers: /** @type {Record<LoopConvBufferKind, GPUBuffer>} */ (copies),
        slotSeqLens: new Int32Array(0),
      });
      throw error;
    }
  }

  /** @param {LoopConvSnapshot} snapshot */
  async restore(snapshot) {
    this.assertAlive();
    if (!snapshot || !snapshot.buffers) {
      throw new Error('LoopSlotSession restore requires a valid snapshot.');
    }
    const encoder = this.device.createCommandEncoder({ label: 'loop_conv_history_restore' });
    for (const kind of LOOP_CONV_BUFFER_KINDS) {
      const target = this.buffers[kind];
      const saved = snapshot.buffers[kind];
      if (!target || !saved || saved.size !== target.size) {
        throw new Error(`LoopSlotSession restore buffer mismatch for "${kind}".`);
      }
      encoder.copyBufferToBuffer(saved, 0, target, 0, target.size);
    }
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    this.slotSeqLens.set(snapshot.slotSeqLens);
  }

  /** @param {LoopConvSnapshot | null | undefined} snapshot */
  releaseSnapshot(snapshot) {
    if (!snapshot || !snapshot.buffers) return;
    for (const kind of LOOP_CONV_BUFFER_KINDS) {
      try {
        snapshot.buffers[kind]?.destroy?.();
      } catch {
        // Ignore already-destroyed snapshot buffers.
      }
    }
    snapshot.buffers = null;
  }

  // Rollback copy for one sequence transaction, kept in buffers the session owns so a step
  // allocates nothing. Records into `encoder`; the caller submits it ahead of the step's
  // writes, so queue order makes the copy see the pre-step state without a wait.
  /** @param {GPUCommandEncoder} encoder @returns {LoopConvShadow} */
  captureShadow(encoder) {
    this.assertAlive();
    if (!this.shadowBuffers) {
      /** @type {Partial<Record<LoopConvBufferKind, GPUBuffer>>} */
      const created = {};
      try {
        for (const kind of LOOP_CONV_BUFFER_KINDS) {
          const src = /** @type {GPUBuffer} */ (this.buffers[kind]);
          created[kind] = this.device.createBuffer({
            label: `loop_conv_shadow_${kind}`,
            size: src.size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
          });
        }
      } catch (error) {
        for (const buffer of Object.values(created)) buffer?.destroy?.();
        throw error;
      }
      this.shadowBuffers = /** @type {Record<LoopConvBufferKind, GPUBuffer>} */ (created);
    }
    let bytes = 0;
    for (const kind of LOOP_CONV_BUFFER_KINDS) {
      const src = /** @type {GPUBuffer} */ (this.buffers[kind]);
      encoder.copyBufferToBuffer(src, 0, this.shadowBuffers[kind], 0, src.size);
      bytes += src.size;
    }
    return { slotSeqLens: new Int32Array(this.slotSeqLens), bytes };
  }

  /** @param {GPUCommandEncoder} encoder @param {LoopConvShadow} shadow */
  recordShadowRestore(encoder, shadow) {
    this.assertAlive();
    if (!this.shadowBuffers || !shadow) {
      throw new Error('LoopSlotSession restore requires a captured shadow.');
    }
    for (const kind of LOOP_CONV_BUFFER_KINDS) {
      const target = /** @type {GPUBuffer} */ (this.buffers[kind]);
      encoder.copyBufferToBuffer(this.shadowBuffers[kind], 0, target, 0, target.size);
    }
  }

  /** @param {LoopConvShadow} shadow */
  restoreShadowMetadata(shadow) {
    this.slotSeqLens.set(shadow.slotSeqLens);
  }

  getMemoryBytes() {
    if (this.destroyed) return 0;
    return this.memoryBytes * (this.shadowBuffers ? 2 : 1);
  }

  // Bind groups recorded by earlier decode steps of this session, reused when a step repeats them.
  getDecodeBindGroupCache() {
    this.assertAlive();
    if (!this.decodeBindGroupCache) {
      this.decodeBindGroupCache = new BindGroupCache();
    }
    return this.decodeBindGroupCache;
  }

  // Buffers the last decode step acquired and released, in acquisition order. The session keeps
  // them between steps so the next step records over the same buffers.
  /** @returns {GPUBuffer[]} */
  takeDecodeBufferReserve() {
    const reserve = this.decodeBufferReserve;
    this.decodeBufferReserve = [];
    return reserve;
  }

  /** @param {GPUBuffer[]} buffers */
  setDecodeBufferReserve(buffers) {
    this.decodeBufferReserve = buffers;
  }

  releaseDecodeReuse() {
    this.decodeBindGroupCache?.clear();
    this.decodeBindGroupCache = null;
    const reserve = this.takeDecodeBufferReserve();
    if (reserve.length === 0) return;
    try {
      getBufferPool(this.device).releaseOrderedReuse(reserve);
    } catch {
      // The pool or its device is already gone; the pool's teardown reclaimed the reserve.
    }
  }

  destroy() {
    this.destroyed = true;
    this.releaseDecodeReuse();
    for (const kind of LOOP_CONV_BUFFER_KINDS) {
      for (const owner of [this.buffers, this.shadowBuffers]) {
        if (!owner) continue;
        try {
          owner[kind]?.destroy?.();
        } catch {
          // Ignore already-destroyed buffers.
        }
        owner[kind] = null;
      }
    }
    this.shadowBuffers = null;
  }
}

/** @type {typeof import('./loop-session.js').createLoopSlotSession} */
export function createLoopSlotSession(modelConfig) {
  if (!modelConfig) {
    return null;
  }
  const schedule = modelConfig.executionSchedule ?? null;
  if (!schedule || schedule.kind !== 'fixed-loop' || typeof schedule.stateSlotCount !== 'number') {
    return null;
  }
  const loopArch = modelConfig.loopArchitecture ?? null;
  const convKernelSize = Number(loopArch?.sconvKernelSize ?? 4);
  const kvWidth = modelConfig.numKVHeads * modelConfig.headDim;
  return new LoopSlotSession({
    stateSlotCount: schedule.stateSlotCount,
    hiddenSize: modelConfig.hiddenSize,
    kvWidth,
    convKernelSize,
  });
}
