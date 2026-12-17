import { getDevice } from "../../../../../gpu/device.js";
import { acquireBuffer, releaseBuffer } from "../../../../../memory/buffer-pool.js";
import { retireIdleBuffersUnderDeviceBudget } from "../../../../../memory/sequence-retirement.js";
import { createKVCache } from "../../init.js";
import { hasLinearAttentionLayers, restoreLinearAttentionRuntime, createLinearAttentionRuntime, resetLinearAttentionRuntime, resetLinearAttentionSequence } from "../../linear-attention/linear-attention.js";
import { isConvLayerType } from "../../execution/layer-input-execution.js";
import { resolveLayerPartition } from "../../execution/layer-partition-contract.js";
import { withHyperConnectionTransaction } from "../../hyper-connection/sequence-transaction.js";
import { KVCache } from "../../../../kv-cache/base.js";
import { MixedGeometryKVCache } from "../../../../kv-cache/mixed-geometry.js";
import { cloneLinearAttentionRuntimeOnGPU } from "../../linear-attention/state-clone.js";
import { resolvePromptInput } from "../request/prompt-input.js";

// Handles are local to one loaded pipeline. Applications own naming, admission,
// retention and eviction; this module owns complete decoder memory and settlement.
/** @type {WeakMap<import('./sequence-state.js').GenerationContext, import('./sequence-state.js').ContextEntry>} */
const records = new WeakMap();
/** @type {WeakMap<import('./sequence-state.js').ContextPipelineState, Set<import('./sequence-state.js').GenerationContext>>} */
const owners = new WeakMap();
/** @type {WeakMap<import('./sequence-state.js').ContextPipelineState, import('./sequence-state.js').ContextLease>} */
const leases = new WeakMap();

/** @param {Record<string, unknown> | undefined} convState */
function getConvStateBuffer(convState) {
  const candidate = convState?.convStateGPU;
  return candidate && typeof (/** @type {GPUBuffer} */ (candidate)).size === 'number'
    ? /** @type {GPUBuffer} */ (candidate)
    : null;
}

/** @param {import('./sequence-state.js').ContextPipelineState} state */
function resolveContextPartition(state) {
  if (!('modelPartition' in state) || !state.modelPartition) return null;
  if (!state.manifest) return undefined;
  try {
    return resolveLayerPartition(state.manifest, state.modelPartition);
  } catch {
    return undefined;
  }
}

/** @param {Map<number, GPUBuffer> | null | undefined} conv */
function releaseConvSnapshot(conv) {
  for (const buffer of conv?.values() || []) releaseBuffer(buffer);
}

/** @param {import('./sequence-state.js').HyperConnectionSnapshot | null | undefined} hyper */
function releaseHyperSnapshot(hyper) {
  if (!hyper) return;
  for (const saved of hyper.ple.values()) releaseBuffer(saved.conv);
  for (const saved of hyper.qsa.values()) {
    if (saved.rawKeys) releaseBuffer(saved.rawKeys);
    if (saved.blockKeys) releaseBuffer(saved.blockKeys);
  }
}

/** @param {import("../../state.js").PipelineState['convLayerStates']} convLayerStates */
async function snapshotConvOnGPU(convLayerStates) {
  if (!convLayerStates?.size) return null;
  const device = getDevice();
  if (!device) throw new Error('Generation checkpoint requires a live GPU device.');
  /** @type {Map<number, GPUBuffer>} */
  const snapshot = new Map();
  try {
    const encoder = device.createCommandEncoder({ label: 'generation_context_conv_snapshot' });
    for (const [index, convState] of convLayerStates) {
      const source = getConvStateBuffer(convState);
      if (!source) continue;
      const copy = acquireBuffer(source.size, undefined, `L${index}.conv_checkpoint`);
      snapshot.set(index, copy);
      encoder.copyBufferToBuffer(source, 0, copy, 0, source.size);
    }
    if (snapshot.size > 0) {
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    return snapshot;
  } catch (error) {
    releaseConvSnapshot(snapshot);
    throw error;
  }
}

/** @param {import("../../state.js").PipelineState['convLayerStates']} convLayerStates
 * @param {Map<number, GPUBuffer> | null | undefined} snapshot */
async function restoreConvOnGPU(convLayerStates, snapshot) {
  if (!convLayerStates?.size || !snapshot?.size) return;
  const device = getDevice();
  if (!device) throw new Error('Generation context restore requires a live GPU device.');
  const encoder = device.createCommandEncoder({ label: 'generation_context_conv_restore' });
  for (const [index, saved] of snapshot) {
    const target = getConvStateBuffer(convLayerStates.get(index));
    if (!target || saved.size < target.size) throw new Error(`Generation context conv state mismatch at layer ${index}.`);
    encoder.copyBufferToBuffer(saved, 0, target, 0, target.size);
  }
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
}

/** @param {import("../../state.js").PipelineState['hyperConnectionSession']} session */
async function snapshotHyperConnectionOnGPU(session) {
  if (!session) return null;
  const device = getDevice();
  if (!device) throw new Error('Generation checkpoint requires a live GPU device.');
  /** @type {import('./sequence-state.js').HyperConnectionSnapshot} */
  const snapshot = { ple: new Map(), qsa: new Map() };
  try {
    const encoder = device.createCommandEncoder({ label: 'generation_context_hyper_snapshot' });
    let copied = false;
    for (const [index, layer] of session.layers) {
      const conv = acquireBuffer(layer.conv.buffer.size, undefined, `L${index}.ple_context_conv`);
      snapshot.ple.set(index, { conv });
      encoder.copyBufferToBuffer(layer.conv.buffer, 0, conv, 0, conv.size);
      copied = true;
    }
    if (session.qsa) {
      const rowBytes = session.qsa.contract.headDim * 4;
      const compressRatio = session.qsa.contract.compressRatio;
      for (const [index, layer] of session.qsa.layers) {
        const rawBytes = layer.length * rowBytes;
        const blockBytes = Math.floor(layer.length / compressRatio) * rowBytes;
        const rawKeys = rawBytes > 0 ? acquireBuffer(rawBytes, undefined, `L${index}.qsa_context_raw`) : null;
        const blockKeys = blockBytes > 0 ? acquireBuffer(blockBytes, undefined, `L${index}.qsa_context_block`) : null;
        snapshot.qsa.set(index, { length: layer.length, rawKeys, blockKeys });
        if (rawKeys) {
          encoder.copyBufferToBuffer(layer.rawKeys, 0, rawKeys, 0, rawBytes);
          copied = true;
        }
        if (blockKeys) {
          encoder.copyBufferToBuffer(layer.blockKeys, 0, blockKeys, 0, blockBytes);
          copied = true;
        }
      }
    }
    if (copied) {
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    return snapshot;
  } catch (error) {
    releaseHyperSnapshot(snapshot);
    throw error;
  }
}

/** @param {import("../../state.js").PipelineState['hyperConnectionSession']} session
 * @param {import('./sequence-state.js').HyperConnectionSnapshot | null | undefined} snapshot
 * @param {readonly number[]} tokens */
async function restoreHyperConnectionOnGPU(session, snapshot, tokens) {
  if (!session || !snapshot) return;
  const device = getDevice();
  if (!device) throw new Error('Generation context restore requires a live GPU device.');
  const encoder = device.createCommandEncoder({ label: 'generation_context_hyper_restore' });
  let copied = false;
  for (const [index, saved] of snapshot.ple) {
    const layer = session.layers.get(index);
    const bytes = layer?.conv.buffer.size ?? 0;
    if (!layer || !bytes || saved.conv.size < bytes) {
      throw new Error(`Generation context PLE state mismatch at layer ${index}.`);
    }
    encoder.copyBufferToBuffer(saved.conv, 0, layer.conv.buffer, 0, bytes);
    layer.history.reset();
    if (tokens.length > 0) layer.history.append(tokens);
    copied = true;
  }
  if (session.qsa) {
    const rowBytes = session.qsa.contract.headDim * 4;
    const compressRatio = session.qsa.contract.compressRatio;
    for (const [index, saved] of snapshot.qsa) {
      const layer = session.qsa.layers.get(index);
      const rawBytes = saved.length * rowBytes;
      const blockBytes = Math.floor(saved.length / compressRatio) * rowBytes;
      if (!layer || saved.length > session.qsa.capacity || saved.length !== tokens.length) {
        throw new Error(`Generation context QSA state mismatch at layer ${index}.`);
      }
      if (rawBytes > 0) {
        if (!saved.rawKeys || saved.rawKeys.size < rawBytes || layer.rawKeys.size < rawBytes) {
          throw new Error(`Generation context QSA raw state mismatch at layer ${index}.`);
        }
        encoder.copyBufferToBuffer(saved.rawKeys, 0, layer.rawKeys, 0, rawBytes);
        copied = true;
      }
      if (blockBytes > 0) {
        if (!saved.blockKeys || saved.blockKeys.size < blockBytes || layer.blockKeys.size < blockBytes) {
          throw new Error(`Generation context QSA block state mismatch at layer ${index}.`);
        }
        encoder.copyBufferToBuffer(saved.blockKeys, 0, layer.blockKeys, 0, blockBytes);
        copied = true;
      }
      layer.length = saved.length;
      layer.reservedEnd = saved.length;
    }
    session.qsa.epoch += 1;
  }
  if (copied) {
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  }
}

/** @param {import("../../loop/loop-session.js").LoopConvSnapshot | null | undefined} loopConv */
function releaseLoopConvSnapshot(loopConv) {
  if (!loopConv?.buffers) return;
  for (const buf of Object.values(loopConv.buffers)) {
    try { buf?.destroy?.(); } catch { /* already destroyed */ }
  }
  loopConv.buffers = null;
}

/** @param {unknown} cache
 * @returns {cache is KVCache | MixedGeometryKVCache} */
function isSupportedContextKVCache(cache) {
  if (cache instanceof KVCache && cache.layout === 'contiguous') return true;
  if (cache instanceof MixedGeometryKVCache) return true;
  return false;
}

/** @type {import('./sequence-state.js').supportsGenerationContext} */
export function supportsGenerationContext(state) {
  if (state.useGPU !== true || !isSupportedContextKVCache(state.kvCache)) {
    return false;
  }
  if (state.loopSequenceCorrupted === true) {
    return false;
  }
  if (state.modelConfig?.executionSchedule?.kind === 'fixed-loop' && (!state.loopSession || state.loopSession.destroyed)) {
    return false;
  }
  if (state.modelConfig?.decodeStrategy === 'replay-prefill') {
    return false;
  }
  const partition = resolveContextPartition(state);
  if (partition === undefined) {
    return false;
  }
  if (state.modelConfig?.hyperConnections && !state.hyperConnectionSession) {
    return false;
  }
  const layerTypes = state.modelConfig?.layerTypes || [];
  const [start, end] = partition ? partition.layerRange : [0, layerTypes.length - 1];
  for (let i = start; i <= end && i < layerTypes.length; i++) {
    if (isConvLayerType(layerTypes[i]) && !getConvStateBuffer(state.convLayerStates?.get(i))) {
      return false;
    }
  }
  return true;
}

/** @param {import('./sequence-state.js').ContextEntry} entry */
function release(entry) {
  entry.cache?.destroy();
  resetLinearAttentionRuntime(entry.linear);
  releaseConvSnapshot(entry.conv);
  releaseHyperSnapshot(entry.hyper);
  releaseLoopConvSnapshot(entry.loopConv);
  entry.cache = null;
  entry.linear = null;
  entry.conv = null;
  entry.hyper = null;
  entry.loopConv = null;
  entry.tokens = [];
  entry.bytes = 0;
  entry.signature = null;
}

/** @param {NonNullable<import("../../state.js").PipelineState['kvCache']>} cache
 * @param {import("../../state.js").PipelineState['linearAttentionRuntime']} linear
 * @param {Map<number, GPUBuffer> | null} conv
 * @param {import('./sequence-state.js').HyperConnectionSnapshot | null} hyper
 * @param {number} tokenCount
 * @param {import("../../loop/loop-session.js").LoopConvSnapshot | null | undefined} [loopConv] */
function storageBytes(cache, linear, conv, hyper, tokenCount, loopConv = null) {
  let bytes = cache.getMemoryStats().allocated + tokenCount * 8;
  for (const layer of linear?.layers?.values() || []) {
    for (const value of Object.values(layer)) {
      if (ArrayBuffer.isView(value)) bytes += value.byteLength;
      else if (value && typeof value.size === 'number' && typeof value.destroy === 'function') bytes += value.size;
    }
  }
  for (const buffer of conv?.values() || []) bytes += buffer.size;
  for (const saved of hyper?.ple.values() || []) bytes += saved.conv.size;
  for (const saved of hyper?.qsa.values() || []) {
    bytes += (saved.rawKeys?.size ?? 0) + (saved.blockKeys?.size ?? 0);
  }
  for (const buffer of Object.values(loopConv?.buffers || {})) {
    if (buffer && typeof buffer.size === 'number') bytes += buffer.size;
  }
  return bytes;
}

/** @type {import('./sequence-state.js').estimateGenerationContextMinimumBytes} */
export function estimateGenerationContextMinimumBytes(state) {
  if (!state) return null;
  const kvAllocated = state.kvCache?.getMemoryStats?.()?.allocated;
  if (typeof kvAllocated !== 'number' || !Number.isSafeInteger(kvAllocated) || kvAllocated < 0) return null;
  let bytes = kvAllocated;
  if (state.linearAttentionRuntime?.layers?.size) {
    for (const layer of state.linearAttentionRuntime.layers.values()) {
      for (const value of Object.values(layer)) {
        if (ArrayBuffer.isView(value)) bytes += value.byteLength;
        else if (value && typeof value.size === 'number' && typeof value.destroy === 'function') bytes += value.size;
      }
    }
  } else {
    const mc = state.modelConfig;
    const layerTypes = mc?.layerTypes;
    if (mc && Array.isArray(layerTypes) && layerTypes.length > 0) {
      const partition = resolveContextPartition(/** @type {import('./sequence-state.js').ContextPipelineState} */ (state));
      const [start, end] = partition ? partition.layerRange : [0, layerTypes.length - 1];
      let linearCount = 0;
      for (let i = start; i <= end && i < layerTypes.length; i++) {
        if (layerTypes[i] === 'linear_attention') linearCount++;
      }
      if (linearCount > 0) {
        const numKHeads = Math.max(0, Math.trunc(Number(mc.linearNumKeyHeads) || 0));
        const numVHeads = Math.max(0, Math.trunc(Number(mc.linearNumValueHeads) || 0));
        const headKDim = Math.max(0, Math.trunc(Number(mc.linearKeyHeadDim) || 0));
        const headVDim = Math.max(0, Math.trunc(Number(mc.linearValueHeadDim) || 0));
        const convKernel = Math.max(1, Math.trunc(Number(mc.linearConvKernelDim) || 4));
        const components = mc.sessionSettings?.linearRecurrentStatePrecision === 'two-f32' ? 2 : 1;
        const convDim = numKHeads * headKDim * 2 + numVHeads * headVDim;
        const floatsPerLayer = numVHeads * headKDim * headVDim * components
          + convDim * Math.max(1, convKernel - 1) * components
          + convDim * convKernel + numVHeads * 2 + headVDim;
        bytes += linearCount * floatsPerLayer * 8;
      }
    }
  }
  for (const convState of state.convLayerStates?.values() || []) {
    const buf = getConvStateBuffer(convState);
    if (buf) bytes += buf.size;
  }
  for (const saved of state.hyperConnectionSession?.layers?.values() || []) {
    if (typeof saved?.conv?.buffer?.size === 'number') bytes += saved.conv.buffer.size;
  }
  if (state.loopSession && !state.loopSession.destroyed) {
    bytes += state.loopSession.getMemoryBytes();
  }
  return bytes;
}

/** @type {import('./sequence-state.js').createGenerationContext} */
export function createGenerationContext(state, { maxBytes }) {
  if (!supportsGenerationContext(state)) throw new Error('Complete generation context is unsupported for this decoder.');
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0) throw new Error('Generation context requires a positive maxBytes.');
  /** @type {import('./sequence-state.js').ContextEntry} */
  const entry = { owner: state, maxBytes, cache: null, linear: null, conv: null, hyper: null, loopConv: null, tokens: [], bytes: 0,
    signature: null, busy: false, closed: false, reusedTokens: 0, status: 'empty' };
  const handle = Object.freeze({
    getStats: () => Object.freeze({ allocatedBytes: entry.bytes, cachedTokens: entry.tokens.length,
      reusedTokens: entry.reusedTokens, status: entry.status }),
    close() {
      if (entry.busy) throw new Error('Generation context cannot close before execution settles.');
      release(entry);
      entry.closed = true;
      entry.status = 'closed';
      owners.get(state)?.delete(handle);
    },
  });
  records.set(handle, entry);
  if (!owners.has(state)) owners.set(state, new Set());
  owners.get(state)?.add(handle);
  return handle;
}

/** @type {import('./sequence-state.js').closeGenerationContexts} */
export function closeGenerationContexts(state) {
  const errors = [];
  for (const handle of [...(owners.get(state) || [])]) {
    try { handle.close(); } catch (error) { errors.push(error); }
  }
  if (errors.length === 1) throw errors[0];
  if (errors.length > 1) throw new AggregateError(errors, 'Generation context cleanup failed.', { cause: errors[0] });
}

/** @type {import('./sequence-state.js').beginGenerationContext} */
export function beginGenerationContext(state, context, options) {
  if (!context) return;
  const entry = records.get(context);
  if (!entry || entry.owner !== state || entry.closed || entry.busy) throw new Error('Invalid or busy generation context.');
  if (!state.kvCache || !state.modelConfig || !supportsGenerationContext(state)) throw new Error('Generation context decoder is unavailable.');
  for (const name of /** @type {const} */ (['embeddingOverrides', '__activationTrace', 'useSpeculative'])) {
    if (options[name]) throw new Error(`Generation context does not support ${name}.`);
  }
  const partition = resolveContextPartition(state);
  // Forward arithmetic and adapter identity must match. Sampling choices do not
  // change the representation of the already validated token prefix.
  const signature = JSON.stringify({ runtime: state.runtimeConfig, model: state.modelConfig,
    partition: state.modelPartition ?? null,
    plan: options.executionPlan, speculation: options.speculation, adapter: state.lora?.identity?.digest ?? null },
  (_key, value) => {
    // Resolved contracts can contain exact 64-bit integers. Encode them without
    // rounding; tag strings too so a literal string cannot alias an integer.
    // This signature is local cache state, not a serialized execution contract.
    if (typeof value === 'bigint') return `bigint:${value}`;
    if (typeof value === 'string') return `string:${value}`;
    return value;
  });
  if (entry.signature !== signature || (state.lora && !state.lora.identity?.digest && entry.adapter !== state.lora)) release(entry);
  entry.reusedTokens = 0;
  const estimated = estimateGenerationContextMinimumBytes(state) ?? NaN;
  if (!Number.isFinite(estimated) || estimated > entry.maxBytes) {
    release(entry);
    entry.status = 'budget';
    return;
  }
  /** @type {readonly [number, number] | null} */
  const layerRange = partition ? [partition.layerRange[0], partition.layerRange[1]] : null;
  const cache = entry.cache || createKVCache(state.modelConfig, state.useGPU, state.debug, state.runtimeConfig.inference, layerRange);
  const linear = entry.linear || createLinearAttentionRuntime();
  const previous = { cache: state.kvCache, linear: state.linearAttentionRuntime, seqLen: state.currentSeqLen };
  leases.set(state, { entry, previous, signature, conv: entry.conv, hyper: entry.hyper, loopConv: entry.loopConv ?? null });
  entry.busy = true;
  state.kvCache = cache;
  state.linearAttentionRuntime = linear;
  state.currentSeqLen = entry.tokens.length;
  if (entry.tokens.length === 0) {
    state.hyperConnectionSession?.reset();
    state.loopSession?.reset();
  }
  entry.cache = null;
  entry.linear = null;
  entry.conv = null;
  entry.hyper = null;
  entry.loopConv = null;
  state.wholeTokenProgram?.program.invalidate('generation context changed');
}

/** @type {import('./sequence-state.js').generationContextInput} */
export function generationContextInput(state, inputIds) {
  const lease = leases.get(state);
  if (!lease) {
    state.stats.reusedPrefixTokens = 0;
    state.stats.prefillComputedTokens = inputIds.length;
    return inputIds;
  }
  const entry = lease.entry;
  const count = entry.tokens.length;
  // Hybrid recurrent state cannot rewind to an arbitrary common prefix. Only a
  // complete match can reuse it. Equal inputs need fresh last-position logits.
  if (count > 0 && inputIds.length > count && entry.tokens.every((id, index) => id === inputIds[index])) {
    entry.reusedTokens = count;
    state.stats.reusedPrefixTokens = count;
    state.stats.prefillComputedTokens = inputIds.length - count;
    return inputIds.slice(count);
  }
  state.kvCache?.clear();
  state.linearAttentionRuntime = resetLinearAttentionSequence(state.linearAttentionRuntime);
  state.hyperConnectionSession?.reset();
  state.loopSession?.reset();
  releaseConvSnapshot(lease.conv);
  releaseHyperSnapshot(lease.hyper);
  releaseLoopConvSnapshot(lease.loopConv);
  lease.conv = null;
  lease.hyper = null;
  lease.loopConv = null;
  state.currentSeqLen = 0;
  entry.tokens = [];
  entry.reusedTokens = 0;
  state.stats.reusedPrefixTokens = 0;
  state.stats.prefillComputedTokens = inputIds.length;
  return inputIds;
}

/** @type {import('./sequence-state.js').generationContextCheckpointLength} */
export function generationContextCheckpointLength(state, prompt, inputIds, opts) {
  if (!leases.has(state)) return null;
  if (!state.tokenizer) throw new Error('Generation checkpoint requires the loaded tokenizer.');
  let end = inputIds.length - 1;
  if (!opts.inputIds && opts.useChatTemplate) {
    const messages = typeof prompt === 'string' ? [{ role: 'user', content: prompt }]
      : Array.isArray(prompt) ? prompt : prompt.messages;
    // Generation-only thinking markers need not be preserved in visible chat
    // history. Derive the shared token boundary using the actual formatter.
    const historical = state.tokenizer.encode(resolvePromptInput({ modelConfig: state.modelConfig },
      [...messages, { role: 'assistant', content: '' }], true, 'generationContext'));
    end = 0;
    while (end < inputIds.length - 1 && end < historical.length && inputIds[end] === historical[end]) end++;
  }
  return end;
}

/** @type {import('./sequence-state.js').checkpointGenerationContext} */
export async function checkpointGenerationContext(state, tokens) {
  const lease = leases.get(state);
  if (!lease || tokens.length === 0) return;
  const activeCache = state.kvCache;
  const previousCache = lease.previous.cache;
  if (!isSupportedContextKVCache(activeCache) || !isSupportedContextKVCache(previousCache)) {
    throw new Error('Generation checkpoint requires complete KV storage.');
  }
  // Park the checkpoint and continue on the original working bank. Copying GPU
  // state never reads it through JavaScript; the model weight banks stay shared.
  if (previousCache instanceof MixedGeometryKVCache && activeCache instanceof MixedGeometryKVCache) {
    await previousCache.copyFrom(activeCache);
  } else if (previousCache instanceof KVCache && activeCache instanceof KVCache) {
    await previousCache.copyFrom(activeCache);
  } else {
    throw new Error('Generation checkpoint requires matching KV cache types.');
  }
  resetLinearAttentionRuntime(lease.previous.linear);
  const linear = await cloneLinearAttentionRuntimeOnGPU(state.linearAttentionRuntime);
  const conv = await snapshotConvOnGPU(state.convLayerStates);
  const hyper = await snapshotHyperConnectionOnGPU(state.hyperConnectionSession);
  const loopConv = state.loopSession && !state.loopSession.destroyed
    ? await state.loopSession.snapshot()
    : null;
  lease.checkpoint = { cache: state.kvCache, linear: state.linearAttentionRuntime, conv, hyper, loopConv, tokens: [...tokens] };
  lease.previous.linear = linear;
  state.kvCache = lease.previous.cache;
  state.linearAttentionRuntime = linear;
  state.wholeTokenProgram?.program.invalidate('generation checkpoint parked');
}

// A new generation's first prefill starts from its owned state under a device budget.
/** @type {import('./sequence-state.js').beginSequenceMemoryBoundary} */
export async function beginSequenceMemoryBoundary() {
  return retireIdleBuffersUnderDeviceBudget(getDevice());
}

/** @type {import('./sequence-state.js').prepareGenerationContextPrefill} */
export async function prepareGenerationContextPrefill(generator, prompt, inputIds, opts) {
  const state = generator._state;
  const checkpoint = generationContextCheckpointLength(state, prompt, inputIds, opts);
  if (checkpoint === null) return null;
  const lease = leases.get(state);
  if (checkpoint < state.currentSeqLen) {
    // A changed template boundary cannot rewind a hybrid recurrent checkpoint.
    if (lease) lease.entry.tokens = [];
    generationContextInput(state, inputIds);
  }
  if (checkpoint === 0) return 0;
  if (state.currentSeqLen > 0 && lease) {
    if (lease.conv) {
      await restoreConvOnGPU(state.convLayerStates, lease.conv);
      releaseConvSnapshot(lease.conv);
      lease.conv = null;
    }
    if (lease.hyper) {
      await restoreHyperConnectionOnGPU(state.hyperConnectionSession, lease.hyper, lease.entry.tokens);
      releaseHyperSnapshot(lease.hyper);
      lease.hyper = null;
    }
    if (lease.loopConv && state.loopSession) {
      await state.loopSession.restore(lease.loopConv);
      releaseLoopConvSnapshot(lease.loopConv);
      lease.loopConv = null;
    }
  }
  const chunk = generator._resolvePrefillTokenChunkSize(inputIds) ?? checkpoint;
  if (state.currentSeqLen < checkpoint) {
    await withHyperConnectionTransaction(state, opts, async (scoped) => {
      while (state.currentSeqLen < checkpoint) {
        const end = Math.min(checkpoint, state.currentSeqLen + chunk);
        const hidden = await generator._prefillToHidden(
          inputIds.slice(state.currentSeqLen, end),
          /** @type {import('./sequence-state.js').ContextOptions} */ (scoped)
        );
        await generator._commitPrefillHiddenChunk(hidden);
      }
    });
  }
  await checkpointGenerationContext(state, inputIds.slice(0, checkpoint));
  return checkpoint;
}

/** @type {import('./sequence-state.js').finishGenerationContext} */
export async function finishGenerationContext(state, generatedIds, completed) {
  const lease = leases.get(state);
  if (!lease) return;
  const { entry, previous, signature } = lease;
  try {
    // Cancellation never makes already submitted commands disappear.
    if (state.useGPU) {
      const device = getDevice();
      if (!device) throw new Error('Generation context lost its GPU device.');
      await device.queue.onSubmittedWorkDone();
    }
    const checkpoint = lease.checkpoint;
    const count = checkpoint?.tokens.length ?? state.currentSeqLen;
    const valid = completed && !!checkpoint && count > 0 && count <= generatedIds.length;
    entry.cache = checkpoint?.cache ?? state.kvCache;
    if (!entry.cache) throw new Error('Generation context lost its KV storage.');
    entry.linear = checkpoint?.linear ?? state.linearAttentionRuntime;
    entry.conv = checkpoint?.conv ?? lease.conv ?? null;
    entry.hyper = checkpoint?.hyper ?? lease.hyper ?? null;
    entry.loopConv = checkpoint?.loopConv ?? lease.loopConv ?? null;
    lease.conv = null;
    lease.hyper = null;
    lease.loopConv = null;
    entry.bytes = storageBytes(entry.cache, entry.linear, entry.conv, entry.hyper, count, entry.loopConv);
    if (valid && entry.bytes <= entry.maxBytes) {
      entry.tokens = [...checkpoint.tokens];
      entry.signature = signature;
      entry.adapter = state.lora;
      entry.status = 'cached';
    } else {
      entry.status = valid ? 'budget' : 'discarded';
      release(entry);
    }
  } catch (error) {
    entry.cache = lease.checkpoint?.cache ?? state.kvCache;
    entry.linear = lease.checkpoint?.linear ?? state.linearAttentionRuntime;
    entry.conv = lease.checkpoint?.conv ?? lease.conv ?? null;
    entry.hyper = lease.checkpoint?.hyper ?? lease.hyper ?? null;
    entry.loopConv = lease.checkpoint?.loopConv ?? lease.loopConv ?? null;
    lease.conv = null;
    lease.hyper = null;
    lease.loopConv = null;
    release(entry);
    entry.status = 'failed';
    throw error;
  } finally {
    releaseConvSnapshot(lease.conv);
    releaseHyperSnapshot(lease.hyper);
    releaseLoopConvSnapshot(lease.loopConv);
    // Once parked, generation owns the working bank and may replace it during
    // declared precision recovery. Never restore that bank's obsolete pointer.
    if (!lease.checkpoint) {
      state.kvCache = previous.cache;
      state.linearAttentionRuntime = previous.linear;
      state.currentSeqLen = previous.seqLen;
      state.hyperConnectionSession?.reset();
      state.loopSession?.reset();
    }
    state.wholeTokenProgram?.program.invalidate('generation context detached');
    entry.busy = false;
    leases.delete(state);
  }
}

// Explicit sequence reset and application-owned generation context memory.
/** @param {import('./sequence-state.js').SequenceState} state @param {number} seqLen */
export function resetSequenceState(state, seqLen) {
  if (state.isGenerating) {
    throw new Error('InferencePipeline.resetToSeqLen: cannot reset while generation is in progress');
  }
  if (!Number.isSafeInteger(seqLen) || seqLen < 0) {
    throw new Error('InferencePipeline.resetToSeqLen: seqLen must be a finite non-negative safe integer');
  }
  if (seqLen > state.currentSeqLen) {
    throw new Error(`InferencePipeline.resetToSeqLen: target ${seqLen} exceeds currentSeqLen ${state.currentSeqLen}`);
  }
  if (state.loopSession && seqLen !== 0) {
    throw new Error(
      'InferencePipeline.resetToSeqLen: fixed-loop models with packed conv history only support full reset (seqLen=0) or checkpoint restore.'
    );
  }
  state.kvCache?.truncate?.(seqLen);
  if (seqLen === 0 && state.loopSession && !state.loopSession.destroyed) {
    state.loopSession.reset();
    state.loopSequenceCorrupted = false;
  }
  state.currentSeqLen = seqLen;
}

/** @type {typeof import("./sequence-state.js").applyKVSnapshot} */
export function applyKVSnapshot(state, snapshot) {
  if (!Number.isSafeInteger(snapshot?.seqLen) || snapshot.seqLen < 0) {
    throw new Error('Snapshot requires a non-negative integer sequence length.');
  }
  if (
    hasLinearAttentionLayers(state.modelConfig?.layerTypes)
    && snapshot.linearAttention == null
  ) {
    throw new Error(
      'Snapshot is missing linear_attention recurrent state. ' +
      'Regenerate the snapshot with the current runtime.'
    );
  }
  const previousCache = state.kvCache;
  const nextCache = snapshot.cache.clone();
  if (!nextCache || nextCache === snapshot.cache || nextCache === previousCache) {
    throw new Error('Snapshot restore requires an independent KV cache clone.');
  }
  try {
    if (state.useGPU) {
      const device = getDevice();
      if (device) {
        nextCache.setGPUContext({ device });
      }
    }
    state.linearAttentionRuntime = restoreLinearAttentionRuntime(
      state.linearAttentionRuntime,
      snapshot.linearAttention ?? null
    );
    state.kvCache = nextCache;
    state.currentSeqLen = snapshot.seqLen;
  } catch (error) {
    try { nextCache?.destroy?.(); } catch { /* preserve primary error */ }
    throw error;
  }
  if (previousCache && previousCache !== nextCache && previousCache !== snapshot.cache) {
    previousCache.destroy?.();
  }
}
