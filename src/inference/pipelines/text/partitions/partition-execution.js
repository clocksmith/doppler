import { createCommandRecorder } from "../../../../gpu/command-recorder.js";
import { beginImmediateDispatchProfile } from "../../../../gpu/kernels/dispatch.js";
import { log } from "../../../../debug/index.js";
import { allowReadback } from "../../../../debug/perf-guards.js";
import { acquireBuffer, createStagingBuffer, releaseBuffer, discardBuffer, readBuffer, uploadData } from "../../../../memory/buffer-pool.js";
import { retireIdleBuffersUnderDeviceBudget } from "../../../../memory/sequence-retirement.js";
import { getDevice } from "../../../../gpu/device.js";
import { createTensor } from "../../../../gpu/tensor.js";
import { castF16ToF32, recordCastF16ToF32 } from "../../../../gpu/kernels/cast.js";
import {
  decodePartitionF16BoundaryBytes,
  readPartitionF16Boundary,
  recordPartitionF16BoundaryReadback,
} from './partition-wire.js';
import { writeBufferAligned } from "../../../../loader/tensors/buffer-write.js";
import { getWeightDtype, getWeightMetadata, isWeightBuffer, isCpuWeightBuffer, isGpuBufferInstance, isSplitWeightBuffer } from "../../../../gpu/weight-buffer.js";
import { selectRuleValue } from "../../../../rules/rule-registry.js";
import { embed } from "../embedding/embed.js";
import { processLayer } from "../execution/layer.js";
import { resolveActiveExecutionPlan, resolvePrefillRecorderChunkLayers, attachPreparedDecodeWorkspace } from "../execution/execution-plan.js";
import { DecodeBufferManager } from "../../../decode-buffers.js";
import { buildLayerContext } from "../generator/session/session-context.js";
import { releaseSharedAttentionState } from "../generator/session/attention-lifecycle.js";
import { computeLogits } from "../logits/index.js";
import { recordLogitsGPU } from "../logits/gpu.js";
import { getLogitsWeights, getLogitsConfig } from "../logits/logits-config.js";
import { recordArgmax } from "../../../../gpu/kernels/sample.js";
import { resolveLayerPartition, getPartitionActivationContract, validateActivationTensorShape } from "../execution/layer-partition-contract.js";
import { createHyperConnectionSession } from "../hyper-connection/session.js";
import { resolvePrefillTokenChunkSize, shouldDisablePrefillCommandBatching } from "../generator/prefill/prefill-policy.js";
import { beginStagedRelease, settleStagedRelease } from "../../../../loader/experts/mapped-expert-staging.js";

const GPU_MAP_MODE_READ = typeof GPUMapMode === 'object' && GPUMapMode ? GPUMapMode.READ : 1;

/** @type {import('./partition-execution.js').assertPartitionExecutionSupported} */
export function assertPartitionExecutionSupported(state, plan, requireAdapter = true) {
  const config = state.modelConfig;
  if (!state.useGPU || !config) throw new Error('Resident partition execution requires a loaded WebGPU model.');
  if (state.runtimeConfig.shared?.kernelWarmup?.warmGeneration != null) {
    throw new Error('Resident partitions cannot run a whole-model warm generation; set shared.kernelWarmup.warmGeneration to null in the partition runtime configuration.');
  }
  if (config.numKvSharedLayers > 0 || (config.hiddenSizePerLayerInput !== null && config.hiddenSizePerLayerInput > 0)
    || config.decodeStrategy !== 'incremental' || config.causalAttention !== true
    || config.layerTypes?.some(type => !['full_attention', 'sliding_attention', 'linear_attention'].includes(type))
    || config.diffusionGemma
    || ((state.visionCapable || state.audioCapable)
      && plan.partitions[0]?.inputContract?.type !== 'token-ids')
    || state.runtimeConfig.inference.session.usePostFfnNextInputRMSNormPairFusion === true) {
    throw new Error('Resident partition execution supports token-only causal full, sliding and linear attention without shared KV, per-layer-input, multimodal input, or cross-layer fusion dependencies.');
  }
  const adapters = plan.adapterIdentities ?? [];
  if (requireAdapter && JSON.stringify(adapters) !== JSON.stringify(state.lora ? [state.lora.identity?.digest] : [])) {
    throw new Error('Resident adapter identity differs from the accepted partition plan.');
  }
  if (state.lora && state.resolvedRuntimeSession?.runtime.session.intermediatePrecision === 'two-f32') {
    throw new Error('Partition LoRA requires scalar execution; paired LoRA kernels are unavailable.');
  }
  if (!state.executionPlanState) throw new Error('Resident partition requires a resolved execution plan.');
  const execution = resolveActiveExecutionPlan(state.executionPlanState);
  if (execution.finitenessGuardEnabled) {
    throw new Error('Resident partition execution does not support finiteness fallback transitions.');
  }
  const precision = state.resolvedRuntimeSession?.runtime.session.intermediatePrecision;
  if (precision !== 'f32' && precision !== 'two-f32') {
    throw new Error('Resident partition requires explicit resolved intermediate precision.');
  }
  if (config.useMoE && precision !== 'f32') {
    throw new Error('Resident MoE partitions require scalar f32 execution; paired expert kernels are unavailable.');
  }
  if ((precision === 'two-f32') !== (plan.activationPrecision === 'two-f32')) {
    throw new Error('Partition activation precision must match the resolved session; implicit precision changes are forbidden.');
  }
  if (precision === 'two-f32' && (execution.activationPrecision !== 'two-f32'
    || execution.activationComponents !== 2 || execution.activationElementStrideBytes !== 8)) {
    throw new Error('Paired partition execution requires a bound paired kernel representation.');
  }
  if ('executionPrecision' in plan && plan.executionPrecision !== undefined
    && (plan.executionPrecision !== 'f32' || precision !== 'f32'
      || plan.activationDtype !== 'f16' || plan.activationPrecision !== 'f16'
      || !getDevice()?.features.has('shader-f16'))) {
    throw new Error('Explicit f16 partition transport requires f32 execution and shader-f16.');
  }
  if (execution.activationDtype !== ('executionPrecision' in plan && plan.executionPrecision !== undefined
    ? plan.executionPrecision : plan.activationDtype)) {
    throw new Error('Partition activation dtype must match the resolved execution plan; implicit casts are forbidden.');
  }
}

/**
 * @param {import('./partition-execution.js').PartitionExecutionState} state
 * @param {Parameters<import('./partition-execution.js').ExecutePartitionChunk>[1]} input
 * @param {boolean} prefill
 * @param {boolean} validatePayload
 */
function resolvePartitionInput(state, input, prefill, validatePayload) {
  const config = state.modelConfig;
  if (!config || !state.executionPlanState || !state.manifest || !state.modelPartition) {
    throw new Error('Resident partition requires a resolved model and bound partition plan.');
  }
  assertPartitionExecutionSupported(state, state.modelPartition.plan);
  const partition = resolveLayerPartition(state.manifest, state.modelPartition);
  if (!partition) throw new Error('Resident partition allocation is missing.');
  // A missing recurrent prefix cannot be reconstructed from a sequence number.
  // Fail before dispatch rather than letting the whole-model reset path invent it.
  for (let layer = partition.layerRange[0]; layer <= partition.layerRange[1]; layer++) {
    if (config.layerTypes?.[layer] !== 'linear_attention') continue;
    const recurrent = state.linearAttentionRuntime?.layers.get(layer);
    if ((state.currentSeqLen > 0 && !recurrent)
      || (recurrent && recurrent.seqLen !== state.currentSeqLen)) {
      throw new Error(`Resident recurrent state missing or out of order at layer ${layer}; restart the attempt from its prompt.`);
    }
  }
  const executionPlan = resolveActiveExecutionPlan(state.executionPlanState);
  const dtype = executionPlan.activationDtype;
  const numTokens = input.numTokens;
  if (!Number.isSafeInteger(numTokens) || numTokens < 1 || !state.kvCache
    || !Number.isSafeInteger(state.currentSeqLen) || state.currentSeqLen < 0
    || state.currentSeqLen + numTokens > state.kvCache.maxSeqLen
    || (state.currentSeqLen > 0 && numTokens !== 1 && !prefill)) {
    throw new Error('Resident partition input exceeds its sequence allocation or incremental decode shape.');
  }
  const stageOwnsNgramLayer = (config.ngramEmbedding?.layers ?? []).some(
    layer => layer.decoderLayerIndex >= partition.layerRange[0] && layer.decoderLayerIndex <= partition.layerRange[1]
  );
  const requiresTokenIds = partition.hasEmbedding || stageOwnsNgramLayer;
  const hasTokenIds = input.tokenIds !== undefined && input.tokenIds !== null;
  if ((requiresTokenIds || hasTokenIds) && (!input.tokenIds || input.tokenIds.length !== numTokens
    || input.tokenIds.some(id => !Number.isSafeInteger(id) || id < 0 || id >= config.vocabSize))) {
    throw new Error('Resident partition token IDs must match the declared input shape and vocabulary.');
  }
  const plan = state.modelPartition.plan;
  const boundaryWidth = 'residualStreams' in plan && plan.residualStreams
    ? getPartitionActivationContract(plan).hiddenSize : config.hiddenSize;
  const wireCast = 'executionPrecision' in plan && plan.executionPrecision === 'f32';
  const shape = [1, numTokens, boundaryWidth];
  const { expectedBytes: wireByteLength } = validateActivationTensorShape({ shape, dtype: plan.activationDtype,
    precision: plan.activationPrecision, components: plan.activationComponents,
    elementStrideBytes: plan.activationElementStrideBytes });
  const { expectedBytes: byteLength } = validateActivationTensorShape({ shape, dtype,
    ...(wireCast ? {} : { precision: plan.activationPrecision, components: plan.activationComponents,
      elementStrideBytes: plan.activationElementStrideBytes }) });
  if (!Number.isSafeInteger(byteLength)) throw new Error('Resident activation size exceeds the safe integer range.');
  if (!partition.hasEmbedding && input.activationBytes?.byteLength !== wireByteLength) {
    throw new Error('Partition activation byte length mismatch.');
  }
  if (validatePayload && wireCast && input.activationBytes) {
    const bytes = input.activationBytes;
    const view = ArrayBuffer.isView(bytes) ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength) : new DataView(bytes);
    for (let offset = 0; offset < wireByteLength; offset += 2) {
      if ((view.getUint16(offset, true) & 0x7c00) === 0x7c00) {
        throw new Error('Partition f16 transport contains a nonfinite value.');
      }
    }
  }
  return { config, partition, executionPlan, dtype, numTokens, byteLength, wireByteLength, wireCast, shape };
}

function createPartitionTiming() {
  return { inputUploadMs: 0, encodeMs: 0, submitWaitMs: 0, activationReadbackMs: 0,
    logitsMs: 0, gpuKernelsMs: /** @type {number | null} */ (null) };
}

/** @type {import('./partition-execution.js').canRecordPartitionLogits} */
export function canRecordPartitionLogits(weights, config) {
  if (!weights || !config) return false;
  if ((!weights.finalNorm && !config.hyperConnections) || !weights.lmHead) return false;
  if (isCpuWeightBuffer(weights.lmHead) || isSplitWeightBuffer(weights.lmHead)) return false;
  if (!isGpuBufferInstance(weights.lmHead) && !isWeightBuffer(weights.lmHead)) return false;
  if (config.normalizationType === 'layernorm') return false;
  if (config.largeWeights && 'gpuNeedsChunking' in config.largeWeights && config.largeWeights.gpuNeedsChunking) {
    return false;
  }
  return true;
}

/** @type {import('./partition-execution.js').executePartitionLayers} */
export async function executePartitionLayers(state, input, signal) {
  signal.throwIfAborted();
  const prefill = state.currentSeqLen === 0;
  const setup = resolvePartitionInput(state, input, prefill, false);
  // A sequence's first prefill starts from its owned state under a device budget.
  if (prefill) await retireIdleBuffersUnderDeviceBudget(getDevice());
  signal.throwIfAborted();
  if (setup.config.hyperConnections && !state.hyperConnectionSession) {
    if (!state.dopplerLoader || !state.kvCache) throw new Error('Resident hyper-connections require the owning loader and attempt cache.');
    state.hyperConnectionSession = await createHyperConnectionSession(setup.config, state.dopplerLoader,
      state.kvCache.maxSeqLen, setup.partition.layerRange);
    signal.throwIfAborted();
  }
  const chunkSize = resolvePrefillTokenChunkSize(state, input.numTokens);
  if (!prefill || chunkSize === null) {
    const result = await executePartitionChunk(state, input, signal, prefill, true);
    state.hyperConnectionSession?.assertLength(state.currentSeqLen + input.numTokens);
    if (result.sampledTokenId !== undefined) {
      return { sampledTokenId: result.sampledTokenId, sampledReadbackMs: result.sampledReadbackMs ?? 0, timing: result.timing };
    }
    if (result.logits) return { logits: result.logits, timing: result.timing };
    if (result.activationBytes) return { activationBytes: result.activationBytes, timing: result.timing };
    throw new Error('Resident partition produced no boundary result.');
  }
  const originalSeqLen = state.currentSeqLen;
  const rowBytes = setup.wireByteLength / setup.numTokens;
  const source = input.activationBytes;
  const bytes = source ? ArrayBuffer.isView(source)
    ? new Uint8Array(source.buffer, source.byteOffset, source.byteLength) : new Uint8Array(source) : null;
  // Assemble the public byte payload in its existing contiguous row order.
  // Model arithmetic remains in the same declared GPU layer programs.
  const activation = setup.partition.hasLmHead ? null : new Uint8Array(new ArrayBuffer(setup.wireByteLength));
  const timing = createPartitionTiming();
  try {
    for (let offset = 0; offset < input.numTokens; offset += chunkSize) {
      signal.throwIfAborted();
      const end = Math.min(offset + chunkSize, input.numTokens);
      state.currentSeqLen = originalSeqLen + offset;
      const result = await executePartitionChunk(state, { numTokens: end - offset,
        ...(input.tokenIds ? { tokenIds: input.tokenIds.slice(offset, end) } : {}),
        ...(bytes ? { activationBytes: bytes.subarray(offset * rowBytes, end * rowBytes) } : {}),
      }, signal, true, end === input.numTokens);
      timing.inputUploadMs += result.timing.inputUploadMs;
      timing.encodeMs += result.timing.encodeMs;
      timing.submitWaitMs += result.timing.submitWaitMs;
      timing.activationReadbackMs += result.timing.activationReadbackMs;
      timing.logitsMs += result.timing.logitsMs;
      if (result.timing.gpuKernelsMs !== null) timing.gpuKernelsMs = (timing.gpuKernelsMs ?? 0) + result.timing.gpuKernelsMs;
      if (end === input.numTokens) state.hyperConnectionSession?.assertLength(originalSeqLen + input.numTokens);
      if (result.logits) return { logits: result.logits, timing };
      if (activation) {
        if (!result.activationBytes) throw new Error('Resident partition produced no chunk activation.');
        activation.set(new Uint8Array(result.activationBytes), offset * rowBytes);
      }
    }
    if (!activation) throw new Error('Resident partition produced no final logits.');
    return { activationBytes: activation.buffer, timing };
  } finally {
    // The enclosing resident operation advances the complete prompt once.
    state.currentSeqLen = originalSeqLen;
  }
}

/** @type {import('./partition-execution.js').shouldRecordPartitionLayers} */
export function shouldRecordPartitionLayers(state, disableCommandBatching, prefill, finalChunk) {
  if ([disableCommandBatching, prefill, finalChunk].some(value => typeof value !== 'boolean')) {
    throw new Error('Partition recorder selection requires resolved boolean execution and call policy.');
  }
  return !disableCommandBatching && (!prefill || !shouldDisablePrefillCommandBatching(state, {}, null,
    { startPos: state.currentSeqLen, returnHidden: !finalChunk }));
}

/**
 * With uploadVerification 'before-release', expert bytes loaded for the first time during a chunk are
 * computed with while they are still being hashed. The chunk's activation or logits are handed on only
 * after every one of those hashes has passed; a failure fails the chunk and every later one.
 * @type {import('./partition-execution.js').ExecutePartitionChunk} */
async function executePartitionChunk(state, input, signal, prefill, finalChunk) {
  const loader = state.dopplerLoader;
  const port = loader?.manifest?.moeConfig && loader.getRoutedExpertPolicy().uploadVerification === 'before-release'
    ? loader.shardCache.rangeLease ?? null : null;
  if (!port) return runPartitionChunk(state, input, signal, prefill, finalChunk);
  beginStagedRelease(port);
  let result;
  try { result = await runPartitionChunk(state, input, signal, prefill, finalChunk); }
  catch (error) {
    await settleStagedRelease(port, { release: false });
    throw error;
  }
  try { await settleStagedRelease(port); }
  catch (error) {
    // The output was computed with bytes that failed verification. It never leaves this function.
    if (result.logits) releaseBuffer(result.logits.logitsBuffer);
    throw error;
  }
  return result;
}

/** @type {import('./partition-execution.js').ExecutePartitionChunk} */
async function runPartitionChunk(state, input, signal, prefill, finalChunk) {
  const { config, partition, executionPlan, dtype, numTokens, byteLength, wireByteLength, wireCast, shape } = resolvePartitionInput(state, input, prefill, true);
  const chunkLayers = resolvePrefillRecorderChunkLayers({
    configuredPrefillChunkLayers: state.runtimeConfig.inference.session.prefillChunkLayers,
    hasGpuSplitPerLayerInputs: false,
    numTokens,
  });
  const recordLayers = shouldRecordPartitionLayers(state,
    executionPlan.defaultDisableCommandBatching, prefill, finalChunk);
  const coalesceBoundaryReadback = recordLayers && !state.runtimeConfig.shared.debug.profiler.enabled;
  const createRecorder = () => createCommandRecorder('resident_partition_layers', {
    profile: state.runtimeConfig.shared.debug.profiler.enabled,
  });
  // Immediate kernels still share a boundary recorder for carry copies and
  // completion-owned cleanup. It never batches their model dispatches.
  let recorder = createRecorder();
  const timing = createPartitionTiming();
  const encodeStarted = performance.now();
  let context = null;
  /** @type {GPUBuffer | null} */
  let hidden = null;
  let output = null;
  /** @type {GPUBuffer | null} */
  let recordedLogitsBuffer = null;
  let recordedLogitsCompleted = false;
  let finalSubmitCompleted = false;
  let deferredCleanupPending = false;
  /** @type {GPUBuffer | null} */
  let argmaxStaging = null;
  let primaryFailure = null;
  /** @type {(() => void) | null} */
  let releaseProfile = null;
  let boundaryStarted = performance.now();
  /** @type {Set<GPUBuffer>} */
  const directBuffers = new Set();
  /** @type {{ trackTemporaryBuffer(buffer: GPUBuffer): void }} */
  const boundaryOwner = { trackTemporaryBuffer(buffer) {
    if (recordLayers) recorder.trackTemporaryBuffer(buffer);
    else directBuffers.add(buffer);
  } };
  /** @param {GPUBuffer | null | undefined} buffer */
  const isOwnedDecodeBuffer = (buffer) => Boolean(
    buffer && (state.decodeBuffers?.ownsBuffer(buffer) || recorder.decodeWorkspace?.ownsBuffer(buffer))
  );
  /** @param {GPUBuffer | null | undefined} buffer */
  const trackIfNotOwnedDecode = (buffer) => {
    if (buffer && !isOwnedDecodeBuffer(buffer)) boundaryOwner.trackTemporaryBuffer(buffer);
  };
  /** @param {boolean} discard */
  const releaseDirectBuffers = (discard) => {
    for (const buffer of directBuffers) (discard ? discardBuffer : releaseBuffer)(buffer);
    directBuffers.clear();
  };
  /** @param {number} size */
  const acquireTrackedStaging = (size) => {
    const staging = createStagingBuffer(size);
    try {
      recorder.trackTemporaryBuffer(staging);
    } catch (error) {
      releaseBuffer(staging);
      throw error;
    }
    return staging;
  };
  /**
   * Coalesced deferred submit + terminal staging mapAsync + deferred cleanup.
   * Shared by final greedy argmax and non-final boundary activation readback so
   * submit/map/abort/cleanup invariants stay identical across both paths.
   * @param {GPUBuffer} staging
   * @param {number} alignedSize
   * @returns {Promise<{ bytes: ArrayBuffer, readbackMs: number }>}
   */
  const submitAndReadDeferred = async (staging, alignedSize) => {
    const submitStarted = performance.now();
    recorder.submit({ cleanup: 'deferred' });
    timing.submitWaitMs += performance.now() - submitStarted;
    deferredCleanupPending = true;
    const readbackStarted = performance.now();
    let mapped = false;
    let bytes;
    try {
      await staging.mapAsync(GPU_MAP_MODE_READ, 0, alignedSize);
      mapped = true;
      bytes = staging.getMappedRange(0, alignedSize).slice(0);
    } finally {
      if (mapped) {
        staging.unmap();
        mapped = false;
      }
    }
    deferredCleanupPending = false;
    await recorder.completeDeferredCleanup();
    const readbackMs = performance.now() - readbackStarted;
    finalSubmitCompleted = true;
    return { bytes, readbackMs };
  };
  /** @param {number} layer */
  const submit = async (layer) => {
    const started = performance.now();
    await recorder.submitAndWait();
    const submitWaitMs = performance.now() - started;
    timing.submitWaitMs += submitWaitMs;
    if (!recordLayers) releaseDirectBuffers(false);
    const kernels = await recorder.resolveProfileTimings({ requireComplete: releaseProfile !== null });
    if (kernels) timing.gpuKernelsMs = (timing.gpuKernelsMs ?? 0)
      + Object.values(kernels).reduce((sum, ms) => sum + ms, 0);
    if (releaseProfile) log.warn('Profile', JSON.stringify({ scope: 'resident-immediate',
      layerEnd: layer, numTokens, position: state.currentSeqLen, encodeWallMs: started - boundaryStarted,
      submitWaitMs, kernels, dispatches: recorder.getStats().dispatches }));
    boundaryStarted = performance.now();
  };
  try {
    if (!recordLayers && state.runtimeConfig.shared.debug.profiler.enabled) {
      releaseProfile = beginImmediateDispatchProfile(recorder.device, () => recorder);
    }
    const decodeSession = state.resolvedRuntimeSession?.runtime?.session ?? state.runtimeConfig.inference.session;
    const usePreparedDecodeWorkspace = decodeSession?.usePreparedDecodeWorkspace === true;
    const decodeBuffersActive = recordLayers && !prefill && numTokens === 1
      && usePreparedDecodeWorkspace && dtype === 'f32' && executionPlan.activationPrecision !== 'two-f32';
    if (decodeBuffersActive) {
      state.decodeBuffers ??= new DecodeBufferManager();
      state.decodeBuffers.ensureBuffers({
        hiddenSize: config.hiddenSize,
        intermediateSize: config.intermediateSize,
        activationDtype: dtype,
        activationPrecision: executionPlan.activationPrecision,
        activationComponents: executionPlan.activationComponents,
        activationElementStrideBytes: executionPlan.activationElementStrideBytes,
        enablePingPong: true,
      });
      state.decodeBuffers.resetPingPong();
    }
    context = buildLayerContext(state, recordLayers ? recorder : undefined, !prefill, null, undefined, executionPlan);
    if (!decodeBuffersActive) context.decodeBuffers = null;
    context.signal = signal;
    context.currentTokenIds = input.tokenIds ?? null;
    if (recordLayers && !prefill && numTokens === 1 && (usePreparedDecodeWorkspace || context.stats)) {
      attachPreparedDecodeWorkspace(usePreparedDecodeWorkspace, recorder, context, recorder.device);
    }
    const decodeHidden = decodeBuffersActive ? context.decodeBuffers?.getHiddenBuffer() ?? null : null;
    if (partition.hasEmbedding) {
      const weight = state.weights.get('embed');
      if (!input.tokenIds || !(isWeightBuffer(weight) || isCpuWeightBuffer(weight)
        || isGpuBufferInstance(weight) || isSplitWeightBuffer(weight))) {
        throw new Error('Resident partition embedding requires token IDs and loaded embedding weights.');
      }
      const embeddingDtype = isCpuWeightBuffer(weight) ? weight.dtype : getWeightDtype(weight);
      const tensor = await embed(input.tokenIds, isWeightBuffer(weight) ? weight.buffer : weight, {
        hiddenSize: config.hiddenSize, vocabSize: config.vocabSize,
        scaleEmbeddings: config.scaleEmbeddings, embeddingScale: config.embeddingScale,
        embeddingNormalization: config.embeddingNormalization,
        transpose: state.embeddingTranspose, recorder: recordLayers ? recorder : undefined, activationDtype: dtype,
        ...(decodeHidden ? { outputBuffer: decodeHidden } : {}),
        intermediatePrecision: /** @type {'f32' | 'two-f32'} */ (state.resolvedRuntimeSession?.runtime.session.intermediatePrecision),
        embeddingDtype: selectRuleValue('inference', 'dtype', 'embeddingDtype', { dtype: embeddingDtype }),
        embeddingStorageEncoding: getWeightMetadata(weight)?.storageEncoding ?? null,
        executionPolicies: state.executionV1State?.policies ?? null,
        debugProbes: state.runtimeConfig.shared.debug.probes,
      });
      hidden = tensor.buffer;
    } else {
      if (input.activationBytes?.byteLength !== wireByteLength) throw new Error('Partition activation byte length mismatch.');
      const useDecodeHiddenInput = !wireCast && decodeHidden !== null && wireByteLength <= decodeHidden.size;
      hidden = useDecodeHiddenInput ? decodeHidden : acquireBuffer(wireByteLength, undefined, 'resident_partition_input');
      const uploadStarted = performance.now();
      if (wireCast) {
        const device = getDevice();
        if (!device) throw new Error('Partition wire upload requires its GPU device.');
        writeBufferAligned(device, hidden, input.activationBytes);
      }
      else uploadData(hidden, input.activationBytes);
      if (wireCast) {
        const incoming = createTensor(hidden, 'f16', shape, 'resident_partition_wire');
        const decoded = recordLayers ? await recordCastF16ToF32(recorder, incoming) : await castF16ToF32(incoming);
        trackIfNotOwnedDecode(hidden);
        hidden = decoded.buffer;
      }
      timing.inputUploadMs = performance.now() - uploadStarted;
    }
    for (let layer = partition.layerRange[0]; layer <= partition.layerRange[1]; layer++) {
      signal.throwIfAborted();
      /** @type {GPUBuffer} */
      const previous = hidden;
      const next = await processLayer(layer, previous, numTokens, prefill, context);
      if (!isGpuBufferInstance(next)) throw new Error('Resident partition layers must return GPU buffers.');
      hidden = next;
      context.decodeBuffers?.swapPingPong();
      if (previous !== hidden) trackIfNotOwnedDecode(previous);
      if (prefill && layer < partition.layerRange[1]
        && (layer - partition.layerRange[0] + 1) % chunkLayers === 0) {
        // Preserve only the boundary tensor while the completed chunk releases
        // its intermediates. Same prefillChunkLayers as whole-model execution, but as given, not paced.
        const carry = acquireBuffer(byteLength, undefined, 'resident_partition_carry');
        try {
          recorder.getEncoder().copyBufferToBuffer(hidden, 0, carry, 0, byteLength);
        } catch (error) { releaseBuffer(carry); throw error; }
        trackIfNotOwnedDecode(hidden);
        hidden = carry;
        await submit(layer);
        signal.throwIfAborted();
        recorder = createRecorder();
        context.recorder = recordLayers ? recorder : undefined;
      }
    }
    signal.throwIfAborted();
    // Single-submit batched decode logits on the final stage when the LM head is
    // GPU-resident and eligible for recorded execution; skips the carry copy and
    // eliminates the separate unrecorded computeLogits submit.
    const greedyArgmax = !prefill && numTokens === 1 ? (input.greedyArgmax ?? null) : null;
    if (recordLayers && partition.hasLmHead && finalChunk && !prefill && numTokens === 1) {
      let recordedWeights = null;
      let recordedConfig = null;
      try {
        const candidateWeights = getLogitsWeights(state);
        const candidateConfig = getLogitsConfig(state, 'decode');
        if (canRecordPartitionLogits(candidateWeights, candidateConfig)) {
          recordedWeights = candidateWeights;
          recordedConfig = candidateConfig;
        }
      } catch {
        recordedWeights = null;
        recordedConfig = null;
      }
      if (recordedWeights && recordedConfig) {
        const logitsStarted = performance.now();
        let logits = await recordLogitsGPU(
          recorder,
          hidden,
          1,
          recordedWeights,
          recordedConfig,
          state.operatorDiagnostics,
          { applySoftcap: true }
        );
        trackIfNotOwnedDecode(hidden);
        hidden = null;
        recordedLogitsBuffer = logits.logitsBuffer;
        if (!greedyArgmax && logits.logitsDtype === 'f16') {
          const castTensor = await recordCastF16ToF32(
            recorder,
            createTensor(logits.logitsBuffer, 'f16', [1, logits.vocabSize], 'recorded_partition_logits_f16')
          );
          recorder.trackTemporaryBuffer(logits.logitsBuffer);
          logits = { ...logits, logitsBuffer: castTensor.buffer, logitsDtype: 'f32' };
          recordedLogitsBuffer = logits.logitsBuffer;
        }
        if (greedyArgmax) {
          if (!allowReadback('pipeline.decode.sample')) {
            throw new Error('[Pipeline] GPU readback disabled for sampling');
          }
          const sampleOut = await recordArgmax(recorder, logits.logitsBuffer, logits.vocabSize, {
            padTokenId: greedyArgmax.padTokenId ?? null,
            logitSoftcap: null,
            logitsDtype: logits.logitsDtype,
            outputIndex: 0,
          });
          recorder.trackTemporaryBuffer(logits.logitsBuffer);
          recordedLogitsBuffer = null;
          recorder.trackTemporaryBuffer(sampleOut);
          if (coalesceBoundaryReadback) {
            const staging = acquireTrackedStaging(4);
            recorder.getEncoder().copyBufferToBuffer(sampleOut, 0, staging, 0, 4);
            releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
            timing.logitsMs = performance.now() - logitsStarted;
            timing.encodeMs = performance.now() - encodeStarted - timing.submitWaitMs;
            const { bytes, readbackMs: sampledReadbackMs } = await submitAndReadDeferred(staging, 4);
            releaseProfile?.();
            releaseProfile = null;
            signal.throwIfAborted();
            const sampledTokenId = new Uint32Array(bytes, 0, 1)[0];
            if (sampledTokenId === 0xffffffff || sampledTokenId >= logits.vocabSize) {
              throw new Error('[Sampling] No finite candidate logits.');
            }
            return { sampledTokenId, sampledReadbackMs, timing };
          }
          argmaxStaging = recorder.device.createBuffer({
            label: 'resident_partition_argmax_readback',
            size: 4,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          recorder.getEncoder().copyBufferToBuffer(sampleOut, 0, argmaxStaging, 0, 4);
          releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
          timing.logitsMs = performance.now() - logitsStarted;
          timing.encodeMs = performance.now() - encodeStarted - timing.submitWaitMs;
          await submit(partition.layerRange[1]);
          finalSubmitCompleted = true;
          releaseProfile?.();
          releaseProfile = null;
          signal.throwIfAborted();
          const readbackStarted = performance.now();
          let mapped = false;
          let sampledTokenId;
          try {
            await argmaxStaging.mapAsync(GPUMapMode.READ);
            mapped = true;
            sampledTokenId = new Uint32Array(argmaxStaging.getMappedRange(0, 4))[0];
          } finally {
            try { if (mapped) argmaxStaging.unmap(); }
            finally {
              argmaxStaging.destroy();
              argmaxStaging = null;
            }
          }
          const sampledReadbackMs = performance.now() - readbackStarted;
          signal.throwIfAborted();
          if (sampledTokenId === 0xffffffff || sampledTokenId >= logits.vocabSize) {
            throw new Error('[Sampling] No finite candidate logits.');
          }
          return { sampledTokenId, sampledReadbackMs, timing };
        }
        releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
        timing.logitsMs = performance.now() - logitsStarted;
        timing.encodeMs = performance.now() - encodeStarted - timing.submitWaitMs;
        await submit(partition.layerRange[1]);
        finalSubmitCompleted = true;
        recordedLogitsCompleted = true;
        releaseProfile?.();
        releaseProfile = null;
        signal.throwIfAborted();
        recordedLogitsBuffer = null;
        return { logits: { logitsBuffer: logits.logitsBuffer, vocabSize: logits.vocabSize, logitsDtype: /** @type {const} */ ('f32') }, timing };
      }
    }
    if (!partition.hasLmHead && coalesceBoundaryReadback) {
      if (!allowReadback('pipeline.partition.activation')) {
        throw new Error('[Pipeline] GPU readback disabled for partition activation');
      }
      if (wireCast) {
        const { staging, byteLength: wireBytes, guardOffset, readbackSize } = await recordPartitionF16BoundaryReadback(
          recorder,
          hidden,
          shape
        );
        trackIfNotOwnedDecode(hidden);
        hidden = null;
        releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
        timing.encodeMs = performance.now() - encodeStarted - timing.submitWaitMs;
        const { bytes, readbackMs } = await submitAndReadDeferred(staging, readbackSize);
        timing.activationReadbackMs = readbackMs;
        releaseProfile?.();
        releaseProfile = null;
        signal.throwIfAborted();
        const activationBytes = decodePartitionF16BoundaryBytes(bytes, wireBytes, guardOffset);
        return { activationBytes, timing };
      }
      const alignedSize = Math.ceil(byteLength / 4) * 4;
      const staging = acquireTrackedStaging(alignedSize);
      recorder.getEncoder().copyBufferToBuffer(hidden, 0, staging, 0, alignedSize);
      trackIfNotOwnedDecode(hidden);
      hidden = null;
      releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
      timing.encodeMs = performance.now() - encodeStarted - timing.submitWaitMs;
      const { bytes, readbackMs } = await submitAndReadDeferred(staging, alignedSize);
      timing.activationReadbackMs = readbackMs;
      releaseProfile?.();
      releaseProfile = null;
      signal.throwIfAborted();
      const activationBytes = alignedSize === byteLength ? bytes : bytes.slice(0, byteLength);
      return { activationBytes, timing };
    }
    // Layer kernels may register their output as temporary. Carry only the
    // declared boundary bytes past recorder cleanup; no borrowed GPU pointer escapes.
    output = acquireBuffer(byteLength, undefined, 'resident_partition_output');
    recorder.getEncoder().copyBufferToBuffer(hidden, 0, output, 0, byteLength);
    trackIfNotOwnedDecode(hidden);
    hidden = null;
    releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
    timing.encodeMs = performance.now() - encodeStarted - timing.submitWaitMs;
    await submit(partition.layerRange[1]);
    finalSubmitCompleted = true;
    releaseProfile?.();
    releaseProfile = null;
    signal.throwIfAborted();
    if (!partition.hasLmHead) {
      const readbackStarted = performance.now();
      const activationBytes = wireCast ? await readPartitionF16Boundary(output, shape, signal) : await readBuffer(output, byteLength);
      timing.activationReadbackMs = performance.now() - readbackStarted;
      signal.throwIfAborted();
      return { activationBytes, timing };
    }
    if (!finalChunk) return { timing };
    const logitsStarted = performance.now();
    const logits = await computeLogits(output, numTokens, getLogitsWeights(state), getLogitsConfig(state, prefill ? 'prefill' : 'decode'),
      true, state.debugFlags, undefined, undefined, state.runtimeConfig.shared.debug.probes,
      { lastPositionOnly: true, returnGpuBuffer: true }, state.operatorDiagnostics);
    try {
      signal.throwIfAborted();
      timing.logitsMs = performance.now() - logitsStarted;
      return { logits, timing };
    } catch (error) {
      if (recordLayers) releaseBuffer(logits.logitsBuffer);
      else boundaryOwner.trackTemporaryBuffer(logits.logitsBuffer);
      throw error;
    }
  } catch (error) {
    primaryFailure = error;
    throw error;
  } finally {
    releaseProfile?.();
    let completionFailure = null;
    if (!recordLayers) {
      // Direct kernels submit outside the carry recorder. A failed layer may
      // leave work in flight even when that recorder has never submitted.
      try { await recorder.device.queue.onSubmittedWorkDone(); }
      catch (error) { completionFailure = error; }
    }
    if (context) releaseSharedAttentionState(context.sharedAttentionState, boundaryOwner);
    const recorderSubmitted = recorder.getStats().submitted;
    if (hidden && !isOwnedDecodeBuffer(hidden)) {
      if (recordLayers && recorderSubmitted) {
        (finalSubmitCompleted ? releaseBuffer : discardBuffer)(hidden);
      } else {
        boundaryOwner.trackTemporaryBuffer(hidden);
      }
    }
    const submittedLogits = recordedLogitsBuffer !== null && recorderSubmitted;
    if (recordedLogitsBuffer && !submittedLogits) {
      recorder.trackTemporaryBuffer(recordedLogitsBuffer);
      recordedLogitsBuffer = null;
    }
    if (deferredCleanupPending) {
      deferredCleanupPending = false;
      try { await recorder.device.queue.onSubmittedWorkDone(); } catch {}
      try { await recorder.completeDeferredCleanup({ discardPooled: true }); } catch {}
    } else {
      await recorder.abort();
    }
    releaseDirectBuffers(completionFailure !== null);
    if (recordedLogitsBuffer) {
      (recordedLogitsCompleted ? releaseBuffer : discardBuffer)(recordedLogitsBuffer);
    }
    if (argmaxStaging) argmaxStaging.destroy();
    const outputUnconfirmed = completionFailure !== null || (recorderSubmitted && !finalSubmitCompleted);
    if (output) (outputUnconfirmed ? discardBuffer : releaseBuffer)(output);
    if (completionFailure) throw new AggregateError(
      primaryFailure ? [primaryFailure, completionFailure] : [completionFailure],
      'Resident direct execution failed to confirm submitted-work completion.'
    );
  }
}
