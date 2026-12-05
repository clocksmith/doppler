
import { getDevice } from '../../../gpu/device.js';
import { getUniformCacheStats } from '../../../gpu/uniform-cache.js';
import { getBufferPool as getGlobalBufferPool, releaseBuffer } from '../../../memory/buffer-pool.js';
import { log } from '../../../debug/index.js';
import { DecodeBufferManager } from '../../decode-buffers.js';
import { DecodeRing } from '../../decode-ring.js';
import { restorePipelineContexts } from '../context.js';
import { snapshotExpertLoadingStats } from './expert-loading-stats.js';

import { computeLogits } from './logits/index.js';
import { getLogitsConfig, getLogitsWeights } from "./logits/logits-config.js";
const researchRequestOwners = new WeakMap();

// Pipeline sub-modules
import { createChannelGainRequest, assertChannelGainIdle, withChannelGainOperation } from "./generator/activation/channel-gain.js";
import { PipelineState } from './state.js';
import { PipelineGenerator } from "./generator/generator.js";
import {
  PREFILL_POLICY_THROUGHPUT,
  PREFILL_POLICY_INTERACTIVE,
  normalizePrefillSchedulingPolicy,
} from "./generator/prefill/prefill-scheduling-policy.js";
export {
  PREFILL_POLICY_THROUGHPUT,
  PREFILL_POLICY_INTERACTIVE,
  normalizePrefillSchedulingPolicy,
};
import { createGenerationContext, closeGenerationContexts, supportsGenerationContext } from "./generator/session/sequence-state.js";
import {
  destroyEmulation,
} from './init.js';
import { resolveLayerPipeline } from "./execution/layer-plan.js";
import { resolveActiveExecutionPlan } from "./execution/execution-plan.js";
import {
  createLinearAttentionRuntime,
  hasLinearAttentionLayers,
  resetLinearAttentionRuntime,
  resetLinearAttentionSequence,
  restoreLinearAttentionRuntime,
} from "./linear-attention/linear-attention.js";
import { assertBundledAdapterAuthorized } from '../../../config/revocation-policy.js';
import { assertNotAborted } from "./contracts/abort-contract.js";
export { AbortError, isAbortError } from "./contracts/abort-contract.js";
import { destroyMoERouter } from "./loading/pipeline-load-timing.js";
import { releaseRoPEFrequencies } from "./initialization/init-rope.js";
export { buildConservativeMultimodalGenerationOptions } from './modality-token-contract.js';
import { destroyPleBufferCache, destroyPleRuntimeCache } from "./per-layer/per-layer-inputs.js";
import { releaseConvLayerStates } from "./execution/ops.js";
import {
  initialize as initializeImpl,
  loadModel as loadModelImpl,
  _loadWeights as _loadWeightsImpl,
  _initRoPE as _initRoPEImpl,
  _initConvLayerStates as _initConvLayerStatesImpl,
  _loadVisionWeights as _loadVisionWeightsImpl,
  _ensureVisionWeightsLoaded as _ensureVisionWeightsLoadedImpl,
  _loadAudioWeights as _loadAudioWeightsImpl,
  _ensureAudioWeightsLoaded as _ensureAudioWeightsLoadedImpl,
} from './lifecycle.js';
import {
  transcribeVideo as transcribeVideoImpl,
  transcribeAudio as transcribeAudioImpl,
  embed as embedImpl,
  embedBatch as embedBatchImpl,
  encodeSequence as encodeSequenceImpl,
  embedImage as embedImageImpl,
  embedAudio as embedAudioImpl,
} from "./operations/execution.js";
import { transcribeImage as transcribeImageImpl } from "./operations/image-transcription.js";

// ============================================================================
// Main Inference Pipeline Class
// ============================================================================

export class InferencePipeline extends PipelineState {

  generator;

  // Progress callback

  _onProgress = null;

  _preloadedWeights = null;
  runtimeOverrides = null;

  constructor() {
    super();
    this.generator = new PipelineGenerator(this);
    this.decodeBuffers = new DecodeBufferManager();
    this.decodeRing = new DecodeRing();
    this.linearAttentionRuntime = createLinearAttentionRuntime();
  }

  // ==========================================================================
  // Initialization
  // ==========================================================================

  async initialize(contexts = {}) {
    return initializeImpl.call(this, contexts);
  }

  async loadModel(manifest, options = {}) {
    return loadModelImpl.call(this, manifest, options);
  }

  async _loadWeights(options = {}) {
    return _loadWeightsImpl.call(this, options);
  }

  setPreloadedWeights(weights) {
    this._preloadedWeights = weights;
  }

  async _initRoPE() {
    return _initRoPEImpl.call(this);
  }

  async _initConvLayerStates() {
    return _initConvLayerStatesImpl.call(this);
  }

  async _loadVisionWeights() {
    return _loadVisionWeightsImpl.call(this);
  }

  async _ensureVisionWeightsLoaded() {
    return _ensureVisionWeightsLoadedImpl.call(this);
  }

  async _loadAudioWeights() {
    return _loadAudioWeightsImpl.call(this);
  }

  async _ensureAudioWeightsLoaded() {
    return _ensureAudioWeightsLoadedImpl.call(this);
  }

  // ==========================================================================
  // Vision: transcribeImage
  // ==========================================================================

  async transcribeImage({ imageBytes, width, height, prompt, maxTokens, softTokenBudget, signal }) {
    return transcribeImageImpl.apply(this, arguments);
  }

  // ==========================================================================
  // Video: transcribeVideo
  // ==========================================================================

  async transcribeVideo({ frames, prompt, maxTokens, maxFrames, perFrameSoftTokenBudget, signal }) {
    return transcribeVideoImpl.apply(this, arguments);
  }

  // ==========================================================================
  // Audio: transcribeAudio
  // ==========================================================================

  async transcribeAudio({ audio, prompt, maxTokens, signal }) {
    return transcribeAudioImpl.apply(this, arguments);
  }

  // ==========================================================================
  // Capability Detection
  // ==========================================================================

  get capabilities() {
    const caps = ['generation'];
    // Every text pipeline implements prefillWithEmbedding; only manifests that
    // declare embedding support advertise it.
    if (this.manifest?.inference?.supportsEmbedding === true) caps.push('embedding');
    if (this.manifest?.inference?.supportsRerank === true) caps.push('rerank');
    if (this.manifest?.inference?.supportsSequence === true) caps.push('sequence');
    if (this.visionCapable) caps.push('multimodal');
    if (this.audioCapable) caps.push('audio');
    if (this.visionCapable) caps.push('video');
    return Object.freeze(caps);
  }

  // Layer pipeline precedence (lowest to highest):
  //   1. execution-v1-produced pipeline (via runtimeInferencePatch.pipeline)
  //   2. model config pipeline (manifest inference.pipeline)
  //   3. runtime config pipeline (runtime.inference.pipeline)
  // If runtime overrides an execution-v1-produced pipeline, a warning is logged
  // because the execution graph's pipeline was designed for the resolved kernel
  // path and capability set.
  _resolveLayerPipeline() {
    if (!this.modelConfig) return;
    const runtimePlan = this.runtimeConfig.inference.pipeline ?? null;
    const modelPlan = this.modelConfig.layerPipeline ?? null;

    // Detect when runtime config would override an execution-v1-produced pipeline
    const runtimeHasSteps = runtimePlan?.steps && runtimePlan.steps.length > 0;
    const executionV1ProducedPipeline = this.executionV1State?.runtimeInferencePatch?.pipeline != null;
    if (runtimeHasSteps && executionV1ProducedPipeline) {
      log.warn(
        'Pipeline',
        'Runtime config pipeline overrides execution-v1-produced pipeline. ' +
        'The execution graph designed this pipeline for the resolved kernel path and capability set. ' +
        'Verify that the runtime override is intentional.'
      );
    }
    if (runtimeHasSteps && !executionV1ProducedPipeline && modelPlan?.steps?.length > 0) {
      log.debug(
        'Pipeline',
        'Runtime config pipeline overrides model config pipeline.'
      );
    }

    this.layerPipelinePlan = resolveLayerPipeline(modelPlan, runtimePlan, this.modelConfig.numLayers);
    if (this.layerPipelinePlan) {
      log.info(
        'Pipeline',
        `Layer pipeline plan enabled (source=${this.layerPipelinePlan.source}, steps=${this.layerPipelinePlan.steps.length}, overrides=${this.layerPipelinePlan.overrides.length})`
      );
    }
  }

  // ==========================================================================
  // Generation Delegates
  // ==========================================================================

  generate(prompt, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.generate(prompt, options);
  }

  generateTokens(prompt, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.generateTokens(prompt, options);
  }

  generateTokenIds(prompt, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.generateTokenIds(prompt, options);
  }

  resetToSeqLen(seqLen) {
    return this.generator.resetToSeqLen(seqLen);
  }

  resetGenerationState() {
    assertChannelGainIdle(this);
    return this.generator.resetGenerationState();
  }

  getPrefillSchedulingPolicy() {
    return this.prefillSchedulingPolicy;
  }

  setPrefillSchedulingPolicy(policy) {
    const normalized = normalizePrefillSchedulingPolicy(policy);
    const previousPolicy = this.prefillSchedulingPolicy;
    this.prefillSchedulingPolicy = normalized;
    return {
      previousPolicy,
      policy: normalized,
      appliedAtBoundary: 'next-completed-chunk',
    };
  }

  resetPrefillSchedulingPolicy() {
    return this.setPrefillSchedulingPolicy(null);
  }

  decodeStepLogits(currentIds, options = {}) {
    assertNotAborted(options?.signal);
    return withChannelGainOperation(this, () => this.generator.decodeStepLogits(currentIds, options));
  }

  beginDiagnosticSequence(options = {}) {
    return this.generator.beginDiagnosticSequence(options);
  }

  endDiagnosticSequence() {
    return this.generator.endDiagnosticSequence();
  }

  prefillWithToken(prompt, options, tokenContract) {
    assertNotAborted(options?.signal);
    return this.generator.prefillWithToken(prompt, options, tokenContract);
  }

  decodeStepWithToken(currentIds, options, tokenContract) {
    assertNotAborted(options?.signal);
    return this.generator.decodeStepWithToken(currentIds, options, tokenContract);
  }

  advanceWithToken(tokenId, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.advanceWithToken(tokenId, options);
  }

  advanceWithTokenAndEmbedding(tokenId, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.advanceWithTokenAndEmbedding(tokenId, options);
  }

  prefillKVOnly(prompt, options = {}) {
    assertNotAborted(options?.signal);
    return withChannelGainOperation(this, () => this.generator.prefillKVOnly(prompt, options));
  }

  prefillForLoRATraining(inputIds, options) {
    return this.generator.prefillForLoRATraining(inputIds, options);
  }

  computeDiffusionGemmaCanvasLogits(args, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.computeDiffusionGemmaCanvasLogits(args, options);
  }

  projectHiddenStates(hiddenStates, rowCount) {
    return this.generator.projectHiddenStates(hiddenStates, rowCount);
  }

  computeDiffusionGemmaCanvasStep(args, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.computeDiffusionGemmaCanvasStep(args, options);
  }

  prefillWithEmbedding(prompt, options = {}) {
    assertNotAborted(options?.signal);
    return this.generator.prefillWithEmbedding(prompt, options);
  }

  async embed(prompt, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] embed requires complete composite-state support and is not supported.');
    return embedImpl.apply(this, arguments);
  }

  async embedBatch(prompts, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] embedBatch requires complete composite-state support and is not supported.');
    return embedBatchImpl.apply(this, arguments);
  }

  async encodeSequence(sequence, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] encodeSequence requires complete composite-state support and is not supported.');
    return encodeSequenceImpl.apply(this, arguments);
  }

  // Run the vision encoder over a single image and return a mean-pooled
  // embedding in the model's text-hidden-size space. Decoder responsibility
  // (jpeg/png -> RGBA pixels) belongs to the caller; this method takes
  // already-decoded pixel data.
  async embedImage({ pixels, width, height, softTokenBudget, signal } = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] embedImage requires complete composite-state support and is not supported.');
    return embedImageImpl.apply(this, arguments);
  }

  // Run the audio encoder over a single PCM segment and return a mean-pooled
  // embedding in the model's audio-projection-output space (which equals the
  // text hidden size in Gemma 4). Decoder responsibility (webm/opus/wav ->
  // Float32 PCM at the model's expected sample rate) belongs to the caller.
  async embedAudio({ audio, signal } = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] embedAudio requires complete composite-state support and is not supported.');
    return embedAudioImpl.apply(this, arguments);
  }

  prefillWithLogits(prompt, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] prefillWithLogits requires complete composite-state support and is not supported.');
    return withChannelGainOperation(this, () => this.generator.prefillWithLogits(prompt, options));
  }

  prefillWithTokenLogits(prompt, tokenIds, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] prefillWithTokenLogits requires complete composite-state support and is not supported.');
    return this.generator.prefillWithTokenLogits(prompt, tokenIds, options);
  }

  prefillWithTargetTokenLogProbs(prompt, targetTokenIds, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] prefillWithTargetTokenLogProbs requires complete composite-state support and is not supported.');
    return this.generator.prefillWithTargetTokenLogProbs(prompt, targetTokenIds, options);
  }

  prefillWithTokenLogitsFromKV(prefix, prompt, tokenIds, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] prefillWithTokenLogitsFromKV requires complete composite-state support and is not supported.');
    return this.generator.prefillWithTokenLogitsFromKV(prefix, prompt, tokenIds, options);
  }

  applyKVCacheSnapshot(snapshot) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] Prefix KV snapshots do not include the complete decoder state and are not supported.');
    if (
      hasLinearAttentionLayers(this.modelConfig?.layerTypes)
      && snapshot.linearAttention == null
    ) {
      throw new Error(
        'Snapshot is missing linear_attention recurrent state. ' +
        'Regenerate the snapshot with the current runtime.'
      );
    }
    const previousCache = this.kvCache;
    const nextCache = snapshot.cache.clone();
    try {
      if (this.useGPU && nextCache) {
        const device = getDevice();
        if (device) {
          nextCache.setGPUContext({ device });
        }
      }
      this.linearAttentionRuntime = restoreLinearAttentionRuntime(
        this.linearAttentionRuntime,
        snapshot.linearAttention ?? null
      );
      this.kvCache = nextCache;
      this.currentSeqLen = snapshot.seqLen;
    } catch (error) {
      try { nextCache?.destroy?.(); } catch { /* preserve primary error */ }
      throw error;
    }
    if (previousCache && previousCache !== nextCache) {
      previousCache.destroy?.();
    }
  }

  generateWithPrefixKV(prefix, prompt, options = {}) {
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] generateWithPrefixKV requires complete composite-state support and is not supported.');
    return this.generator.generateWithPrefixKV(prefix, prompt, options);
  }

  // ==========================================================================
  // Utility Methods
  // ==========================================================================

  getExpertLoadingStats() {
    return snapshotExpertLoadingStats(this);
  }

  getStats() {
    const stats = { ...this.stats };
    stats.batching ??= { ...this.batchingStats };
    if (this.executionPlanState) {
      const activeExecutionPlan = resolveActiveExecutionPlan(this);
      stats.executionPlan ??= {
        primary: this.executionPlanState?.primaryPlan
          ? {
            id: this.executionPlanState.primaryPlan.id,
            kernelPathId: this.executionPlanState.primaryPlan.kernelPathId ?? null,
            kernelPathSource: this.executionPlanState.primaryPlan.kernelPathSource ?? 'none',
            activationDtype: this.executionPlanState.primaryPlan.activationDtype,
            readbackInterval: this.executionPlanState.primaryPlan.readbackInterval ?? null,
            readbackMode: this.executionPlanState.primaryPlan.readbackMode ?? null,
            batchSize: this.executionPlanState.primaryPlan.defaultBatchSize,
            stopCheckMode: this.executionPlanState.primaryPlan.defaultStopCheckMode,
            disableCommandBatching: this.executionPlanState.primaryPlan.defaultDisableCommandBatching === true,
            ringTokens: this.executionPlanState.primaryPlan.ringTokens ?? null,
            ringStop: this.executionPlanState.primaryPlan.ringStop ?? null,
            ringStaging: this.executionPlanState.primaryPlan.ringStaging ?? null,
          }
          : null,
        fallback: this.executionPlanState?.fallbackPlan
          ? {
            id: this.executionPlanState.fallbackPlan.id,
            kernelPathId: this.executionPlanState.fallbackPlan.kernelPathId ?? null,
            kernelPathSource: this.executionPlanState.fallbackPlan.kernelPathSource ?? 'none',
            activationDtype: this.executionPlanState.fallbackPlan.activationDtype,
            readbackInterval: this.executionPlanState.fallbackPlan.readbackInterval ?? null,
            readbackMode: this.executionPlanState.fallbackPlan.readbackMode ?? null,
            batchSize: this.executionPlanState.fallbackPlan.defaultBatchSize,
            stopCheckMode: this.executionPlanState.fallbackPlan.defaultStopCheckMode,
            disableCommandBatching: this.executionPlanState.fallbackPlan.defaultDisableCommandBatching === true,
            ringTokens: this.executionPlanState.fallbackPlan.ringTokens ?? null,
            ringStop: this.executionPlanState.fallbackPlan.ringStop ?? null,
            ringStaging: this.executionPlanState.fallbackPlan.ringStaging ?? null,
          }
          : null,
        activePlanIdAtStart: activeExecutionPlan.id,
        finalActivePlanId: this.executionPlanState.activePlanId ?? activeExecutionPlan.id,
        transitions: Array.isArray(this.stats.executionPlan?.transitions)
          ? [...this.stats.executionPlan.transitions]
          : [],
      };
      stats.kernelPathId ??= activeExecutionPlan.kernelPathId ?? this.resolvedKernelPath?.id ?? null;
      if (this.stats.operatorDiagnostics) {
        stats.operatorDiagnostics = this.stats.operatorDiagnostics;
      }
      stats.kernelPathSource ??= activeExecutionPlan.kernelPathSource ?? this.kernelPathSource ?? 'none';
    }
    const ringStats = this.decodeRing?.getStats();
    if (ringStats) {
      stats.decodeRing = ringStats;
    }
    const uniformCacheStats = getUniformCacheStats(this.gpuContext?.device ?? null);
    if (uniformCacheStats) {
      stats.uniformCache = uniformCacheStats;
    }
    return stats;
  }

  getBatchingStats() {
    return { ...this.batchingStats };
  }

  getMemoryStats() {

    const stats = { used: 0 };

    try {
      const poolStats = getGlobalBufferPool(this.gpuContext?.device ?? null).getStats();
      stats.pool = poolStats;
      stats.used += poolStats.currentBytesAllocated || 0;
    } catch {
      // Buffer pool not initialized yet
    }

    if (this.kvCache) {
      const kvStats = this.kvCache.getMemoryStats();
      stats.kvCache = kvStats;
      stats.used += kvStats.allocated || 0;
    }

    const decodeStats = this.decodeBuffers?.getStats();
    if (decodeStats) {
      stats.decodeBuffers = decodeStats;
      stats.used += decodeStats.totalBytes;
    }

    if (this.emulation?.config?.statsEnabled) {
      stats.emulation = this.emulation.getStats();
    }

    return stats;
  }

  getKVCacheStats() {
    if (!this.kvCache) return null;
    const { seqLen, maxSeqLen } = this.kvCache.getMemoryStats();
    return { seqLen, maxSeqLen };
  }

  getBufferPool() {
    try {
      return getGlobalBufferPool(this.gpuContext?.device ?? null);
    } catch {
      return null;
    }
  }

  get supportsGenerationContext() { return supportsGenerationContext(this); }

  createGenerationContext(options) { return createGenerationContext(this, options); }

  async unload() {
    const errors = [];
    const cleanup = async action => {
      try { await action(); } catch (error) { errors.push(error); }
    };
    const cleanupSync = action => {
      try { action(); } catch (error) { errors.push(error); }
    };
    cleanupSync(() => closeGenerationContexts(this));
    const bufferPool = this.getBufferPool();
    const storageContext = this.storageContext;
    this.storageContext = null;
    const emulation = this.emulation;
    this.emulation = null;
    const cache = this.kvCache;
    this.kvCache = null;
    const loader = this.ownsDopplerLoader ? this.dopplerLoader : null;
    this.dopplerLoader = null;
    this.ownsDopplerLoader = false;
    this.isLoaded = false;
    await cleanup(() => destroyEmulation(emulation));
    await cleanup(() => cache?.destroy());
    await cleanup(() => this.hyperConnectionSession?.destroy());
    this.hyperConnectionSession = null;
    await cleanup(() => this.loopSession?.destroy());
    this.loopSession = null;
    await cleanup(() => this.releaseGPUResources());
    const ropeLease = this.ropeFrequencyLease;
    this.ropeFrequencyLease = null;
    this.ropeFreqsCos = this.ropeFreqsSin = this.ropeLocalCos = this.ropeLocalSin = null;
    await cleanup(() => releaseRoPEFrequencies(ropeLease));
    this.weights.clear();
    this.expertWeights.clear();
    await cleanup(() => loader?.unload());
    cleanupSync(() => { this.linearAttentionRuntime = resetLinearAttentionRuntime(this.linearAttentionRuntime); });
    this.lora = null;
    this.revocationIdentity = null;
    await cleanup(() => storageContext?.close?.());
    await cleanup(() => bufferPool?.settleDeferredDestruction());
    this.currentSeqLen = 0;
    await cleanup(() => restorePipelineContexts(this));
    if (errors.length === 1) throw errors[0];
    if (errors.length > 1) throw new AggregateError(errors, 'Pipeline resource cleanup failed.', { cause: errors[0] });
    log.info('Pipeline', 'Unloaded');
  }

  setLoRAAdapter(adapter) {
    if (this.channelGainRequest) throw new Error('Close the channel gain request before changing LoRA.');
    if (this.modelConfig?.hyperConnections) throw new Error('[HyperConnection] LoRA is not supported.');
    if (this.isGenerating) throw new Error('Cannot change LoRA adapter while generation is in progress.');
    if (this.isLoaded === false) throw new Error('Cannot change LoRA adapter on an unloaded pipeline.');
    assertBundledAdapterAuthorized(adapter);
    this.lora = adapter;
  }

  getActiveLoRA() {
    return this.lora;
  }

  replayChannelRotation(capture, spec) {
    assertChannelGainIdle(this);
    const origin = researchRequestOwners.get(capture);
    if (!this.isLoaded || this.channelGainRequest !== capture || origin?.pipeline !== this
        || origin?.modelConfig !== this.modelConfig || this.lora) {
      throw new Error('Final-layer replay requires its still-attached capture and original loaded model without LoRA.');
    }
    return withChannelGainOperation(this, async () => {
      const request = createChannelGainRequest({ ...spec, transformKind: 'rotation', cacheArm: 're-prefill' });
      let hidden;
      let primaryError = null;
      try {
        hidden = await capture.replayFinalLayer(request);
        return await computeLogits(hidden.buffer, spec.tokenCount, getLogitsWeights(this),
          getLogitsConfig(this, 'prefill'), true, this.debugFlags, undefined, undefined, null, { lastPositionOnly: true });
      } catch (error) {
        primaryError = error;
        throw error;
      } finally {
        const cleanupErrors = [];
        if (hidden) {
          try { releaseBuffer(hidden.buffer); } catch (error) { cleanupErrors.push(error); }
        }
        try { request.close(); } catch (error) { cleanupErrors.push(error); }
        if (!primaryError && cleanupErrors.length === 1) throw cleanupErrors[0];
        if (!primaryError && cleanupErrors.length > 1) {
          throw new AggregateError(cleanupErrors, 'Channel rotation cleanup failed.', { cause: cleanupErrors[0] });
        }
      }
    });
  }

  beginChannelRotationRequest(spec) {
    return this.beginChannelGainRequest({ ...spec, transformKind: 'rotation' });
  }

  beginChannelGainRequest(spec) {
    assertChannelGainIdle(this);
    if (!this.isLoaded) throw new Error('Channel gain requires a loaded pipeline.');
    if (this.lora) throw new Error('Channel gain and LoRA must run as separate comparator requests.');
    if (this.channelGainRequest) throw new Error('Close the previous channel gain request before attaching another.');
    if (this.modelConfig?.useMoE) throw new Error('Channel gain does not support MoE.');
    this.channelGainRequest = createChannelGainRequest(spec);
    researchRequestOwners.set(this.channelGainRequest, { pipeline: this, modelConfig: this.modelConfig });
    return this.channelGainRequest;
  }

  reset() {
    if (this.channelGainRequest) assertChannelGainIdle(this);
    this.channelGainRequest?.close();
    this.channelGainRequest = null;
    this.hyperConnectionSession?.reset();
    this.kvCache?.clear();
    this.linearAttentionRuntime = resetLinearAttentionSequence(this.linearAttentionRuntime);
    this.currentSeqLen = 0;
    this.decodeStepCount = 0;
    this.debugFlags = {};
    this.decodeBuffers?.resetPingPong();
    this.decodeRing?.reset();
    // Reset stats
    this.stats.tokensGenerated = 0;
    this.stats.totalTimeMs = 0;
    this.stats.prefillTimeMs = 0;
    this.stats.decodeTimeMs = 0;
    this.stats.gpuTimePrefillMs = undefined;
    this.stats.gpuTimeDecodeMs = undefined;
    this.stats.prefillProfileSteps = [];
    this.stats.decodeProfileSteps = [];
    this.stats.executionPlan = null;
    this.stats.kernelPathId = null;
    this.stats.kernelPathSource = 'none';
    this.stats.attentionInputs = [];
  }

  resetForBatch() {
    if (this.channelGainRequest) assertChannelGainIdle(this);
    this.channelGainRequest?.close();
    this.channelGainRequest = null;
    this.hyperConnectionSession?.reset();
    this.kvCache?.clear();
    this.linearAttentionRuntime = resetLinearAttentionSequence(this.linearAttentionRuntime);
    this.currentSeqLen = 0;
    this.decodeStepCount = 0;
    this.decodeBuffers?.resetPingPong();
    this.decodeRing?.reset();
  }

  releaseGPUResources() {
    const errors = [];
    const runCleanup = (action) => {
      try { action(); } catch (error) { errors.push(error); }
    };
    const channelGainRequest = this.channelGainRequest;
    this.channelGainRequest = null;
    runCleanup(() => channelGainRequest?.close());
    const wholeTokenProgram = this.wholeTokenProgram;
    this.wholeTokenProgram = null;
    runCleanup(() => wholeTokenProgram?.program.destroy());
    runCleanup(() => this.decodeBuffers?.release());
    runCleanup(() => this.decodeRing?.release());
    runCleanup(() => releaseConvLayerStates(this.convLayerStates));
    const moeRouter = this.moeRouter;
    this.moeRouter = null;
    runCleanup(() => destroyMoERouter(moeRouter));
    runCleanup(() => destroyPleRuntimeCache(this.weights.get('per_layer_inputs')));
    const pleCache = this.pleCache;
    this.pleCache = null;
    this.plePrefetchPending = null;
    runCleanup(() => destroyPleBufferCache(pleCache));
    const finitenessBuffer = this.finitenessBuffer;
    this.finitenessBuffer = null;
    runCleanup(() => finitenessBuffer?.destroy());
    const sampleReadbackBuffer = this.sampleReadbackBuffer;
    this.sampleReadbackBuffer = null;
    runCleanup(() => sampleReadbackBuffer?.destroy());
    if (errors.length === 1) throw errors[0];
    if (errors.length > 1) {
      throw new AggregateError(errors, 'Pipeline GPU resource release failed.', { cause: errors[0] });
    }
  }
}

// ============================================================================
// Factory Function
// ============================================================================

export class EmbeddingPipeline extends InferencePipeline {
  async *generate() {
    throw new Error('Embedding pipeline does not support token generation. Use embed() or prefillWithEmbedding().');
  }
}

export { InferencePipeline as Pipeline };
