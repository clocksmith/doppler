import { applyKVSnapshot } from "../session/sequence-state.js";
import { getDevice } from "../../../../../gpu/device.js";
import { getKernelConfig } from "../../../../../gpu/kernels/kernel-configs.js";
import { getKernelPathAttentionVariant } from "../../../../../config/kernel-path-loader.js";
import { beginPrefillDiagnostics, closePrefillDiagnostics, markDiagnosticSequenceStep } from "../session/diagnostic-sequence.js";
import { acquireBuffer, releaseBuffer } from "../../../../../memory/buffer-pool.js";
import { allowReadback } from "../../../../../debug/perf-guards.js";
import { log } from "../../../../../debug/index.js";
import { validateCallTimeOptions } from "../../../../../config/param-validator.js";
import { isStopToken } from "../../init.js";
import { sample, applyRepetitionPenalty, applyPresencePenalty } from "../sampling/sampling.js";
import { computeLogits } from "../../logits/index.js";
import {
  getLogitsConfig,
  getLogitsWeights,
} from "../../logits/logits-config.js";
import {
  resolveGenerateOptions,
  settleGenerationStats,
  resolvePrefillOptions, resolvePrefillEmbeddingOptions,
} from "../session/generator-runtime.js";
import { extractEmbeddingFromHiddenGPU } from "../../embedding/embedding-extraction.js";
import {
  resetActiveExecutionPlan,
} from "../../execution/execution-plan.js";
import { cloneLinearAttentionRuntime } from "../../linear-attention/linear-attention.js";
import { createTensor } from "../../../../../gpu/tensor.js";
import {
  resolvePromptInput,
} from "../request/prompt-input.js";
import {
  resolveTokenText,
  assertIncrementalDecodeSupport,
  shouldRetryWithFinitenessFallback,
} from "../../policy/generator-decode-policy.js";
import { normalizeSelectedLogitTokenIds, recordPrefillRecorderStats } from "../session/text.js";

function clonePrefillCache(state) {
  const cache = state.kvCache?.clone();
  if (!cache) throw new Error('KV cache unavailable after prefill');
  return cache;
}

export async function prefillKVOnly(prompt, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating && options.__internalGenerate !== true) {
      throw new Error('Generation already in progress');
    }
    assertIncrementalDecodeSupport(this._state, 'prefillKVOnly');
    this._resetDecodeRuntimeState();
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    const opts = resolvePrefillOptions(this._state, options);
    const prefillStartSeqLen = this._state.currentSeqLen;
    const inputIds = this._resolvePromptOrInputIds(prompt, opts.useChatTemplate, 'prefillKVOnly', opts.inputIds);
    if (opts.debug) {
      log.debug('Pipeline', `PrefillKVOnly: ${inputIds.length} tokens`);
    }

    let result;
    try {
      let prefillResult;
      try {
        // Same token chunks as generate(): every chunk but the last commits before the next.
        prefillResult = await this._prefillInputIdsToHidden(inputIds, opts);
      } catch (error) {
        if (this._shouldUseFinitenessFallback(error, 'prefillKVOnly')) {
          log.warn('Pipeline', `FinitenessGuard caught NaN/Inf during prefillKVOnly. Retrying with F32 precision.`);
          prefillResult = await this._retryWithPersistentFinitenessFallback(
            opts,
            'prefillKVOnly',
            1,
            () => this._prefillInputIdsToHidden(inputIds, opts),
            prefillStartSeqLen
          );
        } else {
          throw error;
        }
      }

      // Ensure prefill work completes before returning a usable snapshot.
      await this._commitPrefillHiddenChunk(prefillResult);

      result = {
        seqLen: this._state.currentSeqLen,
        tokens: inputIds,
        linearAttention: await cloneLinearAttentionRuntime(this._state.linearAttentionRuntime),
      };
    } finally {
      this._closeFinitenessFallbackWindow(opts);
    }
    return { ...result, cache: clonePrefillCache(this._state) };
  }

export async function prefillForLoRATraining(inputIds, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating) throw new Error('Generation already in progress');
    if (!Array.isArray(inputIds) && !(inputIds instanceof Int32Array) && !(inputIds instanceof Uint32Array)) {
      throw new Error('prefillForLoRATraining requires token IDs.');
    }
    const tokens = Array.from(inputIds, (value) => Number(value));
    if (tokens.length === 0) throw new Error('prefillForLoRATraining requires at least one token.');
    this._assertTokenIdsInRange(tokens, 'prefillForLoRATraining.inputIds');

    const config = this._state.modelConfig;
    const layerIdx = Number(options.layerIdx);
    if (!Number.isInteger(layerIdx) || layerIdx !== config.numLayers - 1) {
      throw new Error(`native-lora-target-not-supported: layerIdx must be the final layer (${config.numLayers - 1}).`);
    }
    if (options.module !== 'down_proj') {
      throw new Error('native-lora-target-not-supported: module must be down_proj.');
    }
    if (config.layerTypes?.[layerIdx] !== 'full_attention') {
      throw new Error('native-lora-target-not-supported: final layer must be full_attention.');
    }
    if (config.postFeedforwardNorm === true) {
      throw new Error('native-lora-target-not-supported: final-layer post-feedforward normalization is not supported.');
    }
    if (this._state.lora) {
      throw new Error('native_lora_base_capture_requires_inactive_adapter.');
    }

    this.resetToSeqLen(0);
    this._resetDecodeRuntimeState();
    const opts = resolvePrefillOptions(this._state, {
      ...options,
      inputIds: tokens,
      useChatTemplate: false,
    });
    let activationTensor = null;
    let hiddenTensor = null;
    let disposed = false;
    const releaseOwned = () => {
      if (disposed) return;
      disposed = true;
      if (activationTensor?.buffer) releaseBuffer(activationTensor.buffer);
      if (hiddenTensor?.buffer) releaseBuffer(hiddenTensor.buffer);
    };
    const capture = async ({ tensor, numTokens, hiddenSize, recorder }) => {
      if (activationTensor) {
        throw new Error('native_lora_training_capture_duplicated.');
      }
      const bytesPerElement = tensor.dtype === 'f16' ? 2 : 4;
      const byteLength = Math.ceil((numTokens * hiddenSize * bytesPerElement) / 4) * 4;
      const buffer = acquireBuffer(byteLength, undefined, `L${layerIdx}.native_lora_ffn_act`);
      if (recorder) {
        recorder.getEncoder().copyBufferToBuffer(tensor.buffer, 0, buffer, 0, byteLength);
      } else {
        const device = getDevice();
        const encoder = device.createCommandEncoder({ label: `L${layerIdx}.native_lora_capture` });
        encoder.copyBufferToBuffer(tensor.buffer, 0, buffer, 0, byteLength);
        device.queue.submit([encoder.finish()]);
      }
      activationTensor = createTensor(
        buffer,
        tensor.dtype,
        [numTokens, hiddenSize],
        `L${layerIdx}.native_lora_ffn_act`
      );
    };

    try {
      const prefill = await this._prefillToHidden(tokens, {
        ...opts,
        _trainingCapture: { layerIdx, stage: 'ffn_act', capture },
      });
      if (prefill.currentRecorder) {
        recordPrefillRecorderStats(this._state, prefill.currentRecorder);
        await prefill.currentRecorder.submitAndWait();
        await prefill.recordProfile(prefill.currentRecorder);
      } else {
        await getDevice().queue.onSubmittedWorkDone();
      }
      if (!activationTensor) {
        releaseBuffer(prefill.currentHiddenBuffer);
        throw new Error('native_lora_training_activation_not_captured.');
      }
      hiddenTensor = createTensor(
        prefill.currentHiddenBuffer,
        prefill.activationDtype,
        [prefill.numTokens, config.hiddenSize],
        `L${layerIdx}.native_lora_base_hidden`
      );
      this.resetToSeqLen(0);
      return {
        inputIds: tokens,
        layerIdx,
        module: 'down_proj',
        activation: activationTensor,
        baseHidden: hiddenTensor,
        dispose: releaseOwned,
      };
    } catch (error) {
      releaseOwned();
      this.resetToSeqLen(0);
      throw error;
    }
  }

export async function prefillWithEmbedding(prompt, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating && options.__internalGenerate !== true) {
      throw new Error('Generation already in progress');
    }
    assertIncrementalDecodeSupport(this._state, 'prefillWithEmbedding');
    const totalStart = performance.now();
    this._resetDecodeRuntimeState();
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    const opts = { ...resolvePrefillEmbeddingOptions(this._state, options), signal: options.signal };
    const tsirFixtureCfg = this._state.runtimeConfig?.shared?.harness?.tsirFixture ?? null;
    let result;
    try {
      beginPrefillDiagnostics(this._state, options, opts.executionPlan, tsirFixtureCfg);
      const prefillStartSeqLen = this._state.currentSeqLen;
      const inputStart = performance.now();
      const inputIds = this._resolvePromptOrInputIds(prompt, opts.useChatTemplate, 'prefillWithEmbedding', opts.inputIds);
      const inputMs = performance.now() - inputStart;
      if (opts.debug) {
        log.debug('Pipeline', `PrefillWithEmbedding: ${inputIds.length} tokens (mode=${opts.embeddingMode})`);
      }
      let prefillResult;
      const prefillStart = performance.now();
      try {
        prefillResult = await this._prefillToHidden(inputIds, {
          ...opts,
          _embeddingOnly: options.__skipStateSnapshot === true,
        });
      } catch (error) {
        if (shouldRetryWithFinitenessFallback(error)) {
          log.warn('Pipeline', `FinitenessGuard caught NaN/Inf during prefillWithEmbedding. Retrying with F32 precision.`);
          prefillResult = await this._retryWithPersistentFinitenessFallback(
            opts,
            'prefillWithEmbedding',
            1,
            () => this._prefillToHidden(inputIds, {
              ...opts,
              _embeddingOnly: options.__skipStateSnapshot === true,
            }),
            prefillStartSeqLen
          );
        } else {
          throw error;
        }
      }
      const prefillMs = performance.now() - prefillStart;

      const {
        numTokens,
        config,
        startPos,
        activationDtype,
        activationBytes,
        representation,
        currentRecorder,
        recordProfile,
        currentHiddenBuffer,
      } = prefillResult;

      // Ensure prefill work completes before readback.
      let submitWaitMs = 0;
      const submitWaitStart = performance.now();
      if (currentRecorder) {
        recordPrefillRecorderStats(this._state, currentRecorder);
        await currentRecorder.submitAndWait();
        await recordProfile(currentRecorder);
      } else {
        const device = getDevice();
        if (device) {
          await device.queue.onSubmittedWorkDone();
        }
      }
      submitWaitMs = performance.now() - submitWaitStart;

      if (!allowReadback('pipeline.prefill.embedding')) {
        throw new Error('GPU readback disabled; cannot return embedding');
      }

      let embedding;
      let tokenEmbeddings = null;
      let sequencePoolResult = null;
      let logits = null;
      let hiddenBytes = 0;
      let readbackMs = 0;
      let decodeHiddenMs = 0;
      let finalNormMs = 0;
      let extractMs = 0;
      let logitsMs = 0;
      try {
        if (options.__returnSequenceLogits === true) {
          const logitsStart = performance.now();
          logits = await computeLogits(
            currentHiddenBuffer,
            numTokens,
            getLogitsWeights(this._state),
            getLogitsConfig(this._state),
            this._state.useGPU,
            this._state.debugFlags,
            undefined,
            undefined,
            this._state.runtimeConfig.shared.debug.probes,
            { lastPositionOnly: false },
            this._state.operatorDiagnostics
          );
          logitsMs = performance.now() - logitsStart;
        }
        const hiddenSize = config.hiddenSize;
        hiddenBytes = numTokens * hiddenSize * activationBytes;
        const extractStart = performance.now();
        const extracted = await extractEmbeddingFromHiddenGPU({
          hiddenBuffer: currentHiddenBuffer,
          activationDtype,
          representation,
          numTokens,
          hiddenSize,
          embeddingMode: opts.embeddingMode,
          finalNorm: this._state.weights.get('final_norm'),
          finalNormBias: this._state.weights.get('final_norm_bias') ?? null,
          config,
          embeddingPostprocessor: this._state.embeddingPostprocessor,
          returnTokenEmbeddings: options.__returnTokenEmbeddings === true,
          sequencePooling: options.__sequencePooling ?? null,
          tokenIds: inputIds,
        });
        embedding = extracted.embedding;
        tokenEmbeddings = extracted.tokenEmbeddings;
        sequencePoolResult = {
          pooledEmbedding: extracted.pooledSequenceEmbedding,
          tokenMask: extracted.tokenMask,
          includedTokenCount: extracted.includedTokenCount,
        };
        extractMs = performance.now() - extractStart;
      } finally {
        releaseBuffer(currentHiddenBuffer);
      }

      this._state.currentSeqLen = startPos + numTokens;
      const phase = {
        totalMs: performance.now() - totalStart,
        inputMs,
        prefillMs,
        submitWaitMs,
        readbackMs,
        decodeHiddenMs,
        finalNormMs,
        extractMs,
        logitsMs,
        hiddenBytes,
        tokens: numTokens,
        activationDtype,
        prefillRecordMs: this._state.stats.prefillRecordMs ?? null,
        prefillRecordOps: this._state.stats.prefillRecordOps ?? null,
        prefillRecordPasses: this._state.stats.prefillRecordPasses ?? null,
        prefillRecordOpLabels: this._state.stats.prefillRecordOpLabels ?? null,
        prefillSubmitWaitMs: this._state.stats.prefillSubmitWaitMs ?? null,
        gpuPrefillMs: this._state.stats.gpuTimePrefillMs ?? null,
      };

      result = {
        seqLen: this._state.currentSeqLen,
        tokens: inputIds,
        embedding,
        tokenEmbeddings,
        pooledSequenceEmbedding: sequencePoolResult?.pooledEmbedding ?? null,
        tokenMask: sequencePoolResult?.tokenMask ?? null,
        includedTokenCount: sequencePoolResult?.includedTokenCount ?? 0,
        logits,
        embeddingMode: opts.embeddingMode,
        phase,
        linearAttention: options.__skipStateSnapshot ? null : await cloneLinearAttentionRuntime(this._state.linearAttentionRuntime),
      };
    } finally {
      closePrefillDiagnostics(this, opts);
    }
    return { ...result, cache: options.__skipStateSnapshot ? null : clonePrefillCache(this._state) };
  }

// Tokens per packed embedding prefill. Larger packs add latency without adding throughput.
const PACKED_EMBEDDING_TOKENS = 512;
const PACKED_EMBEDDING_OPTIONS = new Set(['signal', 'embeddingMode', 'useChatTemplate', 'profile', '__skipStateSnapshot']);

// Token budget of one packed embedding prefill, or 0 when this model, session or request
// must embed one sequence at a time.
export function resolvePackedEmbeddingTokens(state, opts) {
    const config = state.modelConfig;
    const fullAttentionOnly = config.slidingWindow == null
      && (config.layerTypes == null || config.layerTypes.every(type => type === 'full_attention'));
    if (state.useGPU !== true || opts.embeddingMode !== 'last' || config.mropeSection != null || !fullAttentionOnly || config.causalAttention === false || config.hyperConnections
      || opts.debug || state.kvCache?.layout !== 'contiguous' || state.convLayerStates?.size > 0
      || state.runtimeConfig.inference.session?.skipEmbeddingKVCacheWrites === true
      || state.runtimeConfig.shared?.debug?.probes?.length > 0) {
      return 0;
    }
    const kernelPath = opts.executionPlan?.kernelPath ?? null;
    for (let layer = 0; layer < config.numLayers; layer += 1) {
      const variant = kernelPath && getKernelPathAttentionVariant('prefill', layer, kernelPath);
      if (!variant || getKernelConfig('attention', variant).variantMetadata?.packedSequences !== true) return 0;
    }
    return Math.min(PACKED_EMBEDDING_TOKENS, state.kvCache.maxSeqLen);
  }

export function packedEmbeddingTokenBudget(options = {}) {
    const state = this._state;
    if (!state.isLoaded || Object.keys(options).some(key => options[key] != null && !PACKED_EMBEDDING_OPTIONS.has(key))) return 0;
    return resolvePackedEmbeddingTokens(state, resolvePrefillEmbeddingOptions(state, options));
  }

// Embeds several token sequences in one prefill, laid end to end. Each query attends only
// inside its own sequence, and rotary positions act through differences, so every
// sequence gets the result it would get alone.
export async function prefillPackedEmbeddings(sequences, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating) throw new Error('Generation already in progress');
    if (sequences.some(tokens => tokens.length === 0)) throw new Error('prefillPackedEmbeddings needs at least one token per sequence.');
    assertIncrementalDecodeSupport(this._state, 'prefillPackedEmbeddings');
    const totalStart = performance.now();
    this._resetDecodeRuntimeState();
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    const opts = { ...resolvePrefillEmbeddingOptions(this._state, options), signal: options.signal };
    const inputIds = sequences.flatMap(tokens => Array.from(tokens));
    const starts = new Uint32Array(inputIds.length);
    const sequenceEnds = [];
    let offset = 0;
    for (const tokens of sequences) {
      starts.fill(offset, offset, offset + tokens.length);
      offset += tokens.length;
      sequenceEnds.push(offset - 1);
    }
    const device = getDevice();
    const packedSequenceStarts = acquireBuffer(starts.byteLength, undefined, 'packed_sequence_starts');
    let hiddenBuffer = null;
    try {
      device.queue.writeBuffer(packedSequenceStarts, 0, starts);
      beginPrefillDiagnostics(this._state, options, opts.executionPlan);
      const { config, activationDtype, representation, currentRecorder, recordProfile, currentHiddenBuffer } =
        await this._prefillToHidden(inputIds, { ...opts, _embeddingOnly: true, _packedSequenceStarts: packedSequenceStarts });
      hiddenBuffer = currentHiddenBuffer;
      if (currentRecorder) {
        recordPrefillRecorderStats(this._state, currentRecorder);
        await currentRecorder.submitAndWait();
        await recordProfile(currentRecorder);
      } else {
        await device.queue.onSubmittedWorkDone();
      }
      if (!allowReadback('pipeline.prefill.embedding')) {
        throw new Error('GPU readback disabled; cannot return embedding');
      }
      const { embedding } = await extractEmbeddingFromHiddenGPU({
        hiddenBuffer,
        activationDtype,
        representation,
        numTokens: inputIds.length,
        hiddenSize: config.hiddenSize,
        embeddingMode: opts.embeddingMode,
        finalNorm: this._state.weights.get('final_norm'),
        finalNormBias: this._state.weights.get('final_norm_bias') ?? null,
        config,
        embeddingPostprocessor: this._state.embeddingPostprocessor,
        sequenceEnds,
      });
      const width = embedding.length / sequences.length;
      const phase = {
        totalMs: performance.now() - totalStart,
        tokens: inputIds.length,
        packedSequences: sequences.length,
        activationDtype,
        gpuPrefillMs: this._state.stats.gpuTimePrefillMs ?? null,
      };
      return sequences.map((tokens, row) => ({
        embedding: embedding.slice(row * width, (row + 1) * width),
        tokens,
        seqLen: tokens.length,
        embeddingMode: opts.embeddingMode,
        phase,
      }));
    } finally {
      if (hiddenBuffer) releaseBuffer(hiddenBuffer);
      releaseBuffer(packedSequenceStarts);
      closePrefillDiagnostics(this, opts);
    }
  }

export async function prefillWithLogits(prompt, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating && options.__internalGenerate !== true) {
      throw new Error('Generation already in progress');
    }
    assertIncrementalDecodeSupport(this._state, 'prefillWithLogits');
    const totalStart = performance.now();
    this._resetDecodeRuntimeState();
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    const opts = resolvePrefillOptions(this._state, options);
    // Inside an open diagnostic sequence the prefill records into that session.
    const inSequence = markDiagnosticSequenceStep(this._state, 'prefill', options);
    let result;
    try {
      if (!inSequence) beginPrefillDiagnostics(this._state, options, opts.executionPlan);
      const { inputIds, logits, phase: prefillPhase } = await this._prefillPromptToLogits(prompt, opts, 'prefillWithLogits');

      result = {
        seqLen: this._state.currentSeqLen,
        tokens: inputIds,
        logits,
        phase: {
          ...(prefillPhase ?? {}),
          totalMs: performance.now() - totalStart,
        },
        linearAttention: await cloneLinearAttentionRuntime(this._state.linearAttentionRuntime),
      };
    } finally {
      if (inSequence) this._closeFinitenessFallbackWindow(opts);
      else closePrefillDiagnostics(this, opts);
    }
    return { ...result, cache: clonePrefillCache(this._state) };
  }

export async function prefillWithTokenLogits(prompt, tokenIds, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating && options.__internalGenerate !== true) {
      throw new Error('Generation already in progress');
    }
    assertIncrementalDecodeSupport(this._state, 'prefillWithTokenLogits');
    const totalStart = performance.now();
    const selectedTokenIds = normalizeSelectedLogitTokenIds(
      tokenIds,
      this._state.modelConfig.vocabSize,
      'prefillWithTokenLogits.tokenIds'
    );
    this._resetDecodeRuntimeState();
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    const opts = resolvePrefillOptions(this._state, options);
    opts._selectedLogitTokenIds = selectedTokenIds;
    try {
      beginPrefillDiagnostics(this._state, options, opts.executionPlan);
      const { inputIds, logits, phase: prefillPhase } = await this._prefillPromptToLogits(prompt, opts, 'prefillWithTokenLogits');
      const logitsByTokenId = {};
      for (let index = 0; index < selectedTokenIds.length; index += 1) {
        logitsByTokenId[selectedTokenIds[index]] = logits[index];
      }
      return {
        seqLen: this._state.currentSeqLen,
        tokens: inputIds,
        tokenIds: selectedTokenIds,
        logits,
        logitsByTokenId,
        phase: {
          ...(prefillPhase ?? {}),
          totalMs: performance.now() - totalStart,
          selectedTokenCount: selectedTokenIds.length,
        },
      };
    } finally {
      closePrefillDiagnostics(this, opts);
    }
  }

export async function prefillWithTokenLogitsFromKV(prefix, prompt, tokenIds, options = {}) {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating && options.__internalGenerate !== true) {
      throw new Error('Generation already in progress');
    }
    assertIncrementalDecodeSupport(this._state, 'prefillWithTokenLogitsFromKV');
    const totalStart = performance.now();
    if (!prefix || typeof prefix !== 'object' || !prefix.cache) {
      throw new Error('prefillWithTokenLogitsFromKV.prefix must be a KV cache snapshot.');
    }
    if (!Number.isInteger(prefix.seqLen) || prefix.seqLen < 0) {
      throw new Error('prefillWithTokenLogitsFromKV.prefix.seqLen must be a non-negative integer.');
    }
    if (!Array.isArray(prefix.tokens)) {
      throw new Error('prefillWithTokenLogitsFromKV.prefix.tokens must be an array.');
    }
    const selectedTokenIds = normalizeSelectedLogitTokenIds(
      tokenIds,
      this._state.modelConfig.vocabSize,
      'prefillWithTokenLogitsFromKV.tokenIds'
    );

    applyKVSnapshot(this._state, prefix);
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    this._state.decodeRing?.reset();

    const opts = resolvePrefillOptions(this._state, options);
    opts._selectedLogitTokenIds = selectedTokenIds;
    try {
      beginPrefillDiagnostics(this._state, options, opts.executionPlan);
      const { inputIds, logits, phase: prefillPhase } = await this._prefillPromptToLogits(prompt, opts, 'prefillWithTokenLogitsFromKV');
      const logitsByTokenId = {};
      for (let index = 0; index < selectedTokenIds.length; index += 1) {
        logitsByTokenId[selectedTokenIds[index]] = logits[index];
      }
      return {
        seqLen: this._state.currentSeqLen,
        prefixTokens: prefix.tokens,
        tokens: inputIds,
        tokenIds: selectedTokenIds,
        logits,
        logitsByTokenId,
        phase: {
          ...(prefillPhase ?? {}),
          totalMs: performance.now() - totalStart,
          selectedTokenCount: selectedTokenIds.length,
          prefixTokens: prefix.tokens.length,
        },
      };
    } finally {
      closePrefillDiagnostics(this, opts);
    }
  }

export async function* generateWithPrefixKV(prefix, prompt, options = {}, emissionMode = 'text') {
    if (!this._state.isLoaded) throw new Error('Model not loaded');
    if (this._state.isGenerating) throw new Error('Generation already in progress');
    assertIncrementalDecodeSupport(this._state, 'generateWithPrefixKV');

    validateCallTimeOptions(options);

    // Apply snapshot
    applyKVSnapshot(this._state, prefix);

    this._state.isGenerating = true;
    this._resetDecodeRuntimeState();
    this._state.decodeStepCount = 0;
    resetActiveExecutionPlan(this._state);
    delete this._state.stats.outputUsage;
    this._state.stats.gpuTimePrefillMs = undefined;
    this._state.stats.gpuTimeDecodeMs = undefined;
    this._state.stats.prefillProfileSteps = [];
    this._state.decodeRing?.reset();
    this._state.stats.decodeRecordMs = 0;
    this._state.stats.decodeRecordOps = 0;
    this._state.stats.decodeRecordPasses = 0;
    this._state.stats.decodeRecordOpLabels = {};
    this._state.stats.decodeSubmitWaitMs = 0;
    this._state.stats.decodeReadbackWaitMs = 0;
    this._state.stats.decodeReadbackMapWaitMs = 0;
    this._state.stats.decodeReadbackCleanupMs = 0;
    this._state.stats.decodeReadbackCopyMs = 0;
    this._state.stats.prefillRecordMs = 0;
    this._state.stats.prefillRecordOps = 0;
    this._state.stats.prefillRecordPasses = 0;
    this._state.stats.prefillRecordOpLabels = {};
    this._state.stats.prefillSubmitWaitMs = 0;
    this._state.stats.ttftMs = 0;
    this._state.stats.stopReason = null;
    this._state.stats.stopTokenId = null;
    this._state.stats.prefillTokens = 0;
    this._state.stats.tokensGenerated = 0;
    this._state.stats.decodeTokens = 0;
    this._state.stats.prefillTimeMs = 0;
    this._state.stats.decodeTimeMs = 0;
    this._state.stats.totalTimeMs = 0;
    const startTime = performance.now();
    let generatedIds = [];
    let promptTokenCount = 0;

    const opts = resolveGenerateOptions(this._state, options);

    try {
      const processedPrompt = resolvePromptInput(this._state, prompt, opts.useChatTemplate, 'generateWithPrefixKV');

      const inputIds = this._state.tokenizer.encode(processedPrompt);
      this._assertTokenIdsInRange(inputIds, 'generateWithPrefixKV.encode');
      generatedIds = [...prefix.tokens, ...inputIds];
      promptTokenCount = opts.promptTokenCount = generatedIds.length;
      this._state.stats.prefillTokens = inputIds.length;

      const prefillStart = performance.now();
      const prefillLogits = await this._prefill(inputIds, opts);
      this._state.stats.prefillTimeMs = performance.now() - prefillStart;

      applyRepetitionPenalty(prefillLogits, generatedIds, opts.repetitionPenalty, opts.repetitionPenaltyWindow);
      applyPresencePenalty(prefillLogits, generatedIds, opts.presencePenalty, opts.repetitionPenaltyWindow);
      const padTokenId = this._state.tokenizer?.getSpecialTokens?.()?.pad;
      const firstToken = sample(prefillLogits, {
        temperature: opts.temperature,
        topP: opts.topP,
        topK: opts.topK,
        padTokenId,
        seed: opts.seed,
        suppressTokenIds: opts.suppressTokenIds,
      });

      const decodeRuntime = {
        emitMode: emissionMode,
        stopTokenIds: this._state.modelConfig.stopTokenIds,
        eosToken: this._state.tokenizer.getSpecialTokens?.()?.eos,
        stopSequenceStart: promptTokenCount,
        decodeToken: (tokenId) => this._state.tokenizer.decode([tokenId], true, false),
        logBatchPath: false,
      };
      generatedIds.push(firstToken);
      this._state.stats.ttftMs = performance.now() - startTime;
      const firstText = resolveTokenText(
        this._state.tokenizer,
        [firstToken],
        `[${firstToken}]`,
        (tokens) => this._state.tokenizer?.decode?.(tokens, true, false),
        (tokens) => this._state.tokenizer?.decode?.(tokens, false, false)
      );
      yield emissionMode === 'token' ? firstToken : firstText;
      if (options.onToken) options.onToken(firstToken, firstText);

      if (options.signal?.aborted || this._shouldStopAfterAppendedToken(generatedIds, firstToken, opts, decodeRuntime)) {
        this._recordStopReason(options.signal?.aborted ? 'aborted'
          : isStopToken(firstToken, decodeRuntime.stopTokenIds, decodeRuntime.eosToken) ? 'stop-token' : 'stop-sequence',
          options.signal?.aborted ? null : firstToken);
        this._state.stats.decodeTimeMs = 0;
        this._state.stats.tokensGenerated = 1;
        this._state.stats.decodeTokens = 0;
      } else {
        yield* this._runDecodeLoop(generatedIds, opts, options, decodeRuntime);
      }
      this._state.stats.totalTimeMs = performance.now() - startTime;
    } finally {
      settleGenerationStats(this._state.stats, startTime,
        Math.max(0, generatedIds.length - promptTokenCount), options.signal?.aborted === true);
      this._state.stats.batching = { ...this._state.batchingStats };
      this._closeFinitenessFallbackWindow(opts);
      resetActiveExecutionPlan(this._state);
      this._state.isGenerating = false;
    }
  }
