import { getDevice } from "../../../../../gpu/device.js";
import { generationContextInput, prepareGenerationContextPrefill, finishGenerationContext } from "../session/sequence-state.js";
import { releaseBuffer } from "../../../../../memory/buffer-pool.js";
import { log } from "../../../../../debug/index.js";
import { readPrefillExpertCounters } from "../../expert-loading-stats.js";
import { assertPromptFitsContext, resolveEffectivePrefillTokenChunkSize } from "./prefill-policy.js";
import { yieldPrefillBoundary } from "./prefill-scheduling-policy.js";
import { snapshotPrefillPhase } from "./prefill-observation.js";
import { recordPrefillRecorderStats } from "../session/text.js";

export async function _commitPrefillHiddenChunk(prefillResult) {
    const {
      numTokens,
      startPos,
      currentRecorder,
      recordProfile,
      currentHiddenBuffer,
    } = prefillResult;

    try {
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
      this._state.currentSeqLen = startPos + numTokens;
    } finally {
      releaseBuffer(currentHiddenBuffer);
    }
  }

// Prefills and commits every token chunk of inputIds except the last, under the session's
// prefillTokenChunkSize or prefillChunkWork (and, for fixed-loop models, the sliding-window cap), and returns
// the last chunk for the caller's final call. A prompt that fits one chunk is returned whole.
async function prefillLeadingTokenChunks(generator, inputIds, opts) {
    assertPromptFitsContext(generator._state, inputIds.length);
    const initialChunkSize = generator._resolvePrefillTokenChunkSize(inputIds, opts);
    if (initialChunkSize === null) {
      return inputIds;
    }

    // Only the final chunk reaches the LM head, so it must hold every requested trailing row.
    const trailingRows = opts?._trailingLogitRows ?? 1;
    if (trailingRows > initialChunkSize) {
      throw new Error(
        `Prefill needs logits for ${trailingRows} trailing rows but inference.session.prefillTokenChunkSize is ${initialChunkSize}.`
      );
    }
    for (let offset = 0, end = 0; offset < inputIds.length; offset = end) {
      const remaining = inputIds.length - offset;
      const dynamicChunk = generator._resolvePrefillTokenChunkSize(inputIds.slice(offset), opts);
      const chunkSize = dynamicChunk === null ? remaining : Math.max(dynamicChunk, trailingRows);
      end = Math.min(offset + chunkSize, inputIds.length);
      if (end < inputIds.length && inputIds.length - end < trailingRows) end = inputIds.length - trailingRows;
      const chunk = inputIds.slice(offset, end);
      if (end === inputIds.length) {
        return chunk;
      }
      const prefillResult = await generator._prefillToHidden(chunk, opts);
      await generator._commitPrefillHiddenChunk(prefillResult);
      if (typeof opts?.onPrefillChunkBoundary === 'function') {
        const policy = generator._state.prefillSchedulingPolicy ?? null;
        await opts.onPrefillChunkBoundary({
          kind: 'token-chunk',
          tokenOffset: end,
          totalTokens: inputIds.length,
          chunkTokens: chunk.length,
          policyId: policy?.id ?? 'default',
          yieldBetweenChunks: policy?.yieldBetweenChunks ?? 'none',
        });
      }
      await yieldPrefillBoundary(generator._state.prefillSchedulingPolicy?.yieldBetweenChunks ?? 'none', opts?.signal);
    }
    return inputIds;
  }

export async function _prefillInputIdsToLogits(inputIds, opts) {
    return this._prefill(await prefillLeadingTokenChunks(this, inputIds, opts), opts);
  }

// The chunked prefill of _prefillInputIdsToLogits, ending in hidden states instead of logits.
export async function _prefillInputIdsToHidden(inputIds, opts) {
    return this._prefillToHidden(await prefillLeadingTokenChunks(this, inputIds, opts), opts);
  }

export async function _prefillPromptToLogits(prompt, opts, contextLabel) {
    const inputStart = performance.now();
    const inputIds = this._resolvePromptOrInputIds(prompt, opts.useChatTemplate, contextLabel, opts.inputIds, opts.thinking);
    assertPromptFitsContext(this._state, generationContextInput(this._state, inputIds).length);
    opts._onPrefillStart?.();
    const prefillStartSeqLen = this._state.currentSeqLen;
    const inputMs = performance.now() - inputStart;
    if (opts.debug) {
      log.debug('Pipeline', `${contextLabel}: ${inputIds.length} tokens`);
    }
    const loader = this._state.dopplerLoader;
    const routed = this._state.runtimeConfig?.shared?.debug?.profiler?.enabled === true
      ? loader?.getRoutedExpertPolicy?.() : null;
    const before = routed?.enabled ? readPrefillExpertCounters(loader) : null;
    let logits;
    const prefillStart = performance.now();
    const runPrefill = async () => {
      const computedIds = generationContextInput(this._state, inputIds);
      const checkpoint = await prepareGenerationContextPrefill(this, prompt, inputIds, opts);
      return this._prefillInputIdsToLogits(checkpoint === null ? computedIds : inputIds.slice(checkpoint), opts);
    };
    try {
      logits = await runPrefill();
    } catch (error) {
      if (!this._shouldUseFinitenessFallback(error, contextLabel)) {
        throw error;
      }
      await finishGenerationContext(this._state, [], false);
      log.warn('Pipeline', `FinitenessGuard caught NaN/Inf during ${contextLabel}. Retrying with F32 precision.`);
      logits = await this._retryWithPersistentFinitenessFallback(
        opts,
        contextLabel,
        opts.maxTokens ?? 1,
        runPrefill,
        opts.generationContext ? 0 : prefillStartSeqLen
      );
    }
    const prefillMs = performance.now() - prefillStart;
    if (before) {
      const after = readPrefillExpertCounters(loader);
      const deltas = Object.fromEntries(Object.entries(after).map(([key, value]) =>
        [key, value === null ? null : value - (before[key] ?? 0)]));
      log.info('Perf', 'Routed prefill', {
        inputMs, prefillMs, promptTokens: inputIds.length,
        computedTokens: this._state.stats.prefillComputedTokens,
        reusedTokens: this._state.stats.reusedPrefixTokens,
        tokenChunkLimit: resolveEffectivePrefillTokenChunkSize(this._state) ?? null,
        routeChunkLimit: routed.routeChunkTokens,
        ...deltas,
      });
    }
    return { inputIds, logits, phase: snapshotPrefillPhase(this._state.stats, {
      inputMs, prefillMs, tokens: inputIds.length,
    }) };
  }

export async function _prefillToHidden(inputIds, opts) {
    // Internal-only: reuse the main prefill implementation but stop before logits.
    return this._prefill(inputIds, { ...opts, _returnHidden: true });
  }
