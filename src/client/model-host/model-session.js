import {
  RERANK_EVIDENCE_SCHEMA, hashEvidenceValue, normalizeSha256Identity,
  buildGenerationBackendIdentity, buildResolutionIdentity,
  buildGenerationEvidence, buildEmbeddingEvidence, snapshotModelEvidenceStats,
} from './model-evidence.js';
import { getKernelCapabilities } from '../../gpu/device.js';
import { createActivationTrace } from '../../debug/activation-trace.js';
import { resolveActivityCapture } from '../../debug/activity-trace.js';
import { DOPPLER_VERSION } from '../../version.js';
import { createGenerationOutputDecoder, decodeGenerationOutput } from '../../inference/generation-output.js';
import { formatChatMessages } from "../../inference/pipelines/text/generator/request/chat-format.js";
import { applyChatTemplate } from "../../inference/pipelines/text/initialization/init-chat-templates.js";
import { resolveTextGenerationRequest, generationRequestEvidence } from "../../inference/pipelines/text/generator/request/generation-request.js";
import { estimateGenerationContextMinimumBytes } from "../../inference/pipelines/text/generator/session/sequence-state.js";
import { scopePipelineShaders, runPipelineOperation } from '../../inference/pipelines/shader-scoped-pipeline.js';
import { collectModelRerankScores } from '../runtime/model-rerank.js';
import { scoreModelChoices } from '../../inference/choice-scoring.js';
import { snapshotChoiceScoringRequest } from '../../config/choice-scoring.js';
import { scoreTargetSequence } from '../../inference/target-sequence-scoring.js';
import { snapshotTargetSequenceScoringRequest } from '../../config/target-sequence-scoring.js';
import {
  MODEL_INSPECTION_RECEIPT_SCHEMA, aggregateWordPerplexity, buildComparisonFingerprint,
  buildInspectionTokenRecord, buildInspectionTokenRecords, listObservationPolicies, resolveObservationPolicy,
} from '../inspection.js';
import { projectLayerOutputs } from './layer-projection.js';
import {
  activateLoRAFromTrainingOutputForPipeline, activatePreparedLoRAForPipeline,
  getActiveLoRAForPipeline, getActiveLoRAIdentityForPipeline,
  loadLoRAAdapterForPipeline, prepareLoRAAdapterForPipeline, unloadLoRAAdapterForPipeline,
} from '../runtime/lora.js';
import {
  assertArtifactVariantAllowed, assertExecutionMayStart, assertUnreceiptedExecutionAllowed, resolveResolutionPolicy,
} from '../runtime/resolution-policy.js';

export function assertSupportedGenerationOptions(options = {}) {
  if (Array.isArray(options?.stopTokens) && options.stopTokens.length > 0) {
    throw new Error('Doppler generate options do not support stopTokens on this surface. Use stopSequences instead.');
  }
}

function countTokens(pipeline, text) {
  if (!text || typeof text !== 'string') return 0;
  try { return pipeline?.tokenizer?.encode(text)?.length ?? 0; } catch { return 0; }
}

function tokenizeText(pipeline, text) {
  if (typeof text !== 'string') {
    throw new Error('Doppler advanced.tokenizeText requires a string.');
  }
  if (!pipeline?.tokenizer || typeof pipeline.tokenizer.encode !== 'function') {
    throw new Error('Loaded Doppler pipeline does not expose tokenizer.encode().');
  }
  const tokenIds = pipeline.tokenizer.encode(text);
  if (!Array.isArray(tokenIds) && !ArrayBuffer.isView(tokenIds)) {
    throw new Error('Loaded Doppler tokenizer.encode() must return token IDs.');
  }
  return Array.from(tokenIds);
}

function tokenizePrompt(pipeline, prompt, options = {}) {
  if (!pipeline?.tokenizer || typeof pipeline.tokenizer.encode !== 'function') {
    throw new Error('Loaded Doppler pipeline does not expose tokenizer.encode().');
  }
  const templateEnabled = options.useChatTemplate === true
    && pipeline?.manifest?.inference?.chatTemplate?.enabled !== false;
  const templateType = templateEnabled
    ? (pipeline?.manifest?.inference?.chatTemplate?.type ?? null)
    : null;
  let text;
  if (typeof prompt === 'string') {
    text = templateType
      ? applyChatTemplate(prompt, templateType, pipeline.modelConfig?.chatTemplateThinking === true ? { thinking: true } : undefined)
      : prompt;
  } else {
    const messages = Array.isArray(prompt) ? prompt : prompt?.messages;
    if (!Array.isArray(messages)) throw new Error('Doppler advanced.tokenizePrompt requires text or chat messages.');
    text = formatChatMessages(messages, templateType, pipeline.modelConfig?.chatTemplateThinking === true ? { thinking: true } : undefined);
  }
  return Array.from(pipeline.tokenizer.encode(text));
}

function resolveChatPromptForUsage(pipeline, messages) {
  const templateType = pipeline?.manifest?.inference?.chatTemplate?.enabled === false
    ? null
    : (pipeline?.manifest?.inference?.chatTemplate?.type ?? null);
  try {
    return formatChatMessages(messages, templateType);
  } catch {
    return messages.map((message) => String(message?.content ?? '')).join('\n');
  }
}

async function collectText(iterable) {
  let output = '';
  for await (const token of iterable) {
    output += token;
  }
  return output;
}

function resolveGenerationConfigEvidence(request, options) {
  let logitMaskIdentity;
  if (options.logitMaskFn != null) {
    const identity = options.logitMaskIdentity;
    if (typeof options.logitMaskFn !== 'function' || !identity || typeof identity.id !== 'string' || !identity.id.trim()
      || !/^sha256:[a-f0-9]{64}$/.test(identity.contentDigest || '')) {
      throw new Error('Generation evidence for logitMaskFn requires logitMaskIdentity with id and SHA-256 contentDigest.');
    }
    logitMaskIdentity = { id: identity.id, contentDigest: identity.contentDigest };
  } else if (options.logitMaskIdentity != null) {
    throw new Error('logitMaskIdentity requires an executed logitMaskFn.');
  }
  return Object.freeze({
    ...generationRequestEvidence(request),
    ...(logitMaskIdentity ? { logitMaskIdentity: Object.freeze(logitMaskIdentity) } : {}),
  });
}

function outputStopTokens(pipeline) {
  return [...(pipeline.modelConfig?.stopTokenIds ?? []), pipeline.tokenizer?.getSpecialTokens?.()?.eos]
    .filter(Number.isSafeInteger);
}

function decodeGeneratedTokens(pipeline, tokenIds, inputTokenIds, generation) {
  if (!pipeline?.tokenizer || typeof pipeline.tokenizer.decode !== 'function') {
    throw new Error('Loaded Doppler pipeline does not expose tokenizer.decode().');
  }
  return decodeGenerationOutput(pipeline.tokenizer, pipeline.modelConfig?.reasoningOutput,
    outputStopTokens(pipeline), tokenIds, true, pipeline.getStats?.()?.stopReason,
    { promptTokenIds: inputTokenIds, inkling2Chat: pipeline.modelConfig?.chatTemplateType === 'inkling2' && generation.useChatTemplate && !generation.inputIds });
}

function resolveInspectionBrowserIdentity() {
  const navigatorValue = globalThis.navigator;
  return {
    userAgent: navigatorValue?.userAgent ?? '',
    platform: navigatorValue?.platform ?? '',
    language: navigatorValue?.language ?? '',
  };
}

function resolveTokenizerContract(pipeline) {
  const contract = pipeline?.manifest?.tokenizer;
  if (!contract || typeof contract !== 'object' || Array.isArray(contract)) {
    throw new Error('Loaded Doppler manifest does not expose tokenizer identity.');
  }
  return contract;
}

function resolveInspectionGenerationOptions(options, policy) {
  const generation = options?.generation ?? {};
  if (!generation || typeof generation !== 'object' || Array.isArray(generation)) {
    throw new Error('Doppler inspection generation options must be an object.');
  }
  for (const field of ['onToken', 'onLogits', 'profile', 'disableCommandBatching', '__activationTrace']) {
    if (Object.prototype.hasOwnProperty.call(generation, field)) {
      throw new Error(`Doppler inspection owns generation.${field} through its observation policy.`);
    }
  }
  if (Object.prototype.hasOwnProperty.call(generation, 'inputIds')) {
    throw new Error('Doppler inspection takes exact prefix tokens as options.inputTokenIds, not generation.inputIds.');
  }
  const resolved = { ...generation };
  if (policy.modifiesExecution) {
    resolved.disableCommandBatching = true;
  }
  if (policy.gpuTimestampQueries) {
    resolved.profile = true;
  }
  return resolved;
}

function resolveInspectionInputTokenIds(value) {
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error('Doppler inspection inputTokenIds must be a non-empty array of token IDs.');
  }
  return value.map((tokenId, index) => {
    if (!Number.isSafeInteger(tokenId) || tokenId < 0) {
      throw new Error(`Doppler inspection inputTokenIds[${index}] must be a non-negative safe integer.`);
    }
    return tokenId;
  });
}

function sameTokenIds(left, right) {
  return Array.isArray(left) && left.length === right.length && left.every((tokenId, index) => tokenId === right[index]);
}

function assertActiveAdapterUnchanged(pipeline, expected) {
  const observed = getActiveLoRAIdentityForPipeline(pipeline);
  if ((observed?.digest ?? null) !== (expected?.digest ?? null)) {
    throw new Error('Active LoRA adapter changed during Doppler execution.');
  }
}

export function createModelHandle(pipeline, resolved) {
  pipeline = scopePipelineShaders(pipeline);
  let expertStatsClosed = false;
  const resolutionPolicy = resolveResolutionPolicy(resolved.resolutionPolicy);
  assertArtifactVariantAllowed(resolutionPolicy, resolved.manifestHash);
  const assertRaw = (apiName) => assertUnreceiptedExecutionAllowed(
    resolutionPolicy,
    `Doppler model.${apiName}()`
  );

  // Inspection also needs the exact token IDs the pipeline prefilled; public
  // generation evidence keeps its existing shape.
  async function runEvidenceGeneration(prompt, options = {}) {
    assertSupportedGenerationOptions(options);
    const executionOptions = resolveTextGenerationRequest(options, pipeline.runtimeConfig, pipeline.modelConfig);
    const generationConfig = resolveGenerationConfigEvidence(executionOptions, options);
    return runPipelineOperation(pipeline, async (pipeline) => {
      assertExecutionMayStart(resolutionPolicy);
      const activeAdapter = getActiveLoRAIdentityForPipeline(pipeline);
      const result = await pipeline.generateTokenIds(prompt, executionOptions);
      const inputTokenIds = Array.isArray(result?.inputTokenIds) ? Array.from(result.inputTokenIds, Number) : null;
      const tokenIds = Array.from(result?.tokenIds || [], Number);
      const outputText = decodeGeneratedTokens(pipeline, tokenIds, inputTokenIds, executionOptions);
      const stats = result?.stats || pipeline.getStats?.() || null;
      const kernelCapabilities = typeof pipeline.getKernelCapabilities === 'function'
        ? pipeline.getKernelCapabilities()
        : getKernelCapabilities();
      const backendIdentity = buildGenerationBackendIdentity({
        deviceInfo: kernelCapabilities?.adapterInfo || null,
        kernelCapabilities,
        stats,
      });
      assertActiveAdapterUnchanged(pipeline, activeAdapter);
      const evidence = await buildGenerationEvidence({
        outputText,
        tokenIds,
        generationConfig,
        logicalModelId: resolved.logicalModelId ?? resolved.modelId,
        modelId: resolved.modelId,
        manifestHash: resolved.manifestHash || null,
        resolvedRuntimeSessionId: pipeline.resolvedRuntimeSession?.id ?? null,
        activeAdapter,
        backendIdentity,
        stats,
        resolutionPolicy,
      });
      const artifact = pipeline.revocationIdentity;
      if (artifact?.artifactVariantId === evidence.resolution.resolvedArtifactVariantId) {
        evidence.loadedArtifact = artifact;
      }
      return { evidence, inputTokenIds };
    }, executionOptions.signal);
  }

  async function generateWithEvidence(prompt, options = {}) {
    return (await runEvidenceGeneration(prompt, options)).evidence;
  }

  async function embedWithEvidence(prompt, options = {}) {
    return runPipelineOperation(pipeline, async (pipeline) => {
      assertExecutionMayStart(resolutionPolicy);
      const activeAdapter = getActiveLoRAIdentityForPipeline(pipeline);
      const result = await pipeline.embed(prompt, options);
      const stats = pipeline.getStats?.() || null;
      const kernelCapabilities = typeof pipeline.getKernelCapabilities === 'function'
        ? pipeline.getKernelCapabilities()
        : getKernelCapabilities();
      const backendIdentity = buildGenerationBackendIdentity({
        deviceInfo: kernelCapabilities?.adapterInfo || null,
        kernelCapabilities,
        stats,
      });
      assertActiveAdapterUnchanged(pipeline, activeAdapter);
      return buildEmbeddingEvidence({
        prompt,
        result,
        logicalModelId: resolved.logicalModelId ?? resolved.modelId,
        modelId: resolved.modelId,
        manifestHash: resolved.manifestHash || null,
        resolvedRuntimeSessionId: pipeline.resolvedRuntimeSession?.id ?? null,
        activeAdapter,
        backendIdentity,
        stats,
        resolutionPolicy,
      });
    }, options.signal);
  }

  async function rerankWithEvidence(query, documents, options = {}) {
    documents = Array.isArray(documents) ? [...documents] : documents;
    options = { ...options };
    return runPipelineOperation(pipeline, async (pipeline) => {
      assertExecutionMayStart(resolutionPolicy);
      const activeAdapter = getActiveLoRAIdentityForPipeline(pipeline);
      const { normalizedQuery, normalizedDocuments, scores, ranking } = await collectModelRerankScores(
        pipeline, query, documents, options
      );
      const stats = pipeline.getStats?.() || null;
      const kernelCapabilities = typeof pipeline.getKernelCapabilities === 'function'
        ? pipeline.getKernelCapabilities()
        : getKernelCapabilities();
      const backendIdentity = buildGenerationBackendIdentity({
        deviceInfo: kernelCapabilities?.adapterInfo || null,
        kernelCapabilities,
        stats,
      });
      assertActiveAdapterUnchanged(pipeline, activeAdapter);
      const identity = await buildResolutionIdentity({
        logicalModelId: resolved.logicalModelId ?? resolved.modelId,
        modelId: resolved.modelId,
        manifestHash: resolved.manifestHash || null,
        resolvedRuntimeSessionId: pipeline.resolvedRuntimeSession?.id ?? null,
        activeAdapter,
        backendIdentity,
        resolutionPolicy,
      });
      return {
        schema: RERANK_EVIDENCE_SCHEMA,
        query: normalizedQuery,
        documents: normalizedDocuments,
        scores,
        ranking,
        inputHash: hashEvidenceValue({ query: normalizedQuery, documents: normalizedDocuments }),
        outputHash: hashEvidenceValue({ scores, ranking }),
        resolution: identity.resolution,
        executionIdentity: identity.executionIdentity,
        backendIdentity,
        backendIdentityHash: hashEvidenceValue(backendIdentity),
        stats: snapshotModelEvidenceStats(stats),
      };
    }, options.signal);
  }

  const handle = {
    get supportsGenerationContext() {
      try { assertRaw('createGenerationContext'); }
      catch { return false; }
      return pipeline.supportsGenerationContext === true;
    },
    get generationContextMinimumBytes() {
      return estimateGenerationContextMinimumBytes(pipeline);
    },
    createGenerationContext(options) {
      assertRaw('createGenerationContext');
      return pipeline.createGenerationContext(options);
    },
    generate(prompt, options = {}) {
      assertRaw('generate');
      assertSupportedGenerationOptions(options);
      return pipeline.generate(prompt, options);
    },
    async generateText(prompt, options = {}) {
      assertRaw('generateText');
      assertSupportedGenerationOptions(options);
      return collectText(pipeline.generate(prompt, options));
    },
    generateWithEvidence,
    chat(messages, options = {}) {
      assertRaw('chat');
      assertSupportedGenerationOptions(options);
      return pipeline.generate(messages, options);
    },
    async chatText(messages, options = {}) {
      assertSupportedGenerationOptions(options);
      const evidence = await generateWithEvidence(messages, options);
      const content = evidence.outputText;
      const promptText = resolveChatPromptForUsage(pipeline, messages);
      const promptTokens = countTokens(pipeline, promptText);
      const completionTokens = evidence.tokenIds.length;
      return {
        content,
        usage: {
          promptTokens,
          completionTokens,
          totalTokens: promptTokens + completionTokens,
        },
        evidence,
      };
    },
    async embed(prompt, options = {}) {
      assertRaw('embed');
      return pipeline.embed(prompt, options);
    },
    embedWithEvidence,
    async embedBatch(prompts, options = {}) {
      assertRaw('embedBatch');
      return pipeline.embedBatch(prompts, options);
    },
    rerankWithEvidence,
    scoreChoices(request, control = {}) {
      assertRaw('scoreChoices');
      const snapshot = snapshotChoiceScoringRequest(request);
      return runPipelineOperation(pipeline, async current => {
        const activeAdapter = getActiveLoRAIdentityForPipeline(current);
        const result = await scoreModelChoices(current, snapshot, control);
        assertActiveAdapterUnchanged(current, activeAdapter);
        return result;
      }, control.signal);
    },
    scoreTargetSequence(request, control = {}) {
      assertRaw('scoreTargetSequence');
      const snapshot = snapshotTargetSequenceScoringRequest(request);
      return runPipelineOperation(pipeline, async current => {
        const activeAdapter = getActiveLoRAIdentityForPipeline(current);
        const result = await scoreTargetSequence(current, snapshot, control);
        assertActiveAdapterUnchanged(current, activeAdapter);
        return result;
      }, control.signal);
    },
    async encodeSequence(sequence, options = {}) {
      assertRaw('encodeSequence');
      return pipeline.encodeSequence(sequence, options);
    },
    async embedImage(args = {}) {
      assertRaw('embedImage');
      return pipeline.embedImage(args);
    },
    async embedAudio(args = {}) {
      assertRaw('embedAudio');
      return pipeline.embedAudio(args);
    },
    async transcribeImage(args = {}) {
      assertRaw('transcribeImage');
      return pipeline.transcribeImage(args);
    },
    async transcribeAudio(args = {}) {
      assertRaw('transcribeAudio');
      return pipeline.transcribeAudio(args);
    },
    async transcribeVideo(args = {}) {
      assertRaw('transcribeVideo');
      return pipeline.transcribeVideo(args);
    },
    get supportsEmbedding() {
      return pipeline.manifest?.modelType === 'embedding'
        || pipeline.manifest?.inference?.supportsEmbedding === true;
    },
    get supportsRerank() {
      return pipeline.manifest?.inference?.supportsRerank === true;
    },
    get supportsSequence() {
      return pipeline.manifest?.inference?.supportsSequence === true;
    },
    get supportsTranscription() {
      return pipeline.manifest?.inference?.supportsTranscription === true
        && pipeline.audioCapable === true;
    },
    get supportsVision() {
      return pipeline.manifest?.inference?.supportsVision === true
        && pipeline.visionCapable === true;
    },
    async loadLoRA(adapter, loadOptions = {}) {
      return loadLoRAAdapterForPipeline(pipeline, adapter, loadOptions);
    },
    async prepareLoRA(adapter, loadOptions = {}) {
      return prepareLoRAAdapterForPipeline(pipeline, adapter, loadOptions);
    },
    async activatePreparedLoRA(prepared) {
      return activatePreparedLoRAForPipeline(pipeline, prepared);
    },
    async activateLoRAFromTrainingOutput(trainingOutput) {
      return activateLoRAFromTrainingOutputForPipeline(pipeline, trainingOutput);
    },
    async unloadLoRA() {
      return unloadLoRAAdapterForPipeline(pipeline);
    },
    resetGenerationState() {
      if (typeof pipeline.resetGenerationState === 'function') {
        return pipeline.resetGenerationState();
      }
      if (typeof pipeline.resetToSeqLen === 'function') {
        return pipeline.resetToSeqLen(0);
      }
      throw new Error('Loaded Doppler pipeline does not expose generation-state reset');
    },
    async unload() {
      expertStatsClosed = true;
      await pipeline.unload();
    },
    get activeLoRAIdentity() { return getActiveLoRAIdentityForPipeline(pipeline); },
    get activeLoRA() {
      return getActiveLoRAForPipeline(pipeline);
    },
    get loaded() {
      return pipeline.isLoaded === true;
    },
    get modelId() {
      return resolved.modelId;
    },
    get logicalModelId() {
      return resolved.logicalModelId ?? resolved.modelId;
    },
    get resolvedArtifactVariantId() {
      return resolved.manifestHash
        ? normalizeSha256Identity(resolved.manifestHash, 'manifestHash')
        : null;
    },
    get resolutionPolicy() {
      return resolutionPolicy;
    },
    get manifestHash() {
      return resolved.manifestHash || null;
    },
    get persistentCache() {
      return resolved.persistentCache || null;
    },
    get manifest() {
      return pipeline.manifest;
    },
    get deviceInfo() {
      return getKernelCapabilities()?.adapterInfo ?? null;
    },
    advanced: {
      tokenizeText(text) {
        return tokenizeText(pipeline, text);
      },
      tokenizePrompt(prompt, options = {}) {
        return tokenizePrompt(pipeline, prompt, options);
      },
      createIncrementalDecoder() {
        return createGenerationOutputDecoder(pipeline.tokenizer, pipeline.modelConfig?.reasoningOutput,
          outputStopTokens(pipeline));
      },
      createRawIncrementalDecoder() {
        if (typeof pipeline.tokenizer?.createRawIncrementalDecoder !== 'function') {
          throw new Error('Canonical generation requires raw incremental decoding.');
        }
        return pipeline.tokenizer.createRawIncrementalDecoder();
      },
      getGenerationGeometry() {
        const { vocabSize, maxSeqLen } = pipeline.modelConfig;
        const preparedCapacity = pipeline.kvCache?.maxSeqLen;
        if (!Number.isSafeInteger(vocabSize) || vocabSize < 1 || !Number.isSafeInteger(maxSeqLen) || maxSeqLen < 1
          || !Number.isSafeInteger(preparedCapacity) || preparedCapacity < 1) {
          throw new Error('Canonical generation requires declared vocabulary and context geometry.');
        }
        return Object.freeze({ vocabSize, maxSeqLen: Math.min(maxSeqLen, preparedCapacity) });
      },
      decodeTokenIds(tokenIds) {
        if (!Array.isArray(tokenIds)) {
          throw new Error('Doppler advanced.decodeTokenIds requires an array.');
        }
        return decodeGenerationOutput(pipeline.tokenizer, pipeline.modelConfig?.reasoningOutput,
          outputStopTokens(pipeline), tokenIds, false);
      },
      getSpecialTokens() {
        return pipeline.tokenizer?.getSpecialTokens?.() ?? {};
      },
      getStopTokenIds() {
        return Array.isArray(pipeline.modelConfig?.stopTokenIds)
          ? [...pipeline.modelConfig.stopTokenIds]
          : [];
      },
      getStats() {
        return pipeline.getStats?.() ?? null;
      },
      getExpertLoadingStats() {
        if (expertStatsClosed || pipeline.isLoaded !== true) throw new Error('Expert loading statistics require an open loaded model.');
        if (typeof pipeline.getExpertLoadingStats !== 'function') throw new Error('Loaded model does not support expert loading statistics.');
        return pipeline.getExpertLoadingStats();
      },
      getResolvedRuntimeSession() {
        const resolvedSession = pipeline.resolvedRuntimeSession;
        if (!resolvedSession) throw new Error('Loaded Doppler pipeline has no resolved runtime session.');
        return resolvedSession;
      },
      prefillKV(prompt, options = {}) {
        assertRaw('advanced.prefillKV');
        assertSupportedGenerationOptions(options);
        return pipeline.prefillKVOnly(prompt, options);
      },
      resetToSeqLen(seqLen) {
        return pipeline.resetToSeqLen(seqLen);
      },
      prefillWithLogits(prompt, options = {}) {
        assertRaw('advanced.prefillWithLogits');
        assertSupportedGenerationOptions(options);
        return pipeline.prefillWithLogits(prompt, options);
      },
      prefillWithToken(prompt, options, tokenContract) {
        assertRaw('advanced.prefillWithToken');
        assertSupportedGenerationOptions(options);
        return pipeline.prefillWithToken(prompt, options, tokenContract);
      },
      decodeStepWithToken(currentIds, options, tokenContract) {
        assertRaw('advanced.decodeStepWithToken');
        assertSupportedGenerationOptions(options);
        return pipeline.decodeStepWithToken(currentIds, options, tokenContract);
      },
      prefillWithTokenLogits(prompt, tokenIds, options = {}) {
        assertRaw('advanced.prefillWithTokenLogits');
        assertSupportedGenerationOptions(options);
        return pipeline.prefillWithTokenLogits(prompt, tokenIds, options);
      },
      prefillWithTokenLogitsFromKV(prefix, prompt, tokenIds, options = {}) {
        assertRaw('advanced.prefillWithTokenLogitsFromKV');
        assertSupportedGenerationOptions(options);
        return pipeline.prefillWithTokenLogitsFromKV(prefix, prompt, tokenIds, options);
      },
      decodeStepLogits(currentIds, options = {}) {
        assertRaw('advanced.decodeStepLogits');
        assertSupportedGenerationOptions(options);
        return pipeline.decodeStepLogits(currentIds, options);
      },
      generateWithPrefixKV(prefix, prompt, options = {}) {
        assertRaw('advanced.generateWithPrefixKV');
        assertSupportedGenerationOptions(options);
        return pipeline.generateWithPrefixKV(prefix, prompt, options);
      },
    },
  };

  handle.inspect = {
    listPolicies() {
      return listObservationPolicies();
    },
    async generate(prompt, options = {}) {
      const messages = Array.isArray(prompt) ? prompt : prompt?.messages;
      if (typeof prompt === 'string' ? !prompt.trim() : !Array.isArray(messages) || messages.length === 0) {
        throw new Error('Doppler model.inspect.generate requires non-empty text or chat messages.');
      }
      if (typeof prompt !== 'string') {
        // Validate with the existing chat formatter and snapshot caller-owned
        // history before awaiting the pipeline's execution slot.
        formatChatMessages(messages, null);
        prompt = structuredClone(prompt);
      }
      const policy = resolveObservationPolicy(options.policyId);
      const generationOptions = resolveInspectionGenerationOptions(options, policy);
      assertSupportedGenerationOptions(generationOptions);
      // Exact replay: every generation starts from cleared attention and
      // recurrent state, so prefilling these IDs restores the state that
      // preceded the last one. The prompt remains the receipt's label.
      const explicitInputTokenIds = options.inputTokenIds == null
        ? null
        : resolveInspectionInputTokenIds(options.inputTokenIds);
      if (explicitInputTokenIds) generationOptions.inputIds = explicitInputTokenIds;
      if (options.onEvent != null && typeof options.onEvent !== 'function') {
        throw new Error('Doppler inspection onEvent must be a function.');
      }
      let streaming = typeof options.onEvent === 'function';
      let tokenIndex = 0;
      const topKSize = Number.isInteger(options.topKSize) ? options.topKSize : 5;
      // A request may record less than the policy allows; the receipt keeps what was chosen.
      const traceConfig = resolveActivityCapture(policy.activationTrace, options.capture);
      const activationTrace = traceConfig ? createActivationTrace(traceConfig, {
        layers: pipeline.modelConfig.numLayers,
        width: pipeline.modelConfig.hiddenSize * (pipeline.modelConfig.hyperConnections?.streamCount ?? 1),
      }, { modelId: resolved.modelId, logicalModelId: resolved.logicalModelId, manifestHash: resolved.manifestHash, runtimeVersion: DOPPLER_VERSION, adapters: [getActiveLoRAIdentityForPipeline(pipeline)].filter(Boolean) }, frame => {
        if (streaming) options.onEvent({ type: 'activation-frame',
          frame, trace: activationTrace.snapshot('recording', false) });
      }) : null;
      if (activationTrace) generationOptions.__activationTrace = activationTrace;
      const logitsByStep = [];
      if (policy.requiredCaptures.includes('selected-token-probabilities')) {
        generationOptions.onLogits = (logits) => {
          logitsByStep.push(Float32Array.from(logits));
          void activationTrace?.activity?.logits(logits);
        };
      }
      if (streaming) {
        generationOptions.onToken = (tokenId) => {
          if (streaming && !generationOptions.signal?.aborted) {
            const index = tokenIndex++;
            const logits = logitsByStep[index] ?? null;
            const token = logits
              ? buildInspectionTokenRecord(tokenId, logits, pipeline.tokenizer, topKSize, index)
              : null;
            options.onEvent({
              type: 'token',
              tokenId,
              index,
              ...(token ? { token } : {}),
            });
          }
        };
      }
      const startedAt = performance.now();
      let evidence;
      let inputTokenIds;
      try {
        ({ evidence, inputTokenIds } = await runEvidenceGeneration(prompt, generationOptions));
        generationOptions.signal?.throwIfAborted();
      } finally {
        streaming = false;
      }
      const completedAt = performance.now();
      if (explicitInputTokenIds && !sameTokenIds(inputTokenIds, explicitInputTokenIds)) {
        throw new Error('Doppler model.inspect.generate: this pipeline did not prefill the requested inputTokenIds exactly.');
      }
      // An explicit prefix is the exact model input; text prompts keep their
      // existing raw-prompt fingerprint so earlier receipts stay comparable.
      // Structured chat identifies the actual templated prefix, including history.
      const promptTokenIds = explicitInputTokenIds ?? (typeof prompt === 'string'
        ? tokenizeText(pipeline, prompt)
        : inputTokenIds ?? tokenizePrompt(pipeline, prompt, {
          useChatTemplate: evidence.generationConfig.useChatTemplate,
        }));
      const tokenRecords = policy.perplexity
        ? buildInspectionTokenRecords(
          evidence.tokenIds,
          logitsByStep,
          pipeline.tokenizer,
          topKSize
        )
        : [];
      const quality = policy.perplexity
        ? aggregateWordPerplexity(tokenRecords, {
          windowUnit: policy.perplexity.rollingWindow.unit,
          windowSize: policy.perplexity.rollingWindow.size,
        })
        : null;
      const fingerprint = buildComparisonFingerprint({
        artifact: {
          modelId: resolved.modelId,
          manifestHash: resolved.manifestHash,
        },
        tokenizer: resolveTokenizerContract(pipeline),
        promptTokenIds,
        sampling: evidence.generationConfig,
        observationPolicyId: policy.id,
        execution: evidence.backendIdentity,
        browser: resolveInspectionBrowserIdentity(),
        adapter: evidence.backendIdentity.adapter,
      });
      const receipt = {
        schema: MODEL_INSPECTION_RECEIPT_SCHEMA,
        policy,
        fingerprint,
        outputText: evidence.outputText,
        // Exact IDs prefilled before the first generated token; null when the
        // pipeline does not report them. Branching replays these plus a prefix.
        inputTokenIds: inputTokenIds ? [...inputTokenIds] : null,
        generatedTokenIds: [...evidence.tokenIds],
        wallTimingMs: completedAt - startedAt,
        performanceRepresentative: policy.performanceRepresentative,
        tokens: tokenRecords,
        quality,
        generationEvidence: evidence,
        ...(activationTrace ? { activationTrace: activationTrace.snapshot('complete') } : {}),
      };
      if (typeof options.onEvent === 'function') {
        generationOptions.signal?.throwIfAborted();
        options.onEvent({ type: 'inspection-complete', receipt });
      }
      return receipt;
    },
    projectLayerOutputs(request) {
      return projectLayerOutputs(pipeline, resolved.modelId, request);
    },
  };

  return handle;
}
