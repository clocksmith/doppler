import { GENERATION_CONTRACT } from '../../config/generation-contract.js';
import { GENERATION_PHASES } from '../../inference/generation-output.js';
import { supportsChatTemplateThinking } from '../../inference/pipelines/text/generator/request/chat-format.js';

const SESSION_SCHEMA = 'doppler.scoped-session/v1';
const RESULT_SCHEMA = 'doppler.generation-result/v1';
const EVENT_SCHEMA = 'doppler.generation-event/v1';

const OBSERVATION_POLICIES = Object.freeze({
  always: Object.freeze({
    id: 'demo/always-on',
    tier: 'always',
    executionClassification: 'representative',
  }),
  'guided-quality': Object.freeze({
    id: 'demo/guided-quality',
    tier: 'guided-quality',
    executionClassification: 'observed',
  }),
  'deep-xray': Object.freeze({
    id: 'demo/deep-xray',
    tier: 'deep-xray',
    executionClassification: 'deep-diagnostic',
  }),
});

function resolveObservationPolicy(value = 'always') {
  const key = String(value || 'always').trim();
  const policy = OBSERVATION_POLICIES[key]
    || Object.values(OBSERVATION_POLICIES).find((entry) => entry.id === key);
  if (!policy) {
    throw new Error(
      `Unsupported Doppler observation policy "${key}". `
      + `Expected one of: ${Object.keys(OBSERVATION_POLICIES).join(', ')}.`
    );
  }
  return policy;
}

function capabilityMap(handle) {
  const specializedModel = handle?.supportsEmbedding === true || handle?.supportsSequence === true;
  const chatTemplate = handle?.manifest?.inference?.chatTemplate;
  const supportsThinking = !specializedModel
    && (typeof handle?.generate === 'function' || typeof handle?.generateWithEvidence === 'function')
    && chatTemplate?.enabled !== false
    && supportsChatTemplateThinking(chatTemplate?.type);
  return Object.freeze({
    generate: !specializedModel && typeof handle?.generateWithEvidence === 'function',
    stream: !specializedModel && typeof handle?.generate === 'function',
    thinking: supportsThinking,
    embed: handle?.supportsEmbedding === true && typeof handle?.embed === 'function',
    sequence: handle?.supportsSequence === true && typeof handle?.encodeSequence === 'function',
    inspect: typeof handle?.inspect?.generate === 'function',
    targetScoring: !specializedModel && typeof handle?.scoreTargetSequence === 'function',
    lora: typeof handle?.loadLoRA === 'function' && typeof handle?.unloadLoRA === 'function',
    advanced: handle?.advanced && typeof handle.advanced === 'object',
    generationContext: handle?.supportsGenerationContext === true,
  });
}

function buildObservation(policy, evidence, inspectionReceipt = null) {
  const statsAvailable = Boolean(evidence?.stats && typeof evidence.stats === 'object');
  return {
    policyId: policy.id,
    tier: policy.tier,
    executionClassification: policy.executionClassification,
    executionChanged: inspectionReceipt?.policy?.modifiesExecution === true,
    unavailable: policy.tier === 'guided-quality' && !inspectionReceipt?.quality
      ? ['token-surprisal', 'word-surprisal', 'rolling-perplexity']
      : [],
    deepEvidenceAvailable: policy.tier === 'deep-xray' ? statsAvailable : null,
  };
}

function generationCompletion(stats, tokenCount = null) {
  if (stats?.stopReason == null) return null;
  const generatedTokenCount = tokenCount ?? stats.tokensGenerated;
  if (!GENERATION_CONTRACT.stoppingReasons.includes(stats.stopReason)
    || !Number.isSafeInteger(stats.prefillTokens) || stats.prefillTokens < 0
    || !Number.isSafeInteger(generatedTokenCount) || generatedTokenCount < 0) {
    throw new Error('Doppler generation completion requires valid stopping metadata.');
  }
  return { schema: GENERATION_CONTRACT.completionSchema, stopReason: stats.stopReason,
    promptTokenCount: stats.prefillTokens, generatedTokenCount };
}

function buildGenerationResult(evidence, policy, inspectionReceipt = null) {
  const outputText = String(evidence?.outputText ?? '');
  const tokenIds = Array.from(evidence?.tokenIds || [], Number);
  const resolution = evidence?.resolution ?? null;
  if (!resolution?.logicalModelId
    || !resolution?.resolvedArtifactVariantId
    || !resolution?.resolvedExecutionId) {
    throw new Error('Doppler generation results require exact resolution identities.');
  }
  return {
    schema: RESULT_SCHEMA,
    outputText,
    content: outputText,
    tokenIds,
    completion: generationCompletion(evidence?.stats, tokenIds.length),
    ...(typeof evidence?.stats?.thinkingApplied === 'boolean'
      ? { thinkingApplied: evidence.stats.thinkingApplied }
      : {}),
    resolution,
    usage: {
      promptTokens: null,
      completionTokens: tokenIds.length,
      totalTokens: null,
    },
    observation: buildObservation(policy, evidence, inspectionReceipt),
    fingerprint: inspectionReceipt?.fingerprint || {
      logicalModelId: evidence?.resolution?.logicalModelId ?? null,
      resolvedArtifactVariantId: evidence?.resolution?.resolvedArtifactVariantId ?? null,
      resolvedExecutionId: evidence?.resolution?.resolvedExecutionId ?? null,
      modelId: evidence?.runtimeProfile?.model?.modelId ?? null,
      manifestHash: evidence?.runtimeProfile?.model?.manifestHash ?? null,
      tokenizerHash: evidence?.stats?.tokenizerHash ?? null,
      executionPlanId: evidence?.backendIdentity?.executionPlanId ?? null,
      kernelPathId: evidence?.backendIdentity?.kernelPathId ?? null,
      runtimeProfileHash: evidence?.runtimeProfileHash ?? null,
      backendIdentityHash: evidence?.backendIdentityHash ?? null,
      observationPolicyId: policy.id,
    },
    inspectionReceipt,
    evidence,
  };
}

export function createScopedModelSession(handle) {
  if (!handle || typeof handle !== 'object') {
    throw new Error('createScopedModelSession requires a Doppler model handle.');
  }
  let closed = false;
  let closeTask = null;
  const capabilities = capabilityMap(handle);

  function requireOpen() {
    if (closed) {
      throw new Error('Doppler scoped session is closed.');
    }
  }

  function supports(capability) {
    return capabilities[String(capability || '')] === true;
  }

  function requireCapability(capability) {
    requireOpen();
    if (!supports(capability)) {
      throw new Error(
        `Doppler model "${handle.modelId || 'unknown'}" does not support "${capability}".`
      );
    }
    return true;
  }

  const session = {
    schema: SESSION_SCHEMA,
    capabilities,
    supports,
    require: requireCapability,
    createGenerationContext(options) {
      requireCapability('generationContext');
      return handle.createGenerationContext(options);
    },
    async generate(input, options = {}) {
      requireCapability('generate');
      const policy = resolveObservationPolicy(options.observe);
      const {
        observe: _observe,
        observationPolicy: _observationPolicy,
        ...generationOptions
      } = options;
      if (
        typeof input === 'string'
        && policy.tier === 'always'
        && typeof handle.inspect?.generate === 'function'
      ) {
        const inspectionReceipt = await handle.inspect.generate(input, {
          policyId: policy.id,
          generation: generationOptions,
        });
        return buildGenerationResult(
          inspectionReceipt.generationEvidence,
          policy,
          inspectionReceipt
        );
      }
      const evidence = await handle.generateWithEvidence(input, generationOptions);
      return buildGenerationResult(evidence, policy);
    },
    async *stream(input, options = {}) {
      requireCapability('stream');
      const policy = resolveObservationPolicy(options.observe);
      const {
        observe: _observe,
        observationPolicy: _observationPolicy,
        onPhase: userOnPhase,
        onThinking: userOnThinking,
        ...generationOptions
      } = options;
      // Phases and thinking text arrive by callback while a token is being produced;
      // they are queued and yielded in order, before the text that follows them.
      const pendingEvents = [];
      let wakeEvent = null;
      let lastPhase = null;
      const queue = (event) => {
        pendingEvents.push({ schema: EVENT_SCHEMA, ...event, observationPolicyId: policy.id });
        if (wakeEvent) {
          const resolve = wakeEvent;
          wakeEvent = null;
          resolve();
        }
      };
      const pushPhase = (phase) => {
        if (!GENERATION_PHASES.includes(phase) || phase === lastPhase) return;
        lastPhase = phase;
        queue({ type: 'phase', phase });
        userOnPhase?.(phase);
      };
      let thinkingText = '';
      const pushThinking = (text) => {
        if (typeof text !== 'string' || !text) return;
        thinkingText += text;
        queue({ type: 'thinking-delta', text });
        userOnThinking?.(text);
      };
      const iterator = handle.generate(input, { ...generationOptions, onPhase: pushPhase, onThinking: pushThinking })[Symbol.asyncIterator]();
      let outputText = '';
      let inFlight = null;
      let primaryError = null;
      try {
        while (true) {
          while (pendingEvents.length > 0) yield pendingEvents.shift();
          if (!inFlight) {
            inFlight = iterator.next().then(
              (result) => ({ kind: 'next', result }),
              (error) => ({ kind: 'error', error })
            );
          }
          if (pendingEvents.length > 0) continue;
          const eventWait = new Promise((resolve) => { wakeEvent = resolve; });
          const outcome = await Promise.race([
            inFlight,
            eventWait.then(() => ({ kind: 'event' })),
          ]);
          wakeEvent = null;
          if (outcome.kind === 'event') continue;
          inFlight = null;
          while (pendingEvents.length > 0) yield pendingEvents.shift();
          if (outcome.kind === 'error') throw outcome.error;
          if (outcome.result.done) break;
          const delta = String(outcome.result.value ?? '');
          outputText += delta;
          yield {
            schema: EVENT_SCHEMA,
            type: 'text-delta',
            text: delta,
            observationPolicyId: policy.id,
          };
        }
        const stats = handle.advanced?.getStats?.();
        const thinkingApplied = typeof stats?.thinkingApplied === 'boolean' ? stats.thinkingApplied : undefined;
        yield {
          schema: EVENT_SCHEMA,
          type: 'complete',
          outputText,
          ...(thinkingText ? { thinkingText } : {}),
          ...(thinkingApplied !== undefined ? { thinkingApplied } : {}),
          completion: generationCompletion(stats),
          observationPolicyId: policy.id,
        };
      } catch (error) {
        primaryError = error;
        throw error;
      } finally {
        wakeEvent = null;
        if (primaryError) {
          try { await iterator.return?.(); } catch { /* preserve primaryError */ }
        } else {
          await iterator.return?.();
        }
      }
    },
    async inspect(input, options = {}) {
      requireCapability('inspect');
      const observationPolicy = options.observationPolicy ?? options.observe ?? 'guided-quality';
      const policy = resolveObservationPolicy(observationPolicy);
      if (typeof handle.inspect?.generate !== 'function') {
        throw new Error('Loaded Doppler handle does not expose semantic inspection.');
      }
      const {
        observe: _observe,
        observationPolicy: _observationPolicy,
        topKSize,
        onEvent,
        ...generation
      } = options;
      return handle.inspect.generate(input, {
        policyId: policy.id,
        generation,
        topKSize,
        onEvent,
      });
    },
    async embed(input, options = {}) {
      requireCapability('embed');
      return handle.embedWithEvidence(input, options);
    },
    async encodeSequence(sequence, options = {}) {
      requireCapability('sequence');
      return handle.encodeSequence(sequence, options);
    },
    async scoreTargetSequence(request, options = {}) {
      requireCapability('targetScoring');
      // The handle runs scoring as one pipeline operation, serialized with
      // generation, and returns its validated result; it is passed through unchanged.
      const signal = options?.signal;
      signal?.throwIfAborted();
      return handle.scoreTargetSequence(request, { signal });
    },
    async loadLoRA(adapter, options = {}) {
      requireCapability('lora');
      return handle.loadLoRA(adapter, options);
    },
    async prepareLoRA(adapter, options = {}) {
      requireCapability('lora');
      if (typeof handle.prepareLoRA !== 'function') throw new Error('Loaded model does not expose LoRA preparation.');
      return handle.prepareLoRA(adapter, options);
    },
    async activatePreparedLoRA(prepared) {
      requireCapability('lora');
      if (typeof handle.activatePreparedLoRA !== 'function') throw new Error('Loaded model does not expose prepared LoRA activation.');
      return handle.activatePreparedLoRA(prepared);
    },
    async unloadLoRA() {
      requireCapability('lora');
      return handle.unloadLoRA();
    },
    resetGenerationState() {
      requireOpen();
      return handle.resetGenerationState();
    },
    async close() {
      if (!closeTask) {
        closed = true;
        // Publish one cleanup task before calling the host, including when its
        // unload throws synchronously. Every caller observes the same outcome.
        let resolveClose, rejectClose;
        closeTask = new Promise((resolve, reject) => { resolveClose = resolve; rejectClose = reject; });
        try { resolveClose(handle.unload()); } catch (error) { rejectClose(error); }
      }
      await closeTask;
    },
    async [Symbol.asyncDispose]() {
      await session.close();
    },
    get closed() {
      return closed;
    },
    get loaded() {
      return !closed && handle.loaded === true;
    },
    get modelId() {
      return handle.modelId;
    },
    get logicalModelId() {
      return handle.logicalModelId ?? handle.modelId;
    },
    get resolvedArtifactVariantId() {
      return handle.resolvedArtifactVariantId ?? null;
    },
    get resolutionPolicy() {
      return handle.resolutionPolicy;
    },
    get manifestHash() {
      return handle.manifestHash ?? null;
    },
    get persistentCache() {
      return handle.persistentCache ?? null;
    },
    get manifest() {
      return handle.manifest ?? null;
    },
    get activeLoRA() {
      return handle.activeLoRA ?? null;
    },
    get deviceInfo() {
      return handle.deviceInfo ?? null;
    },
    get advanced() {
      requireCapability('advanced');
      return handle.advanced;
    },
  };
  return session;
}

export { OBSERVATION_POLICIES };
