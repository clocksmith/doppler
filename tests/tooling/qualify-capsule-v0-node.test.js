import assert from 'node:assert/strict';
import {
  resolveGenerationOptions,
  validateGenerationInput,
} from '../../src/config/generation-contract.js';
import {
  buildCapsuleQualificationGenerationRequest,
  createCapsuleNodeQualificationReceipt,
  isSoftwareAdapter,
  withNodeCapsuleQualificationLifecycle,
} from '../../tools/qualify-capsule-v0-node.js';

const digest = (character) => `sha256:${character.repeat(64)}`;
const identity = {
  digest: digest('a'),
  executionGraphHash: digest('b'),
  kernelClosureHash: digest('c'),
  runtimeEngineDigest: digest('d'),
};
const capsule = {
  signature: {
    authority: 'test-authority',
    algorithm: 'Ed25519',
    publicKeyDigest: digest('e'),
  },
  artifacts: [{ artifactId: 'one' }, { artifactId: 'two' }],
  wgslModules: [{ id: 'kernel' }],
  modelIR: { supportScope: { qualifiedEntryPoints: ['text.generate'] } },
};
const session = {
  capsuleId: 'capsule.test',
  semanticRoot: digest('f'),
  selectedTargetId: 'node-webgpu',
  selectedTargetPlanDigest: digest('1'),
  selectedPlan: { initialExecutionIdentity: identity },
  observedInitialExecutionIdentity: structuredClone(identity),
  verification: { artifactReceipts: [{}, {}] },
  deviceProfile: {
    surface: 'node-webgpu',
    adapter: { vendor: 'test', device: 'hardware' },
  },
};

const receipt = createCapsuleNodeQualificationReceipt({
  capsule,
  session,
  generatedTokenIds: [1, 2, 3],
  expectedTokenIds: [1, 2, 3],
  targetPlanDigestBefore: digest('1'),
  capturedAtUtc: '2026-08-23T00:00:00.000Z',
});
assert.equal(receipt.schema, 'doppler.capsule-node-qualification/v2');
assert.equal(receipt.passed, true);
assert.equal(receipt.targetPlanImmutable, true);
assert.equal(receipt.initialExecutionIdentity.boundBeforePrefill, true);
assert.equal(receipt.initialExecutionIdentity.declaredDigest, identity.digest);
assert.equal(receipt.initialExecutionIdentity.observedDigest, identity.digest);
assert.equal(receipt.initialExecutionIdentity.programLoadPolicyHash, null);
assert.equal(receipt.closure.artifacts, 2);
assert.equal(receipt.closure.verifiedArtifacts, 2);
assert.deepEqual(receipt.closure.qualifiedEntryPoints, ['text.generate']);

await assert.rejects(async () => createCapsuleNodeQualificationReceipt({
  capsule,
  session: {
    ...session,
    observedInitialExecutionIdentity: { ...identity, digest: digest('9') },
  },
  generatedTokenIds: [1],
  expectedTokenIds: [1],
  targetPlanDigestBefore: digest('1'),
  capturedAtUtc: '2026-08-23T00:00:00.000Z',
}), /initial execution identity mismatch/);

assert.equal(isSoftwareAdapter({ adapter: { description: 'SwiftShader Device' } }), true);
assert.equal(isSoftwareAdapter(session.deviceProfile), false);

const lifecycleEvents = [];
await assert.rejects(
  () => withNodeCapsuleQualificationLifecycle(
    async () => {
      lifecycleEvents.push('open');
      throw new Error('initial identity mismatch');
    },
    async () => {
      lifecycleEvents.push('run');
    },
    {
      destroyDevice() {
        lifecycleEvents.push('destroy');
      },
      async releaseNodeWebGPU() {
        lifecycleEvents.push('release');
      },
    }
  ),
  /initial identity mismatch/
);
assert.deepEqual(lifecycleEvents, ['open', 'destroy', 'release']);

// Real generation-contract validation against a run-program-bundle-reference.js payload:
// strips only the three reference-only keys, preserves presencePenalty and suppressTokenIds,
// and still fails closed on any other unknown generation option.
{
  const reference = {
    metrics: {
      prompt: 'The capital of France is',
      referenceTranscript: {
        generationConfig: {
          temperature: 0,
          topP: 1,
          topK: 1,
          repetitionPenalty: 1,
          repetitionPenaltyWindow: 100,
          presencePenalty: 0.25,
          suppressTokenIds: [0, 2],
          greedyThreshold: 0.01,
          suppressSpecialTokens: false,
          suppressSpecialLikeTokens: false,
          maxTokens: 32,
          stopSequences: [],
          useChatTemplate: true,
        },
      },
    },
  };

  assert.throws(
    () => resolveGenerationOptions({
      ...reference.metrics.referenceTranscript.generationConfig,
      maxSeqLen: 4096,
    }),
    /Unknown generation option field/
  );

  const request = buildCapsuleQualificationGenerationRequest(reference);
  const { prompt, ...options } = request;
  validateGenerationInput({ prompt });
  const resolved = resolveGenerationOptions(options);
  assert.equal(resolved.presencePenalty, 0.25);
  assert.deepEqual(resolved.suppressTokenIds, [0, 2]);
  assert.equal(resolved.maxTokens, 32);
  assert.equal(resolved.maxSeqLen, 4096);
  assert.equal(resolved.useChatTemplate, true);
  assert.equal(Object.hasOwn(options, 'greedyThreshold'), false);
  assert.equal(Object.hasOwn(options, 'suppressSpecialTokens'), false);
  assert.equal(Object.hasOwn(options, 'suppressSpecialLikeTokens'), false);

  const unexpectedReference = {
    metrics: {
      prompt: reference.metrics.prompt,
      referenceTranscript: {
        generationConfig: {
          ...reference.metrics.referenceTranscript.generationConfig,
          unexpectedSamplerOption: true,
        },
      },
    },
  };
  const { prompt: unexpectedPrompt, ...unexpectedOptions } = buildCapsuleQualificationGenerationRequest(unexpectedReference);
  validateGenerationInput({ prompt: unexpectedPrompt });
  assert.throws(
    () => resolveGenerationOptions(unexpectedOptions),
    /Unknown generation option field/
  );
}

console.log('✔ qualify-capsule-v0-node.test.js passed');
