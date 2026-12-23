import assert from 'node:assert/strict';
import { createDopplerRuntime } from '../../src/client/runtime/composition-root.js';
import { hashTargetPlan } from '../../src/config/target-plan.js';
import {
  TEST_CAPSULE_AUTHORITY,
  TEST_CAPSULE_PUBLIC_KEY,
  createSignedCapsuleFixture,
} from '../helpers/capsule-v2-fixture.js';

const fixture = await createSignedCapsuleFixture();
const buffers = [];
const writes = [];
const events = [];
let loseDevice;
const gpuDevice = {
  lost: new Promise((resolve) => { loseDevice = resolve; }),
  limits: { maxBufferSize: 1024 },
  createBuffer(descriptor) {
    const buffer = { descriptor, destroyed: false, destroy() { this.destroyed = true; } };
    buffers.push(buffer);
    return buffer;
  },
  createCommandEncoder() {},
  queue: {
    writeBuffer(buffer, offset, source, sourceOffset, size) {
      writes.push({ buffer, offset, source, sourceOffset, size });
    },
  },
};
let activeDevice = gpuDevice;
const program = {
  executionGraphHash: fixture.capsule.program.executionGraphHash,
  tokenize() { return [1, 2, 3]; },
  decodeTokens(tokens) { return tokens.join(','); },
  getTokenContract() { return { padTokenId: null, eosTokenId: null, stopTokenIds: [] }; },
  reset() {},
  async executePhase(phase, request) {
    const next = phase === 'prefill' ? 4 : request.context.contextTokens.at(-1) + 1;
    const logits = new Float32Array(8).fill(-10);
    logits[next] = 10;
    return { logits };
  },
  releaseStepResult() {},
  async close() {},
};
const runtime = createDopplerRuntime({
  device: {
    getDevice: () => activeDevice,
    getProfile: () => ({ surface: 'test-webgpu', hasF16: false, hasSubgroups: false, maxBufferSize: 1024 }),
  },
  artifactStore: fixture.artifactStore,
  trustedSigners: { [TEST_CAPSULE_AUTHORITY]: TEST_CAPSULE_PUBLIC_KEY },
  observer: { observe(event) { events.push(event.type); } },
  async programFactory() { return program; },
});

const untrustedRuntime = createDopplerRuntime({
  device: runtime.ports.device,
  artifactStore: fixture.artifactStore,
  trustedSigners: {},
  async programFactory() {
    throw new Error('programFactory must not run before signature trust is established');
  },
});
await assert.rejects(
  untrustedRuntime.openCapsule(fixture.capsule),
  /Untrusted Doppler Capsule signing authority/,
);

const session = await runtime.openCapsule(fixture.capsule);
const before = hashTargetPlan(session.selectedPlan);
const tokens = [];
for await (const token of session.generate({
  promptTokens: [1, 2, 3], maxTokens: 4, maxSeqLen: 16,
  temperature: 0, topP: 1, topK: 1, repetitionPenalty: 1,
  repetitionPenaltyWindow: 8, seed: 0, useChatTemplate: false,
})) tokens.push(token);
assert.deepEqual(tokens, [4, 5, 6, 7]);
assert.equal(buffers.length, 1, 'ResourceBinder must allocate a physical GPU buffer');
assert.equal(writes.length, 1, 'ResourceBinder must upload prompt token IDs');
assert.equal(hashTargetPlan(session.selectedPlan), before);
assert.deepEqual(events.slice(0, 4), ['capsule-validation-started', 'target-selected', 'capsule-validation-complete', 'capsule-load-complete']);
await session.close();
assert.equal(buffers[0].destroyed, true);
assert.equal(hashTargetPlan(session.selectedPlan), before);

const lostSession = await runtime.openCapsule(fixture.capsule);
loseDevice({ reason: 'destroyed', message: 'test adapter removed' });
await gpuDevice.lost;
await assert.rejects(lostSession.rerank({ application: fixture.capsule.release.application,
  query: 'query', documents: ['document'] }), { code: 'DOPPLER_GPU_DEVICE_LOST' });
await assert.rejects(lostSession.embed({ inputs: ['text'] }), { code: 'DOPPLER_GPU_DEVICE_LOST' });
await assert.rejects(lostSession.scoreChoices({ prompt: 'question', choices: [{ id: 'yes', label: ' A' }, { id: 'no', label: ' B' }],
  maxSeqLen: 16 }), { code: 'DOPPLER_GPU_DEVICE_LOST' });
await assert.rejects(lostSession.generateText({}), { code: 'DOPPLER_GPU_DEVICE_LOST' });
assert.throws(() => lostSession.resetGenerationState(), { code: 'DOPPLER_GPU_DEVICE_LOST' });
await lostSession.close();
await lostSession.close();
assert.equal(lostSession.closed, true, 'device loss must not prevent idempotent cleanup');
activeDevice = { ...gpuDevice, lost: new Promise(() => {}) };
const reopened = await runtime.openCapsule(fixture.capsule);
assert.doesNotThrow(() => reopened.resetGenerationState());
await reopened.close();

console.log('✔ plan-bind-execute.test.js passed');
