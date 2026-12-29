import assert from 'node:assert/strict';
import { generateKeyPairSync } from 'node:crypto';
import { buildCapsuleV3, signCapsuleV3, migrateCapsuleV2 } from '../../src/config/capsule/capsule-v3.js';
import { getCapsuleIdentity } from '../../src/config/capsule/capsule.js';
import { signCapsuleReleaseEvent } from '../../src/config/capsule/capsule-release-events.js';
import { createSignedCapsuleFixture, TEST_CAPSULE_AUTHORITY, TEST_CAPSULE_PUBLIC_KEY } from '../helpers/capsule-v2-fixture.js';
import { createDopplerRuntime } from '../../src/capsule-runtime.js';
import { createKernelRegistry } from '../../src/config/kernel-registry-contract.js';
import { createRuleRegistry } from '../../src/rules/rule-registry.js';
import { hashTargetPlan } from '../../src/config/target-plan.js';

const keys = generateKeyPairSync('ed25519');
const signer = {
  authority: 'checkpoint-admission-test',
  privateKeyJwk: keys.privateKey.export({ format: 'jwk' }),
  publicKeyJwk: keys.publicKey.export({ format: 'jwk' }),
};
const untrustedKeys = generateKeyPairSync('ed25519');
const untrustedSigner = {
  authority: 'untrusted-authority',
  privateKeyJwk: untrustedKeys.privateKey.export({ format: 'jwk' }),
  publicKeyJwk: untrustedKeys.publicKey.export({ format: 'jwk' }),
};
const trustedSigners = { [signer.authority]: signer.publicKeyJwk };

const NOW_UTC = '2026-09-04T00:00:00.000Z';
const ISSUED_UTC = '2026-09-01T00:00:00.000Z';
const EXPIRES_UTC = '2026-10-01T00:00:00.000Z';

function clonePlanWithSurfaces(basePlan, surfaces, extra = {}) {
  const qualTemplate = basePlan.qualification[0];
  return {
    ...basePlan,
    ...extra,
    qualification: surfaces.map((surface) => ({ ...qualTemplate, surface })),
  };
}

async function buildSignedV3(options = {}) {
  const fixture = await createSignedCapsuleFixture({
    operation: 'encodeSequence',
    wgslSource: options.wgslSource,
    capabilityPredicate: options.capabilityPredicate,
    initialExecutionIdentity: options.initialExecutionIdentity,
  });
  let targetPlans = fixture.capsule.targetPlans;
  if (options.surfaces) {
    targetPlans = [clonePlanWithSurfaces(fixture.targetPlan, options.surfaces)];
  }
  const base = options.surfaces
    ? buildCapsuleV3({ ...fixture.capsule, targetPlans })
    : buildCapsuleV3(fixture.capsule);
  const capsule = await signCapsuleV3(base, options.signer ?? signer);
  const migrated = await migrateCapsuleV2(fixture.capsule, {
    trustedSigners: { [TEST_CAPSULE_AUTHORITY]: TEST_CAPSULE_PUBLIC_KEY },
    signer,
  });
  return { capsule, release: migrated.release, artifactStore: fixture.artifactStore, targetPlan: targetPlans[0] };
}

async function signEvent(capsule, release, overrides = {}) {
  const { signer: eventSigner = signer, ...fields } = overrides;
  const { schema, semanticRoot, envelopeDigest } = getCapsuleIdentity(capsule);
  return signCapsuleReleaseEvent({
    capsule: { schema, semanticRoot, envelopeDigest },
    sequence: 1,
    previousEventDigest: null,
    issuedAtUtc: ISSUED_UTC,
    expiresAtUtc: EXPIRES_UTC,
    action: 'eligible',
    release,
    migratedFrom: null,
    nextSigner: null,
    ...fields,
  }, eventSigner);
}

function createCheckpointStore(initial = { sequence: 0, digest: null }) {
  let current = { ...initial };
  const writes = [];
  return {
    get: () => ({ ...current }),
    writes,
    persist: async (next) => {
      if (next.sequence < current.sequence || (next.sequence === current.sequence && next.digest !== current.digest)) {
        throw new Error('Release checkpoint rollback/fork');
      }
      current = { ...next };
      writes.push({ ...next });
    },
  };
}

function makeDevice(surface = 'browser-webgpu', extraProfile = {}) {
  const gpuDevice = { createBuffer() {}, createCommandEncoder() {} };
  return {
    gpuDevice,
    port: {
      getDevice: () => gpuDevice,
      getProfile: () => ({
        surface,
        hasF16: false,
        hasSubgroups: false,
        wgslLanguageFeatures: [],
        maxBufferSize: 1024,
        ...extraProfile,
      }),
    },
  };
}

function makeProgramFactory(counter, onCreate = null) {
  return async (args) => {
    counter.opens += 1;
    if (onCreate) await onCreate(args);
    return {
      encodeSequence: async () => ({ pooledEmbedding: new Float32Array([1, 2]) }),
      close: async () => {},
    };
  };
}

// 1. Fresh same-authority store + unsupported surface (node-only on browser-webgpu)
//    -> 0 checkpoint writes, then subsequent valid dual-surface capsule succeeds cleanly!
{
  const nodeOnly = await buildSignedV3({ surfaces: ['node-webgpu'] });
  const dual = await buildSignedV3({ surfaces: ['node-webgpu', 'browser-webgpu'] });
  const nodeEvent = await signEvent(nodeOnly.capsule, nodeOnly.release, { sequence: 1 });
  const dualEvent = await signEvent(dual.capsule, dual.release, { sequence: 1 });
  assert.notEqual(nodeEvent.digest, dualEvent.digest);

  const store = createCheckpointStore();
  const counter = { opens: 0 };
  const browserDev = makeDevice('browser-webgpu');

  const nodeRuntime = createDopplerRuntime({
    device: browserDev.port,
    artifactStore: nodeOnly.artifactStore,
    trustedSigners,
    programFactory: makeProgramFactory(counter),
  });
  await assert.rejects(
    nodeRuntime.openCapsule(nodeOnly.capsule, {
      releaseEvents: [nodeEvent],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }),
    /TargetSelector|surface|qualified/i
  );
  assert.deepEqual(store.get(), { sequence: 0, digest: null });
  assert.equal(store.writes.length, 0, 'unsupported surface must not persist checkpoint');
  assert.equal(counter.opens, 0);

  const dualRuntime = createDopplerRuntime({
    device: browserDev.port,
    artifactStore: dual.artifactStore,
    trustedSigners,
    programFactory: makeProgramFactory(counter, () => {
      assert.deepEqual(store.get(), { sequence: 1, digest: dualEvent.digest }, 'checkpoint must persist before programFactory');
    }),
  });
  const session = await dualRuntime.openCapsule(dual.capsule, {
    releaseEvents: [dualEvent],
    releaseTrustedSigners: trustedSigners,
    releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
    persistReleaseCheckpoint: store.persist,
  });
  assert.deepEqual(store.get(), { sequence: 1, digest: dualEvent.digest });
  assert.equal(store.writes.length, 1);
  assert.equal(counter.opens, 1);
  await session.close();
}

// 2 & 3. Populated same-authority store (accepted seq 1):
//        - unsupported surface (seq 2) rejects with 0 writes, preserving seq 1 verbatim;
//        - valid upgrade (seq 1 -> seq 2 on supported surface) succeeds and persists seq 2 strictly before programFactory.
{
  const dual = await buildSignedV3({ surfaces: ['node-webgpu', 'browser-webgpu'] });
  const nodeOnlyV2 = await buildSignedV3({ surfaces: ['node-webgpu'] });
  const ev1 = await signEvent(dual.capsule, dual.release, { sequence: 1 });
  const ev2BadSurface = await signEvent(nodeOnlyV2.capsule, nodeOnlyV2.release, {
    sequence: 2,
    previousEventDigest: ev1.digest,
    action: 'promoted',
  });
  const ev2Good = await signEvent(dual.capsule, dual.release, {
    sequence: 2,
    previousEventDigest: ev1.digest,
    action: 'promoted',
  });

  const store = createCheckpointStore({ sequence: 1, digest: ev1.digest });
  const counter = { opens: 0 };
  const browserDev = makeDevice('browser-webgpu');

  // 2a. Unsupported surface seq 2 -> 0 writes, seq 1 preserved.
  const badSurfaceRuntime = createDopplerRuntime({
    device: browserDev.port,
    artifactStore: nodeOnlyV2.artifactStore,
    trustedSigners,
    programFactory: makeProgramFactory(counter),
  });
  await assert.rejects(
    badSurfaceRuntime.openCapsule(nodeOnlyV2.capsule, {
      releaseEvents: [ev1, ev2BadSurface],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }),
    /TargetSelector|surface|qualified/i
  );
  assert.deepEqual(store.get(), { sequence: 1, digest: ev1.digest });
  assert.equal(store.writes.length, 0);
  assert.equal(counter.opens, 0);

  // 2b. Another seq 1 capsule on unsupported surface -> 0 writes, seq 1 preserved.
  const ev1OtherBadSurface = await signEvent(nodeOnlyV2.capsule, nodeOnlyV2.release, { sequence: 1 });
  await assert.rejects(
    badSurfaceRuntime.openCapsule(nodeOnlyV2.capsule, {
      releaseEvents: [ev1OtherBadSurface],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }),
    /checkpoint|TargetSelector|surface/i
  );
  assert.deepEqual(store.get(), { sequence: 1, digest: ev1.digest });
  assert.equal(store.writes.length, 0);

  // 3. Valid upgrade seq 1 -> seq 2 on supported surface -> persists seq 2 strictly before programFactory.
  const order = [];
  const goodRuntime = createDopplerRuntime({
    device: browserDev.port,
    artifactStore: dual.artifactStore,
    trustedSigners,
    programFactory: makeProgramFactory(counter, () => {
      order.push('factory');
      assert.deepEqual(store.get(), { sequence: 2, digest: ev2Good.digest });
    }),
  });
  const session = await goodRuntime.openCapsule(dual.capsule, {
    releaseEvents: [ev1, ev2Good],
    releaseTrustedSigners: trustedSigners,
    releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
    persistReleaseCheckpoint: async (next) => {
      order.push('persist');
      await store.persist(next);
    },
  });
  assert.deepEqual(order, ['persist', 'factory']);
  assert.deepEqual(store.get(), { sequence: 2, digest: ev2Good.digest });
  assert.equal(store.writes.length, 1);
  assert.equal(counter.opens, 1);
  await session.close();
}

// 4. Other pre-factory rejections: 0 checkpoint writes, old accepted state preserved!
{
  const dual = await buildSignedV3({
    surfaces: ['browser-webgpu'],
    wgslSource: 'requires packed_4x8_integer_dot_product;\n@compute @workgroup_size(1) fn main() {}\n',
    capabilityPredicate: {
      requiresF16: false,
      requiresSubgroups: false,
      requiredWgslFeatures: ['packed_4x8_integer_dot_product'],
      minBufferSize: 4,
    },
  });
  const ev1 = await signEvent(dual.capsule, dual.release, { sequence: 1 });
  const ev2 = await signEvent(dual.capsule, dual.release, {
    sequence: 2,
    previousEventDigest: ev1.digest,
    action: 'promoted',
  });
  const initial = { sequence: 1, digest: ev1.digest };
  const supportedProfile = { wgslLanguageFeatures: ['packed_4x8_integer_dot_product'] };

  // 4a. Unaccepted acceptedTargetPlanDigests
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const rt = createDopplerRuntime({ device: dev.port, artifactStore: dual.artifactStore, trustedSigners, programFactory: makeProgramFactory(counter) });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      acceptedTargetPlanDigests: [`sha256:${'f'.repeat(64)}`],
      persistReleaseCheckpoint: store.persist,
    }), /not accepted/);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4b. Unsupported execution registry (registries supplied against plan without matching initialExecutionIdentity)
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const rt = createDopplerRuntime({
      device: dev.port,
      artifactStore: dual.artifactStore,
      trustedSigners,
      registries: { ruleRegistry: createRuleRegistry(), kernelRegistry: createKernelRegistry() },
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /registry|initial execution identity/i);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4c. Unavailable device + device lost during pre-factory admission (before persist) + device lost during persist
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const unavailablePort = {
      getDevice: () => null,
      getProfile: () => ({ surface: 'browser-webgpu', hasF16: false, hasSubgroups: false, maxBufferSize: 1024, ...supportedProfile }),
    };
    const rt = createDopplerRuntime({ device: unavailablePort, artifactStore: dual.artifactStore, trustedSigners, programFactory: makeProgramFactory(counter) });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /GPUDevice|createBuffer/i);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);

    // Device lost during manifest read (before persistReleaseCheckpoint) -> 0 writes, 0 opens.
    let resolveLost;
    const lostDevice = {
      createBuffer() {},
      createCommandEncoder() {},
      lost: new Promise((resolve) => { resolveLost = resolve; }),
    };
    const lostStore = createCheckpointStore(initial);
    const loseDuringManifestStore = {
      hashArtifact: dual.artifactStore.hashArtifact,
      async readArtifact(artifact) {
        const data = await dual.artifactStore.readArtifact(artifact);
        if (artifact.artifactId === 'manifest') {
          resolveLost({ reason: 'destroyed', message: 'lost during manifest read' });
          await Promise.resolve();
        }
        return data;
      },
    };
    const lostRt = createDopplerRuntime({
      device: {
        getDevice: () => lostDevice,
        getProfile: () => ({ surface: 'browser-webgpu', hasF16: false, hasSubgroups: false, maxBufferSize: 1024, ...supportedProfile }),
      },
      artifactStore: loseDuringManifestStore,
      trustedSigners,
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(lostRt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: lostStore.get() },
      persistReleaseCheckpoint: lostStore.persist,
    }), /GPU device lost/i);
    assert.deepEqual(lostStore.get(), initial);
    assert.equal(lostStore.writes.length, 0);
    assert.equal(counter.opens, 0);

    // Device lost after capsule-validation-complete (during WGSL/manifest phase, right before persist) -> 0 writes, 0 opens.
    let resolveLostPostValidate;
    const lostPostDevice = {
      createBuffer() {},
      createCommandEncoder() {},
      lost: new Promise((resolve) => { resolveLostPostValidate = resolve; }),
    };
    const lostPostStore = createCheckpointStore(initial);
    const lostPostRt = createDopplerRuntime({
      device: {
        getDevice: () => lostPostDevice,
        getProfile: () => ({ surface: 'browser-webgpu', hasF16: false, hasSubgroups: false, maxBufferSize: 1024, ...supportedProfile }),
      },
      artifactStore: dual.artifactStore,
      trustedSigners,
      observer: {
        observe(event) {
          if (event.type === 'capsule-validation-complete') {
            resolveLostPostValidate({ reason: 'destroyed', message: 'lost before persist' });
          }
        },
      },
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(lostPostRt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: lostPostStore.get() },
      persistReleaseCheckpoint: lostPostStore.persist,
    }), /GPU device lost/i);
    assert.deepEqual(lostPostStore.get(), initial);
    assert.equal(lostPostStore.writes.length, 0);
    assert.equal(counter.opens, 0);

    // Device lost during persistReleaseCheckpoint -> at most 1 write, 0 programFactory calls.
    let resolveLostInPersist;
    const lostInPersistDevice = {
      createBuffer() {},
      createCommandEncoder() {},
      lost: new Promise((resolve) => { resolveLostInPersist = resolve; }),
    };
    const lostPersistStore = createCheckpointStore(initial);
    const lostPersistRt = createDopplerRuntime({
      device: {
        getDevice: () => lostInPersistDevice,
        getProfile: () => ({ surface: 'browser-webgpu', hasF16: false, hasSubgroups: false, maxBufferSize: 1024, ...supportedProfile }),
      },
      artifactStore: dual.artifactStore,
      trustedSigners,
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(lostPersistRt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: lostPersistStore.get() },
      persistReleaseCheckpoint: async (next) => {
        await lostPersistStore.persist(next);
        resolveLostInPersist({ reason: 'destroyed', message: 'lost during persist' });
        await Promise.resolve();
      },
    }), /GPU device lost/i);
    assert.ok(lostPersistStore.writes.length <= 1);
    assert.equal(counter.opens, 0);
  }

  // 4d. Corrupt artifact bytes
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const corruptStore = {
      hashArtifact: dual.artifactStore.hashArtifact,
      readArtifact: async (artifact) => new Uint8Array(artifact.sizeBytes),
    };
    const rt = createDopplerRuntime({ device: dev.port, artifactStore: corruptStore, trustedSigners, programFactory: makeProgramFactory(counter) });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /hash or size mismatch/);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4e. Unsupported WGSL feature (target predicate doesn't declare required WGSL feature or device lacks it)
  {
    const badWgsl = await buildSignedV3({
      surfaces: ['browser-webgpu'],
      wgslSource: 'requires packed_4x8_integer_dot_product;\n@compute @workgroup_size(1) fn main() {}\n',
      capabilityPredicate: { requiresF16: false, requiresSubgroups: false, minBufferSize: 4 },
    });
    const wEv1 = await signEvent(badWgsl.capsule, badWgsl.release, { sequence: 1 });
    const store = createCheckpointStore();
    const counter = { opens: 0 };
    const dev = makeDevice('browser-webgpu', { wgslLanguageFeatures: [] });
    const rt = createDopplerRuntime({ device: dev.port, artifactStore: badWgsl.artifactStore, trustedSigners, programFactory: makeProgramFactory(counter) });
    await assert.rejects(rt.openCapsule(badWgsl.capsule, {
      releaseEvents: [wEv1],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /packed_4x8_integer_dot_product|language/i);
    assert.deepEqual(store.get(), { sequence: 0, digest: null });
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4f. Pre-aborted AbortSignal -> 0 writes, 0 opens.
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const rt = createDopplerRuntime({ device: dev.port, artifactStore: dual.artifactStore, trustedSigners, programFactory: makeProgramFactory(counter) });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
      signal: AbortSignal.abort(new Error('pre-aborted')),
    }), /pre-aborted/);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4g. Abort on target-selected observer event -> 0 writes, 0 opens.
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const controller = new AbortController();
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const rt = createDopplerRuntime({
      device: dev.port,
      artifactStore: dual.artifactStore,
      trustedSigners,
      observer: {
        observe(event) {
          if (event.type === 'target-selected') controller.abort(new Error('aborted-on-target'));
        },
      },
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
      signal: controller.signal,
    }), /aborted-on-target/);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4h. Cancellation during manifest read AND after capsule-validation-complete -> 0 checkpoint writes, 0 programFactory calls.
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const controller = new AbortController();
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const abortingArtifactStore = {
      hashArtifact: dual.artifactStore.hashArtifact,
      async readArtifact(artifact) {
        const data = await dual.artifactStore.readArtifact(artifact);
        if (artifact.artifactId === 'manifest') {
          controller.abort(new Error('aborted-during-manifest'));
        }
        return data;
      },
    };
    const rt = createDopplerRuntime({
      device: dev.port,
      artifactStore: abortingArtifactStore,
      trustedSigners,
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
      signal: controller.signal,
    }), /aborted-during-manifest/);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0, 'manifest-read cancellation must not persist checkpoint');
    assert.equal(counter.opens, 0);

    // Also cancel after capsule-validation-complete (during WGSL/readManifest phase right before persist).
    const postStore = createCheckpointStore(initial);
    const postController = new AbortController();
    const postRt = createDopplerRuntime({
      device: dev.port,
      artifactStore: dual.artifactStore,
      trustedSigners,
      observer: {
        observe(event) {
          if (event.type === 'capsule-validation-complete') {
            postController.abort(new Error('aborted-post-validation'));
          }
        },
      },
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(postRt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: postStore.get() },
      persistReleaseCheckpoint: postStore.persist,
      signal: postController.signal,
    }), /aborted-post-validation/);
    assert.deepEqual(postStore.get(), initial);
    assert.equal(postStore.writes.length, 0);
    assert.equal(counter.opens, 0);
  }

  // 4i. Cancellation during persistReleaseCheckpoint callback -> at most 1 write, 0 programFactory calls.
  {
    const store = createCheckpointStore(initial);
    const counter = { opens: 0 };
    const controller = new AbortController();
    const dev = makeDevice('browser-webgpu', supportedProfile);
    const rt = createDopplerRuntime({
      device: dev.port,
      artifactStore: dual.artifactStore,
      trustedSigners,
      programFactory: makeProgramFactory(counter),
    });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, ev2],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: async (next) => {
        await store.persist(next);
        controller.abort(new Error('aborted-during-persist'));
      },
      signal: controller.signal,
    }), /aborted-during-persist/);
    assert.ok(store.writes.length <= 1);
    assert.equal(counter.opens, 0, 'cancellation during persistReleaseCheckpoint must block programFactory');
  }
}

// 5. Stale release, forked release, invalid signature, untrusted signer -> 0 checkpoint writes, old state preserved.
{
  const dual = await buildSignedV3({ surfaces: ['browser-webgpu'] });
  const ev1 = await signEvent(dual.capsule, dual.release, { sequence: 1 });
  const ev2 = await signEvent(dual.capsule, dual.release, { sequence: 2, previousEventDigest: ev1.digest, action: 'promoted' });
  const ev1Fork = await signEvent(dual.capsule, dual.release, { sequence: 1, issuedAtUtc: '2026-09-02T00:00:00.000Z' });
  const ev1Untrusted = await signEvent(dual.capsule, dual.release, { sequence: 1, signer: untrustedSigner });
  const ev1BadSig = { ...ev1, signature: ev2.signature };

  const dev = makeDevice('browser-webgpu');
  const counter = { opens: 0 };
  const rt = createDopplerRuntime({ device: dev.port, artifactStore: dual.artifactStore, trustedSigners, programFactory: makeProgramFactory(counter) });

  // Stale (seq 1 vs minSeq=2, ckpt=2)
  {
    const initial = { sequence: 2, digest: ev2.digest };
    const store = createCheckpointStore(initial);
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 2, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /rolled back|checkpoint/i);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
  }

  // Forked (seq 1 different digest)
  {
    const initial = { sequence: 1, digest: ev1.digest };
    const store = createCheckpointStore(initial);
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1Fork],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /checkpoint/i);
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
  }

  // Invalid signature & untrusted signer
  for (const badEvent of [ev1BadSig, ev1Untrusted]) {
    const initial = { sequence: 1, digest: ev1.digest };
    const store = createCheckpointStore(initial);
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [badEvent],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }));
    assert.deepEqual(store.get(), initial);
    assert.equal(store.writes.length, 0);
  }
  assert.equal(counter.opens, 0);
}

// 6. Anti-rollback preserved: authenticated denial (revoked / blocked seq 2) STILL persists seq 2 BEFORE device inspection.
{
  const dual = await buildSignedV3({ surfaces: ['browser-webgpu'] });
  const ev1 = await signEvent(dual.capsule, dual.release, { sequence: 1 });
  for (const action of ['revoked', 'blocked']) {
    const denied = await signEvent(dual.capsule, dual.release, { sequence: 2, previousEventDigest: ev1.digest, action });
    const store = createCheckpointStore({ sequence: 1, digest: ev1.digest });
    let deviceInspected = false;
    const rt = createDopplerRuntime({
      device: { getProfile() { deviceInspected = true; throw new Error('must not inspect device on authenticated denial'); } },
      artifactStore: dual.artifactStore,
      trustedSigners,
      programFactory: async () => { throw new Error('must not create program on denial'); },
    });
    await assert.rejects(rt.openCapsule(dual.capsule, {
      releaseEvents: [ev1, denied],
      releaseTrustedSigners: trustedSigners,
      releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: store.get() },
      persistReleaseCheckpoint: store.persist,
    }), /blocked/i);
    assert.equal(deviceInspected, false);
    assert.deepEqual(store.get(), { sequence: 2, digest: denied.digest });
    assert.equal(store.writes.length, 1);
  }
}

// 7. Missing persistReleaseCheckpoint fails before device inspection; throwing persistReleaseCheckpoint fails before programFactory.
{
  const dual = await buildSignedV3({ surfaces: ['browser-webgpu'] });
  const ev1 = await signEvent(dual.capsule, dual.release, { sequence: 1 });

  let deviceInspected = false;
  const noCallbackRt = createDopplerRuntime({
    device: { getProfile() { deviceInspected = true; throw new Error('must not inspect device without persistReleaseCheckpoint'); } },
    artifactStore: dual.artifactStore,
    trustedSigners,
    programFactory: async () => { throw new Error('must not create program'); },
  });
  await assert.rejects(noCallbackRt.openCapsule(dual.capsule, {
    releaseEvents: [ev1],
    releaseTrustedSigners: trustedSigners,
    releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: { sequence: 0, digest: null } },
  }), /persistReleaseCheckpoint/);
  assert.equal(deviceInspected, false);

  const counter = { opens: 0 };
  const dev = makeDevice('browser-webgpu');
  const throwingRt = createDopplerRuntime({
    device: dev.port,
    artifactStore: dual.artifactStore,
    trustedSigners,
    programFactory: makeProgramFactory(counter),
  });
  await assert.rejects(throwingRt.openCapsule(dual.capsule, {
    releaseEvents: [ev1],
    releaseTrustedSigners: trustedSigners,
    releasePolicy: { now: NOW_UTC, minimumSequence: 1, checkpoint: { sequence: 0, digest: null } },
    acceptedTargetPlanDigests: [hashTargetPlan(dual.targetPlan)],
    persistReleaseCheckpoint: async () => { throw new Error('checkpoint write failed'); },
  }), /checkpoint write failed/);
  assert.equal(counter.opens, 0);
}

console.log('capsule-checkpoint-admission.test: ok');
