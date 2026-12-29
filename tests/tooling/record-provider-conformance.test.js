import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { computeCanonicalJsonSha256 } from '../../tools/lib/canonical-json.js';
import {
  PROVIDER_CONFORMANCE_EVIDENCE_CLASSES,
} from '../../tools/lib/provider-conformance-evidence.js';
import {
  parseArgs,
  recordProviderConformanceCapture,
} from '../../tools/record-provider-conformance.js';

const SOURCE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const NOW = new Date('2026-08-16T00:00:00.000Z');
const ARTIFACT_ID = `sha256:${'a'.repeat(64)}`;
const EXECUTION_ID = `sha256:${'b'.repeat(64)}`;
const ENVIRONMENT_ID = `sha256:${'c'.repeat(64)}`;
const TOKENIZER_ID = `sha256:${'d'.repeat(64)}`;
const GRAPH_ID = `sha256:${'e'.repeat(64)}`;
const POLICY_ID = `sha256:${'f'.repeat(64)}`;
const OUTPUT_ID = `sha256:${'1'.repeat(64)}`;
const HARNESS_REVISION = '2'.repeat(40);

async function writeJson(filePath, value) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, `${JSON.stringify(value, null, 2)}\n`, 'utf8');
}

async function writeText(filePath) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, 'fixture\n', 'utf8');
}

function capture(overrides = {}) {
  return {
    schema: 'doppler.provider-conformance-capture/v2',
    suiteId: 'qwen35-generation-browser-node',
    laneId: 'browser-webgpu',
    qualifiedAtUtc: '2026-08-15T21:00:00.000Z',
    expiresAtUtc: '2026-09-14T21:00:00.000Z',
    evidence: {
      modelContract: 'evidence/model-contract.json',
      resolutionIdentity: 'evidence/resolution-identity.json',
      operations: 'evidence/operations.json',
      lifecycle: 'evidence/lifecycle.json',
      correctness: 'evidence/correctness.json',
      providerReceipt: 'evidence/provider-receipt.json',
    },
    ...overrides,
  };
}

function providerReceipt(overrides = {}) {
  return {
    receiptVersion: 'doppler-provider-receipt-v1',
    receiptId: 'provider-receipt-fixture',
    source: 'local',
    model: { id: 'qwen-3-5-0-8b-q4k-ehaf16', hash: ARTIFACT_ID },
    device: { vendor: 'fixture-vendor' },
    failure: null,
    fallbackDecision: null,
    timestamp: '2026-08-15T19:00:00.000Z',
    resolutionStatus: 'resolved',
    resolution: {
      schema: 'doppler.resolution-identity/v1',
      logicalModelId: 'qwen-3-5-0-8b-q4k-ehaf16',
      resolvedArtifactVariantId: ARTIFACT_ID,
      resolvedExecutionId: EXECUTION_ID,
    },
    ...overrides,
  };
}

function observationsFor(evidenceClass) {
  return {
    modelContract: {
      manifestDigest: ARTIFACT_ID,
      tokenizerDigest: TOKENIZER_ID,
      executionGraphDigest: GRAPH_ID,
      runtimePolicyDigest: POLICY_ID,
      artifactValidated: true,
      tokenizerIdentityMatched: true,
      executionGraphIdentityMatched: true,
      runtimePolicyExplicit: true,
    },
    resolutionIdentity: {
      logicalModelResolved: true,
      manifestVariantMatched: true,
      artifactDigestMatched: true,
      executionDigestMatched: true,
      fallbackUsed: false,
    },
    operations: {
      declaredOperations: ['prefill', 'decode'],
      observedOperations: ['prefill', 'decode'],
      unsupportedOperationUsed: false,
    },
    lifecycle: {
      load: 'passed',
      execute: 'passed',
      unload: 'passed',
      repeatedSessions: 5,
      minimumRepeatedSessions: 3,
    },
    correctness: {
      correctnessClass: 'exact-token',
      referenceOutputDigest: OUTPUT_ID,
      providerOutputDigest: OUTPUT_ID,
      tokenParityPassed: true,
      deterministicContinuationPassed: true,
    },
  }[evidenceClass];
}

function semanticReceipt(evidenceClass, receiptDigest, overrides = {}) {
  return {
    schema: 'doppler.provider-conformance-evidence/v1',
    evidenceClass,
    suiteId: 'qwen35-generation-browser-node',
    laneId: 'browser-webgpu',
    workload: 'generation',
    logicalModelId: 'qwen-3-5-0-8b-q4k-ehaf16',
    manifestVariantId: 'qwen-3-5-0-8b-q4k-ehaf16-mv-48ade0e66f84',
    resolvedArtifactVariantId: ARTIFACT_ID,
    resolvedExecutionId: EXECUTION_ID,
    implementationId: 'chromium-webgpu',
    harnessRevision: HARNESS_REVISION,
    environmentFingerprint: ENVIRONMENT_ID,
    providerReceiptDigest: receiptDigest,
    capturedAtUtc: '2026-08-15T20:00:00.000Z',
    result: { passed: true },
    observations: observationsFor(evidenceClass),
    ...overrides,
  };
}

function isolateFixturePolicy(sourcePolicy) {
  const policy = structuredClone(sourcePolicy);
  for (const suite of policy.suites) {
    suite.resolvedArtifactVariantId = null;
    suite.promotion = null;
    suite.claimAllowed = false;
    suite.providers = [];
    suite.blockers = [
      'resolved-manifest-sha256-missing',
      ...suite.requiredProviderLaneIds.map((laneId) => (
        laneId === 'browser-webgpu'
          ? 'browser-provider-qualification-receipt-missing'
          : laneId === 'node-webgpu'
            ? 'node-provider-qualification-receipt-missing'
            : `${laneId}-qualification-receipt-missing`
      )),
      'cross-provider-resolution-lifecycle-correctness-evidence-missing',
    ];
  }
  return policy;
}

async function writeLaneCapture(repoRoot, capturePath, options = {}) {
  const laneId = options.laneId ?? 'browser-webgpu';
  const evidencePrefix = options.evidencePrefix ?? (laneId === 'browser-webgpu' ? 'evidence' : `evidence-${laneId}`);
  const captureValue = capture({
    laneId,
    evidence: {
      modelContract: `${evidencePrefix}/model-contract.json`,
      resolutionIdentity: `${evidencePrefix}/resolution-identity.json`,
      operations: `${evidencePrefix}/operations.json`,
      lifecycle: `${evidencePrefix}/lifecycle.json`,
      correctness: `${evidencePrefix}/correctness.json`,
      providerReceipt: `${evidencePrefix}/provider-receipt.json`,
    },
    ...(options.captureOverrides ?? {}),
  });
  const execution = providerReceipt(options.providerReceiptOverrides ?? {});
  const receiptDigest = computeCanonicalJsonSha256(execution);
  await writeJson(path.join(repoRoot, captureValue.evidence.providerReceipt), execution);
  for (const evidenceClass of PROVIDER_CONFORMANCE_EVIDENCE_CLASSES) {
    const base = semanticReceipt(evidenceClass, receiptDigest, {
      laneId,
      implementationId: options.implementationId ?? (laneId === 'node-webgpu' ? 'node-dawn-webgpu' : 'chromium-webgpu'),
      ...(options.semanticOverrides?.[evidenceClass] ?? {}),
    });
    if (options.mutateSemantic?.[evidenceClass]) {
      options.mutateSemantic[evidenceClass](base);
    }
    await writeJson(path.join(repoRoot, captureValue.evidence[evidenceClass]), base);
  }
  await writeJson(capturePath, captureValue);
  return captureValue;
}

async function createFixture(options = {}) {
  const repoRoot = await fs.mkdtemp(path.join(os.tmpdir(), 'doppler-provider-record-'));
  const sourcePolicy = options.sourcePolicy ?? JSON.parse(await fs.readFile(
    path.join(SOURCE_ROOT, 'tools/policies/provider-conformance.json'),
    'utf8'
  ));
  const policy = isolateFixturePolicy(sourcePolicy);
  const policyPath = path.join(repoRoot, 'tools/policies/provider-conformance.json');
  const capturePath = path.join(repoRoot, 'capture.json');
  const outputPolicyPath = path.join(repoRoot, 'provider-conformance.next.json');
  await writeJson(policyPath, policy);
  for (const lane of policy.providerLanes) await writeText(path.join(repoRoot, lane.contractPath));
  for (const suite of policy.suites) {
    await writeText(path.join(repoRoot, suite.workloadContractPath));
  }
  await writeLaneCapture(repoRoot, capturePath);
  return { repoRoot, policyPath, capturePath, outputPolicyPath };
}

async function withFixture(run, options = {}) {
  const fixture = await createFixture(options);
  try {
    await run(fixture);
  } finally {
    await fs.rm(fixture.repoRoot, { recursive: true, force: true });
  }
}

await withFixture(async (fixture) => {
  const result = await recordProviderConformanceCapture({ ...fixture, now: NOW });
  assert.equal(result.claimAllowed, false);
  assert.equal(result.positiveCapture, true);
  assert.equal(result.resolvedArtifactVariantId, ARTIFACT_ID);
  assert.equal(result.resolvedExecutionId, EXECUTION_ID);
  const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
  const suite = output.suites.find((entry) => entry.id === capture().suiteId);
  const provider = suite.providers[0];
  assert.equal(provider.implementationId, 'chromium-webgpu');
  assert.equal(provider.harnessRevision, HARNESS_REVISION);
  assert.equal(provider.environmentFingerprint, ENVIRONMENT_ID);
  assert.deepEqual(provider.operations, ['prefill', 'decode']);
  assert.deepEqual(provider.lifecycle, { load: 'passed', execute: 'passed', unload: 'passed' });
  assert.deepEqual(provider.correctness, { class: 'exact-token', passed: true });
  assert.equal(provider.evidence.promotion, null);
  assert.match(provider.evidence.modelContract.digest, /^sha256:[0-9a-f]{64}$/);
  assert.ok(provider.blockers.includes('provider-promotion-evidence-missing'));
  // Recording 1 of 2 required lanes keeps the cross-provider missing blocker.
  assert.equal(suite.claimAllowed, false);
  assert.ok(suite.blockers.includes('cross-provider-resolution-lifecycle-correctness-evidence-missing'));
  assert.ok(suite.blockers.includes('node-provider-qualification-receipt-missing'));
  assert.ok(suite.blockers.includes('browser-webgpu-provider-candidate-recorded-not-promoted'));
  assert.ok(!suite.blockers.includes('browser-provider-qualification-receipt-missing'));
  assert.ok(!suite.blockers.includes('resolved-manifest-sha256-missing'));
});

// Recording both required lanes with positive captures clears the cross-provider missing blocker
// while keeping both candidate-not-promoted blockers and claimAllowed: false; replacing a lane
// with a negative capture re-establishes the cross-provider missing blocker.
await withFixture(async (fixture) => {
  await recordProviderConformanceCapture({ ...fixture, now: NOW });
  await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
  const nodeCapturePath = path.join(fixture.repoRoot, 'capture-node.json');
  await writeLaneCapture(fixture.repoRoot, nodeCapturePath, { laneId: 'node-webgpu' });
  const nodeResult = await recordProviderConformanceCapture({
    ...fixture,
    capturePath: nodeCapturePath,
    now: NOW,
  });
  assert.equal(nodeResult.claimAllowed, false);
  assert.equal(nodeResult.positiveCapture, true);
  const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
  const suite = output.suites.find((entry) => entry.id === capture().suiteId);
  assert.equal(suite.claimAllowed, false);
  assert.equal(suite.promotion, null);
  assert.equal(suite.providers.length, 2);
  assert.ok(!suite.blockers.includes('cross-provider-resolution-lifecycle-correctness-evidence-missing'));
  assert.ok(!suite.blockers.includes('browser-provider-qualification-receipt-missing'));
  assert.ok(!suite.blockers.includes('node-provider-qualification-receipt-missing'));
  assert.ok(suite.blockers.includes('browser-webgpu-provider-candidate-recorded-not-promoted'));
  assert.ok(suite.blockers.includes('node-webgpu-provider-candidate-recorded-not-promoted'));

  // Replacing the second lane with a failed semantic gate restores the cross-provider blocker once.
  await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
  const failedNodeCapturePath = path.join(fixture.repoRoot, 'capture-node-failed.json');
  await writeLaneCapture(fixture.repoRoot, failedNodeCapturePath, {
    laneId: 'node-webgpu',
    evidencePrefix: 'evidence-node-failed',
    mutateSemantic: {
      lifecycle(receipt) {
        receipt.observations.unload = 'failed';
        receipt.result.passed = false;
      },
    },
  });
  const replaced = await recordProviderConformanceCapture({
    ...fixture,
    capturePath: failedNodeCapturePath,
    replace: true,
    now: NOW,
  });
  assert.equal(replaced.positiveCapture, false);
  const replacedOutput = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
  const replacedSuite = replacedOutput.suites.find((entry) => entry.id === capture().suiteId);
  assert.equal(replacedSuite.claimAllowed, false);
  assert.equal(
    replacedSuite.blockers.filter((b) => b === 'cross-provider-resolution-lifecycle-correctness-evidence-missing').length,
    1
  );
  assert.ok(replacedSuite.blockers.includes('browser-webgpu-provider-candidate-recorded-not-promoted'));
  assert.ok(replacedSuite.blockers.includes('node-webgpu-provider-candidate-recorded-not-promoted'));

  // Recovering the second lane with a fresh positive capture clears the cross-provider blocker again.
  await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
  const recoveredNodeCapturePath = path.join(fixture.repoRoot, 'capture-node-recovered.json');
  await writeLaneCapture(fixture.repoRoot, recoveredNodeCapturePath, {
    laneId: 'node-webgpu',
    evidencePrefix: 'evidence-node-recovered',
  });
  const recovered = await recordProviderConformanceCapture({
    ...fixture,
    capturePath: recoveredNodeCapturePath,
    replace: true,
    now: NOW,
  });
  assert.equal(recovered.positiveCapture, true);
  assert.equal(recovered.claimAllowed, false);
  const recoveredOutput = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
  const recoveredSuite = recoveredOutput.suites.find((entry) => entry.id === capture().suiteId);
  assert.equal(recoveredSuite.claimAllowed, false);
  assert.ok(!recoveredSuite.blockers.includes('cross-provider-resolution-lifecycle-correctness-evidence-missing'));
  assert.ok(recoveredSuite.blockers.includes('browser-webgpu-provider-candidate-recorded-not-promoted'));
  assert.ok(recoveredSuite.blockers.includes('node-webgpu-provider-candidate-recorded-not-promoted'));
});

// Earlier lane semantic failures (modelContract, resolutionIdentity, or repeatedSessions < minimum
// even when all lifecycle stages and correctness pass and stored provider blockers omit *-gate-failed)
// prevent clearing cross-provider-resolution-lifecycle-correctness-evidence-missing when lane 2 passes.
for (const [label, mutateSemantic] of [
  ['modelContract-gate-failed', {
    modelContract(receipt) {
      receipt.observations.artifactValidated = false;
      receipt.result.passed = false;
    },
  }],
  ['resolutionIdentity-gate-failed', {
    resolutionIdentity(receipt) {
      receipt.observations.fallbackUsed = true;
      receipt.result.passed = false;
    },
  }],
  ['lifecycle-repeated-sessions-below-minimum', {
    lifecycle(receipt) {
      receipt.observations.repeatedSessions = 2;
      receipt.result.passed = false;
    },
  }],
]) {
  await withFixture(async (fixture) => {
    const failedBrowserCapturePath = path.join(fixture.repoRoot, `capture-browser-${label}.json`);
    await writeLaneCapture(fixture.repoRoot, failedBrowserCapturePath, {
      laneId: 'browser-webgpu',
      evidencePrefix: `evidence-browser-${label}`,
      mutateSemantic,
    });
    const browserResult = await recordProviderConformanceCapture({
      ...fixture,
      capturePath: failedBrowserCapturePath,
      now: NOW,
    });
    assert.equal(browserResult.positiveCapture, false, `${label}: browser capture must be negative`);
    // Strip stored *-gate-failed blockers from lane 1 to prove validator-derived reasons are used.
    const intermediatePolicy = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const intermediateSuite = intermediatePolicy.suites.find((entry) => entry.id === capture().suiteId);
    intermediateSuite.providers[0].blockers = ['provider-promotion-evidence-missing'];
    await writeJson(fixture.policyPath, intermediatePolicy);

    const nodeCapturePath = path.join(fixture.repoRoot, `capture-node-${label}.json`);
    await writeLaneCapture(fixture.repoRoot, nodeCapturePath, {
      laneId: 'node-webgpu',
      evidencePrefix: `evidence-node-${label}`,
    });
    const nodeResult = await recordProviderConformanceCapture({
      ...fixture,
      capturePath: nodeCapturePath,
      now: NOW,
    });
    assert.equal(nodeResult.positiveCapture, true, `${label}: incoming node capture is positive`);
    const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const suite = output.suites.find((entry) => entry.id === capture().suiteId);
    assert.equal(suite.claimAllowed, false);
    assert.equal(
      suite.blockers.filter((b) => b === 'cross-provider-resolution-lifecycle-correctness-evidence-missing').length,
      1,
      `${label}: earlier lane validator failure must keep cross-provider missing blocker once`
    );
  });
}

// Prior lane missing evidence (evidence.modelContract = null) or expired capture also prevents
// clearing cross-provider-resolution-lifecycle-correctness-evidence-missing when lane 2 passes.
for (const [label, mutatePriorProvider] of [
  ['prior-null-modelContract-evidence', (prior) => {
    prior.evidence.modelContract = null;
  }],
  ['prior-expired-capture', (prior) => {
    prior.qualifiedAtUtc = '2026-06-01T00:00:00.000Z';
    prior.expiresAtUtc = '2026-07-01T00:00:00.000Z';
  }],
]) {
  await withFixture(async (fixture) => {
    await recordProviderConformanceCapture({ ...fixture, now: NOW });
    const intermediatePolicy = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const intermediateSuite = intermediatePolicy.suites.find((entry) => entry.id === capture().suiteId);
    mutatePriorProvider(intermediateSuite.providers[0]);
    await writeJson(fixture.policyPath, intermediatePolicy);

    const nodeCapturePath = path.join(fixture.repoRoot, `capture-node-${label}.json`);
    await writeLaneCapture(fixture.repoRoot, nodeCapturePath, {
      laneId: 'node-webgpu',
      evidencePrefix: `evidence-node-${label}`,
    });
    const nodeResult = await recordProviderConformanceCapture({
      ...fixture,
      capturePath: nodeCapturePath,
      now: NOW,
    });
    assert.equal(nodeResult.positiveCapture, true, `${label}: incoming node capture is positive`);
    const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const suite = output.suites.find((entry) => entry.id === capture().suiteId);
    assert.equal(suite.claimAllowed, false);
    assert.equal(
      suite.blockers.filter((b) => b === 'cross-provider-resolution-lifecycle-correctness-evidence-missing').length,
      1,
      `${label}: prior lane validator failure must keep cross-provider missing blocker once`
    );
  });
}

// Single required core lane (missing the other core lane) must NOT clear cross-provider blocker.
for (const singleLaneId of ['browser-webgpu', 'node-webgpu']) {
  const sourcePolicy = JSON.parse(await fs.readFile(
    path.join(SOURCE_ROOT, 'tools/policies/provider-conformance.json'),
    'utf8'
  ));
  const targetSuite = sourcePolicy.suites.find((entry) => entry.id === capture().suiteId);
  targetSuite.requiredProviderLaneIds = [singleLaneId];
  await withFixture(async (fixture) => {
    const singleCapturePath = path.join(fixture.repoRoot, `capture-single-${singleLaneId}.json`);
    await writeLaneCapture(fixture.repoRoot, singleCapturePath, {
      laneId: singleLaneId,
      evidencePrefix: `evidence-single-${singleLaneId}`,
    });
    const result = await recordProviderConformanceCapture({
      ...fixture,
      capturePath: singleCapturePath,
      now: NOW,
    });
    assert.equal(result.positiveCapture, true);
    assert.equal(result.claimAllowed, false);
    const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const suite = output.suites.find((entry) => entry.id === capture().suiteId);
    assert.equal(
      suite.blockers.filter((b) => b === 'cross-provider-resolution-lifecycle-correctness-evidence-missing').length,
      1,
      `single lane ${singleLaneId} must keep cross-provider missing blocker`
    );
  }, { sourcePolicy });
}

// Optional extra required lane (e.g. doe alongside both core lanes) must also be positive before
// clearing cross-provider-resolution-lifecycle-correctness-evidence-missing.
{
  const sourcePolicy = JSON.parse(await fs.readFile(
    path.join(SOURCE_ROOT, 'tools/policies/provider-conformance.json'),
    'utf8'
  ));
  const targetSuite = sourcePolicy.suites.find((entry) => entry.id === capture().suiteId);
  targetSuite.requiredProviderLaneIds = ['browser-webgpu', 'node-webgpu', 'doe'];
  await withFixture(async (fixture) => {
    await recordProviderConformanceCapture({ ...fixture, now: NOW });
    await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
    const nodeCapturePath = path.join(fixture.repoRoot, 'capture-node-with-doe.json');
    await writeLaneCapture(fixture.repoRoot, nodeCapturePath, {
      laneId: 'node-webgpu',
      evidencePrefix: 'evidence-node-with-doe',
    });
    await recordProviderConformanceCapture({
      ...fixture,
      capturePath: nodeCapturePath,
      now: NOW,
    });
    const twoLaneOutput = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const twoLaneSuite = twoLaneOutput.suites.find((entry) => entry.id === capture().suiteId);
    assert.ok(
      twoLaneSuite.blockers.includes('cross-provider-resolution-lifecycle-correctness-evidence-missing'),
      'missing optional required lane doe must keep cross-provider missing blocker'
    );

    await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
    const doeCapturePath = path.join(fixture.repoRoot, 'capture-doe.json');
    await writeLaneCapture(fixture.repoRoot, doeCapturePath, {
      laneId: 'doe',
      implementationId: 'doe-native-webgpu',
      evidencePrefix: 'evidence-doe',
    });
    await recordProviderConformanceCapture({
      ...fixture,
      capturePath: doeCapturePath,
      now: NOW,
    });
    const threeLaneOutput = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
    const threeLaneSuite = threeLaneOutput.suites.find((entry) => entry.id === capture().suiteId);
    assert.equal(threeLaneSuite.claimAllowed, false);
    assert.ok(
      !threeLaneSuite.blockers.includes('cross-provider-resolution-lifecycle-correctness-evidence-missing'),
      'all three required positive lanes clear cross-provider missing blocker'
    );
    assert.ok(threeLaneSuite.blockers.includes('doe-provider-candidate-recorded-not-promoted'));
  }, { sourcePolicy });
}

// Recording a 2nd lane with a failed semantic gate (positiveCapture === false) does NOT clear
// cross-provider-resolution-lifecycle-correctness-evidence-missing.
await withFixture(async (fixture) => {
  await recordProviderConformanceCapture({ ...fixture, now: NOW });
  await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
  const nodeCapturePath = path.join(fixture.repoRoot, 'capture-node-failed.json');
  await writeLaneCapture(fixture.repoRoot, nodeCapturePath, {
    laneId: 'node-webgpu',
    mutateSemantic: {
      lifecycle(receipt) {
        receipt.observations.unload = 'failed';
        receipt.result.passed = false;
      },
    },
  });
  const nodeResult = await recordProviderConformanceCapture({
    ...fixture,
    capturePath: nodeCapturePath,
    now: NOW,
  });
  assert.equal(nodeResult.claimAllowed, false);
  assert.equal(nodeResult.positiveCapture, false);
  assert.ok(nodeResult.blockers.includes('lifecycle-gate-failed'));
  const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
  const suite = output.suites.find((entry) => entry.id === capture().suiteId);
  assert.equal(suite.claimAllowed, false);
  assert.ok(suite.blockers.includes('cross-provider-resolution-lifecycle-correctness-evidence-missing'));
  assert.ok(suite.blockers.includes('browser-webgpu-provider-candidate-recorded-not-promoted'));
  assert.ok(suite.blockers.includes('node-webgpu-provider-candidate-recorded-not-promoted'));
});

// Fixture isolation: a live recorded provider on a non-target suite pointing at repo-retained
// evidence paths not copied into os.tmpdir() does not break temp fixture validation.
{
  const sourcePolicy = JSON.parse(await fs.readFile(
    path.join(SOURCE_ROOT, 'tools/policies/provider-conformance.json'),
    'utf8'
  ));
  const nonTargetSuite = sourcePolicy.suites.find((entry) => entry.id === 'embeddinggemma-browser-node');
  assert.ok(nonTargetSuite);
  nonTargetSuite.resolvedArtifactVariantId = ARTIFACT_ID;
  nonTargetSuite.providers.push({
    laneId: 'browser-webgpu',
    resolvedArtifactVariantId: ARTIFACT_ID,
    resolvedExecutionId: EXECUTION_ID,
    evidence: {
      providerReceipt: {
        path: 'reports/provider-conformance/nonexistent-live-evidence.json',
        digest: ARTIFACT_ID,
      },
    },
    claimAllowed: false,
    blockers: ['provider-promotion-evidence-missing'],
  });
  await withFixture(async (fixture) => {
    const result = await recordProviderConformanceCapture({ ...fixture, now: NOW });
    assert.equal(result.claimAllowed, false);
    assert.equal(result.positiveCapture, true);
  }, { sourcePolicy });
}

await withFixture(async (fixture) => {
  await writeJson(
    path.join(fixture.repoRoot, capture().evidence.modelContract),
    { fixture: true }
  );
  await assert.rejects(
    () => recordProviderConformanceCapture({ ...fixture, now: NOW }),
    /modelContract evidence is invalid.*schema is required/
  );
  await assert.rejects(() => fs.stat(fixture.outputPolicyPath));
});

await withFixture(async (fixture) => {
  const evidencePath = path.join(fixture.repoRoot, capture().evidence.lifecycle);
  const receiptDigest = computeCanonicalJsonSha256(providerReceipt());
  await writeJson(evidencePath, semanticReceipt('lifecycle', receiptDigest, {
    environmentFingerprint: `sha256:${'9'.repeat(64)}`,
  }));
  await assert.rejects(
    () => recordProviderConformanceCapture({ ...fixture, now: NOW }),
    /lifecycle evidence is invalid.*environmentFingerprint does not match/
  );
});

await withFixture(async (fixture) => {
  const evidencePath = path.join(fixture.repoRoot, capture().evidence.lifecycle);
  const receiptDigest = computeCanonicalJsonSha256(providerReceipt());
  const receipt = semanticReceipt('lifecycle', receiptDigest);
  receipt.observations.unload = 'failed';
  receipt.result.passed = false;
  await writeJson(evidencePath, receipt);
  const result = await recordProviderConformanceCapture({ ...fixture, now: NOW });
  assert.equal(result.positiveCapture, false);
  assert.ok(result.blockers.includes('lifecycle-gate-failed'));
  const output = JSON.parse(await fs.readFile(fixture.outputPolicyPath, 'utf8'));
  assert.equal(output.suites[0].providers[0].lifecycle.unload, 'failed');
});

await withFixture(async (fixture) => {
  const receiptPath = path.join(fixture.repoRoot, capture().evidence.providerReceipt);
  const fallbackReceipt = providerReceipt({
    source: 'fallback',
    fallbackDecision: { executed: true },
  });
  await writeJson(receiptPath, fallbackReceipt);
  await assert.rejects(
    () => recordProviderConformanceCapture({ ...fixture, now: NOW }),
    /not a passing local execution/
  );
});

await withFixture(async (fixture) => {
  await recordProviderConformanceCapture({ ...fixture, now: NOW });
  await fs.copyFile(fixture.outputPolicyPath, fixture.policyPath);
  await assert.rejects(
    () => recordProviderConformanceCapture({ ...fixture, now: NOW }),
    /already contains provider lane browser-webgpu/
  );
  const replaced = await recordProviderConformanceCapture({
    ...fixture,
    now: NOW,
    replace: true,
  });
  assert.equal(replaced.claimAllowed, false);
});

assert.throws(
  () => parseArgs(['--capture', 'capture.json', '--out', 'tools/policies/provider-conformance.json']),
  /explicit --apply/
);
assert.equal(
  parseArgs(['--capture', 'capture.json', '--apply']).outputPolicyPath,
  path.join(SOURCE_ROOT, 'tools/policies/provider-conformance.json')
);

console.log('record-provider-conformance.test: ok');
