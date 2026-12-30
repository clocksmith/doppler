import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { createTrainingConfig } from '../../src/config/training-defaults.js';
import {
  createDistillArtifactSession,
  createUlArtifactSession,
  toPosixRelativePath,
} from '../../src/experimental/training/artifacts.js';

// 1. Windows path semantics (path.win32) must serialize relative paths with forward slashes.
assert.equal(
  toPosixRelativePath(
    'C:\\work\\doppler',
    'C:\\work\\doppler\\reports\\training\\ul\\cleanup-test-1\\stage1-joint_2026-03-01T00-00-00.000Z',
    path.win32
  ),
  'reports/training/ul/cleanup-test-1/stage1-joint_2026-03-01T00-00-00.000Z'
);
assert.match(
  toPosixRelativePath(
    'C:\\work\\doppler',
    'C:\\work\\doppler\\reports\\training\\ul\\cleanup-test-1\\stage1-joint_2026-03-01T00-00-00.000Z',
    path.win32
  ),
  /^reports\/training\/ul\//
);
assert.equal(
  toPosixRelativePath(
    'C:\\work\\doppler',
    'C:\\work\\doppler\\reports\\training\\distill\\stage-a_2026\\metrics.ndjson',
    path.win32
  ),
  'reports/training/distill/stage-a_2026/metrics.ndjson'
);
assert.equal(
  toPosixRelativePath(
    'C:\\work\\doppler',
    'C:\\work\\other\\stage1\\ul_stage1_manifest.json',
    path.win32
  ),
  '../other/stage1/ul_stage1_manifest.json'
);
assert.equal(
  toPosixRelativePath(
    '/work/doppler',
    '/work/doppler/reports/training/ul/stage1-joint_2026',
    path.posix
  ),
  'reports/training/ul/stage1-joint_2026'
);

// 2. Every relative(process.cwd(), ...) in artifacts.js must route through toPosixRelativePath.
const artifactsSource = await readFile(
  new URL('../../src/experimental/training/artifacts.js', import.meta.url),
  'utf8'
);
assert.doesNotMatch(
  artifactsSource,
  /\brelative\(\s*process\.cwd\(\)/,
  'artifacts.js must format cwd-relative saved paths via toPosixRelativePath'
);

// 3. End-to-end UL and distill sessions emit forward-slash relative paths without rewriting caller inputs.
const tempRoot = await mkdtemp(path.join(tmpdir(), 'doppler-training-paths-'));
try {
  const ulStage1Config = createTrainingConfig({
    training: {
      enabled: true,
      ul: { enabled: true, stage: 'stage1-joint', artifactDir: tempRoot },
    },
  });
  const ulStage1Session = await createUlArtifactSession({
    config: ulStage1Config,
    stage: 'stage1-joint',
    runOptions: {
      ulArtifactDir: tempRoot,
      modelId: 'toy-model',
      timestamp: '2026-03-01T00:00:00.000Z',
      batchSize: 1,
      epochs: 1,
      maxSteps: 1,
    },
  });
  const ulStage1Entry = {
    schemaVersion: 1,
    step: 1,
    epoch: 0,
    batch: 1,
    objective: 'ul-stage1-joint',
    total_loss: 0.1,
    step_time_ms: 1,
    forward_ms: 0.5,
    backward_ms: 0.4,
    ul_stage: 'stage1-joint',
    lambda: 5,
    loss_total: 0.1,
    loss_prior: 0.01,
    loss_decoder: 0.05,
    loss_recon: 0.04,
    latent_bitrate_proxy: 1,
    coeff_ce: 1,
    coeff_prior: 1,
    coeff_decoder: 1,
    coeff_recon: 1,
    schedule_step_index: 0,
    latent_clean_mean: 0.1,
    latent_clean_std: 0.2,
    latent_noise_mean: 0.01,
    latent_noise_std: 0.3,
    latent_noisy_mean: 0.11,
    latent_noisy_std: 0.22,
    latent_shape: [2, 3],
    latent_clean_values: [0.5, 0.1, -0.3, 0.2, 0.4, -0.1],
    latent_noise_values: [0.01, -0.02, 0.03, -0.04, 0.02, -0.01],
    latent_noisy_values: [0.51, 0.08, -0.27, 0.16, 0.42, -0.11],
  };
  await ulStage1Session.appendStep(ulStage1Entry);
  const ulStage1 = await ulStage1Session.finalize([ulStage1Entry]);
  const ulStage1Manifest = JSON.parse(
    await readFile(path.resolve(process.cwd(), ulStage1.manifestPath), 'utf8')
  );

  for (const field of [
    ulStage1.runDir,
    ulStage1.metricsPath,
    ulStage1.manifestPath,
    ulStage1Manifest.metrics.stepMetricsPath,
    ulStage1Manifest.latentDataset.path,
  ]) {
    assert.ok(typeof field === 'string' && field.length > 0);
    assert.ok(!field.includes('\\'), `expected forward slashes only, got: ${field}`);
  }
  assert.equal(ulStage1Manifest.runtimeDump.artifactDir, tempRoot);

  const ulStage2Config = createTrainingConfig({
    training: {
      enabled: true,
      ul: {
        enabled: true,
        stage: 'stage2-base',
        artifactDir: tempRoot,
        stage1Artifact: ulStage1.manifestPath,
        stage1ArtifactHash: ulStage1.manifestFileHash,
      },
    },
  });
  const ulStage2Session = await createUlArtifactSession({
    config: ulStage2Config,
    stage: 'stage2-base',
    runOptions: {
      ulArtifactDir: tempRoot,
      stage1Artifact: ulStage1.manifestPath,
      stage1ArtifactHash: ulStage1.manifestFileHash,
      modelId: 'toy-model',
      timestamp: '2026-03-01T00:00:01.000Z',
    },
  });
  await ulStage2Session.appendStep({ step: 1, objective: 'ul-stage2-base', total_loss: 0.2 });
  const ulStage2 = await ulStage2Session.finalize([{ step: 1, objective: 'ul-stage2-base', total_loss: 0.2 }]);
  const ulStage2Manifest = JSON.parse(
    await readFile(path.resolve(process.cwd(), ulStage2.manifestPath), 'utf8')
  );
  assert.ok(!ulStage2Manifest.stage1Dependency.path.includes('\\'));
  assert.equal(ulStage2Manifest.runtimeDump.stage1Artifact, ulStage1.manifestPath);

  const distillAConfig = createTrainingConfig({
    training: {
      enabled: true,
      distill: {
        enabled: true,
        stage: 'stage-a',
        teacherModelId: 'teacher-a',
        studentModelId: 'student-a',
        datasetId: 'en-es',
        languagePair: 'en-es',
        artifactDir: tempRoot,
      },
    },
  });
  const distillASession = await createDistillArtifactSession({
    config: distillAConfig,
    stage: 'stage-a',
    runOptions: {
      distillArtifactDir: tempRoot,
      modelId: 'toy-model',
      timestamp: '2026-03-01T00:00:02.000Z',
      batchSize: 1,
      epochs: 1,
      maxSteps: 1,
    },
  });
  const distillEntry = {
    schemaVersion: 1,
    step: 1,
    epoch: 0,
    batch: 1,
    objective: 'kd',
    total_loss: 0.1,
    loss_kd: 0.07,
  };
  await distillASession.appendStep(distillEntry);
  const distillA = await distillASession.finalize([distillEntry]);
  const distillAManifest = JSON.parse(
    await readFile(path.resolve(process.cwd(), distillA.manifestPath), 'utf8')
  );
  for (const field of [
    distillA.runDir,
    distillA.metricsPath,
    distillA.manifestPath,
    distillAManifest.metrics.stepMetricsPath,
  ]) {
    assert.ok(typeof field === 'string' && field.length > 0);
    assert.ok(!field.includes('\\'), `expected forward slashes only, got: ${field}`);
  }
  assert.equal(distillAManifest.runtimeDump.artifactDir, tempRoot);

  const distillBConfig = createTrainingConfig({
    training: {
      enabled: true,
      distill: {
        enabled: true,
        stage: 'stage-b',
        teacherModelId: 'teacher-a',
        studentModelId: 'student-a',
        datasetId: 'en-es',
        languagePair: 'en-es',
        artifactDir: tempRoot,
        stageAArtifact: distillA.manifestPath,
        stageAArtifactHash: distillA.manifestFileHash,
      },
    },
  });
  const distillBSession = await createDistillArtifactSession({
    config: distillBConfig,
    stage: 'stage-b',
    runOptions: {
      distillArtifactDir: tempRoot,
      stageAArtifact: distillA.manifestPath,
      stageAArtifactHash: distillA.manifestFileHash,
      modelId: 'toy-model',
      timestamp: '2026-03-01T00:00:03.000Z',
    },
  });
  await distillBSession.appendStep(distillEntry);
  const distillB = await distillBSession.finalize([distillEntry]);
  const distillBManifest = JSON.parse(
    await readFile(path.resolve(process.cwd(), distillB.manifestPath), 'utf8')
  );
  assert.ok(!distillBManifest.stageADependency.path.includes('\\'));
  assert.equal(distillBManifest.runtimeDump.stageAArtifact, distillA.manifestPath);
} finally {
  await rm(tempRoot, { recursive: true, force: true });
}

console.log('training-artifact-paths.test: ok');
