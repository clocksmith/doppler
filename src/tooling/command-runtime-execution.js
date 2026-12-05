import { cloneJsonValue as cloneRuntimeConfig } from '../formats/clone-json.js';
import { resolveOrderedRuntimeInputs } from './runtime-input-composition.js';
import { createCommandContext } from './command-context.js';
import {
  assertRuntimeInputIntentCompatibility,
  stripLegacyRuntimeIntent,
} from './runtime-intent.js';

function assertCalibrateRuntimeCompatibility(request, runtimeConfig) {
  if (request?.intent !== 'calibrate') {
    return;
  }

  const shared = runtimeConfig?.shared ?? {};
  const debug = shared.debug ?? {};
  const benchmarkRun = shared.benchmark?.run ?? {};
  const violations = [];

  if (debug.trace?.enabled === true) {
    violations.push('runtime.shared.debug.trace.enabled');
  }
  if (debug.pipeline?.enabled === true) {
    violations.push('runtime.shared.debug.pipeline.enabled');
  }
  if (Array.isArray(debug.probes) && debug.probes.length > 0) {
    violations.push('runtime.shared.debug.probes');
  }
  if (debug.profiler?.enabled === true) {
    violations.push('runtime.shared.debug.profiler.enabled');
  }
  if (benchmarkRun.debug === true) {
    violations.push('runtime.shared.benchmark.run.debug');
  }
  if (benchmarkRun.profile === true) {
    violations.push('runtime.shared.benchmark.run.profile');
  }
  if (benchmarkRun.captureMemoryTimeSeries === true) {
    violations.push('runtime.shared.benchmark.run.captureMemoryTimeSeries');
  }

  if (violations.length > 0) {
    throw new Error(
      `tooling command: calibrate intent forbids investigation instrumentation (${violations.join(', ')}). ` +
      'Disable those runtime config fields or use the debug command instead.'
    );
  }
}

function resetRuntimeState(runtimeBridge) {
  if (!runtimeBridge?.setRuntimeConfig) {
    throw new Error('runtime bridge must provide setRuntimeConfig().');
  }

  if (typeof runtimeBridge.resetRuntimeConfig === 'function') {
    runtimeBridge.resetRuntimeConfig();
    return;
  }

  runtimeBridge.setRuntimeConfig(null);
}

function snapshotRuntimeState(runtimeBridge) {
  return {
    runtimeConfig: cloneRuntimeConfig(runtimeBridge.getRuntimeConfig()),
    activeKernelPath: runtimeBridge.getActiveKernelPath
      ? runtimeBridge.getActiveKernelPath()
      : null,
    activeKernelPathSource: runtimeBridge.getActiveKernelPathSource
      ? runtimeBridge.getActiveKernelPathSource()
      : 'none',
    activeKernelPathPolicy: runtimeBridge.getActiveKernelPathPolicy
      ? runtimeBridge.getActiveKernelPathPolicy()
      : null,
  };
}

function restoreRuntimeState(runtimeBridge, snapshot) {
  if (!snapshot) {
    return;
  }
  const errors = [];
  try {
    if (snapshot.runtimeConfig != null) {
      runtimeBridge.setRuntimeConfig(snapshot.runtimeConfig);
    } else {
      resetRuntimeState(runtimeBridge);
    }
  } catch (error) {
    errors.push(error);
  }

  try {
    if (
      snapshot.activeKernelPath !== null
      && typeof runtimeBridge.setActiveKernelPath === 'function'
    ) {
      runtimeBridge.setActiveKernelPath(
        snapshot.activeKernelPath,
        snapshot.activeKernelPathSource,
        snapshot.activeKernelPathPolicy
      );
    } else if (typeof runtimeBridge.setActiveKernelPath === 'function') {
      runtimeBridge.setActiveKernelPath(null, 'none', snapshot.activeKernelPathPolicy);
    }
  } catch (error) {
    errors.push(error);
  }

  if (errors.length === 1) throw errors[0];
  if (errors.length > 1) {
    throw new AggregateError(errors, 'Runtime state restoration failed.', { cause: errors[0] });
  }
}

function resolveExecutionMode(request) {
  return request.command;
}

function resolveExpectedModelType(request) {
  if (request.workload === 'embedding') return 'embedding';
  if (request.workload === 'rerank') return 'rerank';
  return undefined;
}

export async function applyRuntimeInputs(request, runtimeBridge, options = {}) {
  resetRuntimeState(runtimeBridge);
  const resolved = await resolveOrderedRuntimeInputs(runtimeBridge.getRuntimeConfig(), {
    configChain: request.configChain ?? null,
    runtimeProfile: request.runtimeProfile ?? null,
    runtimeConfigUrl: request.runtimeConfigUrl ?? null,
    runtimeConfig: request.runtimeConfig ?? null,
  }, {
    loadRuntimeConfigFromRef: runtimeBridge.loadRuntimeConfigFromRef?.bind(runtimeBridge),
    loadRuntimeProfile: runtimeBridge.loadRuntimeProfile?.bind(runtimeBridge),
    loadRuntimeConfigFromUrl: runtimeBridge.loadRuntimeConfigFromUrl?.bind(runtimeBridge),
  }, options);
  assertRuntimeInputIntentCompatibility(request.intent, resolved.documents);
  const runtimeConfig = stripLegacyRuntimeIntent(resolved.runtime);
  assertCalibrateRuntimeCompatibility(request, runtimeConfig);
  if (resolved.documents.length > 0) {
    runtimeBridge.setRuntimeConfig(runtimeConfig);
  }
  return {
    runtimeConfig,
    documents: resolved.documents,
  };
}

export async function runWithRuntimeIsolation(runtimeBridge, run) {
  const snapshot = snapshotRuntimeState(runtimeBridge);
  let primaryError = null;
  try {
    return await run();
  } catch (error) {
    primaryError = error;
    throw error;
  } finally {
    if (primaryError) {
      try { restoreRuntimeState(runtimeBridge, snapshot); } catch { /* preserve primaryError */ }
    } else {
      restoreRuntimeState(runtimeBridge, snapshot);
    }
  }
}

export function buildSuiteOptions(request, surface = null) {
  const normalizedSurface = typeof surface === 'string' && surface.trim()
    ? surface.trim()
    : null;
  const expectedModelType = resolveExpectedModelType(request);
  const commandContext = createCommandContext(request);
  return {
    mode: resolveExecutionMode(request),
    workload: request.workload,
    command: request.command,
    intent: commandContext.intent,
    commandContext,
    surface: normalizedSurface,
    ...(expectedModelType ? { expectedModelType } : {}),
    inferenceInput: request.inferenceInput ?? undefined,
    modelId: request.modelId ?? undefined,
    trainingTests: request.trainingTests ?? undefined,
    trainingStage: request.trainingStage ?? undefined,
    trainingConfig: request.trainingConfig ?? undefined,
    stage1Artifact: request.stage1Artifact ?? undefined,
    stage1ArtifactHash: request.stage1ArtifactHash ?? undefined,
    ulArtifactDir: request.ulArtifactDir ?? undefined,
    stageAArtifact: request.stageAArtifact ?? undefined,
    stageAArtifactHash: request.stageAArtifactHash ?? undefined,
    distillArtifactDir: request.distillArtifactDir ?? undefined,
    teacherModelId: request.teacherModelId ?? undefined,
    studentModelId: request.studentModelId ?? undefined,
    distillDatasetId: request.distillDatasetId ?? undefined,
    distillDatasetPath: request.distillDatasetPath ?? undefined,
    distillLanguagePair: request.distillLanguagePair ?? undefined,
    distillSourceLangs: request.distillSourceLangs ?? undefined,
    distillTargetLangs: request.distillTargetLangs ?? undefined,
    distillPairAllowlist: request.distillPairAllowlist ?? undefined,
    strictPairContract: request.strictPairContract ?? undefined,
    distillShardIndex: request.distillShardIndex ?? undefined,
    distillShardCount: request.distillShardCount ?? undefined,
    resumeFrom: request.resumeFrom ?? undefined,
    forceResume: request.forceResume ?? undefined,
    forceResumeReason: request.forceResumeReason ?? undefined,
    forceResumeSource: request.forceResumeSource ?? undefined,
    checkpointOperator: request.checkpointOperator ?? undefined,
    trainingSchemaVersion: request.trainingSchemaVersion ?? undefined,
    trainingBenchSteps: request.trainingBenchSteps ?? undefined,
    checkpointEvery: request.checkpointEvery ?? undefined,
    workloadType: request.workloadType ?? undefined,
    modelUrl: request.modelUrl ?? undefined,
    cacheMode: request.cacheMode ?? null,
    loadMode: request.loadMode ?? null,
    runtimeProfile: request.runtimeProfile ?? null,
    captureOutput: request.captureOutput,
    keepPipeline: request.keepPipeline,
    report: request.report || undefined,
    timestamp: request.timestamp ?? undefined,
    searchParams: request.searchParams ?? undefined,
  };
}
