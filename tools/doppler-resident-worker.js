#!/usr/bin/env node

import path from 'node:path';
import process from 'node:process';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

export const WORKER_PROTOCOL_PREFIX = '__GOAL5_WORKER_JSON__:';

function finiteNumberOrNull(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function formatWorkerProtocolLine(payload) {
  return `${WORKER_PROTOCOL_PREFIX}${JSON.stringify(payload)}\n`;
}

export function parseWorkerProtocolLine(line) {
  if (typeof line !== 'string' || !line.startsWith(WORKER_PROTOCOL_PREFIX)) {
    return null;
  }
  const raw = line.slice(WORKER_PROTOCOL_PREFIX.length);
  return JSON.parse(raw);
}

export function auditLogitsFloat32Array(logits) {
  if (!(logits instanceof Float32Array)) {
    throw new Error('auditLogitsFloat32Array requires a Float32Array.');
  }
  let nanCount = 0;
  let infCount = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const value = logits[i];
    if (Number.isNaN(value)) {
      nanCount += 1;
    } else if (!Number.isFinite(value)) {
      infCount += 1;
    }
  }
  return {
    elementCount: logits.length,
    nanCount,
    infCount,
    allFinite: nanCount === 0 && infCount === 0,
  };
}

export function formatWorkerRunResult(run, context = {}) {
  if (!run || typeof run !== 'object') {
    throw new Error('formatWorkerRunResult requires a run result object.');
  }
  const phase = run.phase && typeof run.phase === 'object' ? run.phase : null;
  const totalMs = finiteNumberOrNull(phase?.totalMs);
  if (totalMs === null || totalMs <= 0) {
    throw new Error(
      'formatWorkerRunResult requires positive finite run.phase.totalMs; refusing wall-clock fallback.'
    );
  }
  if (!Array.isArray(run.tokenIds) || !run.tokenIds.every((id) => Number.isInteger(id))) {
    throw new Error('formatWorkerRunResult requires integer array run.tokenIds.');
  }
  const promptTokenIds = Array.isArray(run.promptTokenIds) && run.promptTokenIds.every((id) => Number.isInteger(id))
    ? [...run.promptTokenIds]
    : null;
  const tokenIds = [...run.tokenIds];
  const outputText = typeof run.output === 'string' ? run.output : '';
  const isCold = context.phase === 'cold';
  const modelLoadMs = isCold ? finiteNumberOrNull(context.modelLoadMs) : null;
  const firstTokenMs = finiteNumberOrNull(phase.ttftMs);
  const prefillMs = finiteNumberOrNull(phase.prefillMs);
  const decodeMs = finiteNumberOrNull(phase.decodeMs);
  const prefillTokensPerSec = finiteNumberOrNull(phase.prefillTokensPerSec);
  const decodeTokensPerSec = finiteNumberOrNull(phase.decodeTokensPerSec);
  const stopReason = typeof phase.stopReason === 'string' ? phase.stopReason : null;

  return {
    pid: Number.isInteger(context.workerPid) ? context.workerPid : null,
    loadCount: Number.isInteger(context.loadCount) ? context.loadCount : null,
    runCount: Number.isInteger(context.runCount) ? context.runCount : null,
    phase: context.phase ?? 'warm',
    maxTokens: Number.isInteger(context.maxTokens) ? context.maxTokens : null,
    result: {
      output: outputText,
      deviceInfo: context.deviceInfo ?? null,
      timing: {
        modelLoadMs,
        firstTokenMs,
        prefillMs,
        prefillTokensPerSec,
        decodeMs,
        decodeTokensPerSec,
        totalRunMs: totalMs,
      },
      metrics: {
        modelLoadMs,
        firstTokenMs,
        prefillMs,
        medianPrefillTokensPerSec: prefillTokensPerSec,
        decodeMs,
        decodeTokensPerSec,
        totalRunMs: totalMs,
        generatedText: outputText,
        referenceTranscript: {
          prompt: {
            ids: promptTokenIds,
          },
          tokens: {
            ids: tokenIds,
          },
          output: {
            tokensGenerated: tokenIds.length,
            stopReason,
          },
        },
      },
    },
  };
}

async function loadDopplerWorkerRuntime() {
  const [
    nodeFileFetch,
    nodeWebgpu,
    nodeRuntimeBridge,
    commandApi,
    commandRuntimeExecution,
    modelInitialization,
    modelResolution,
    textEvidence,
    textExecution,
    compareTool,
  ] = await Promise.all([
    import('../src/tooling/node-file-fetch.js'),
    import('../src/tooling/node-webgpu.js'),
    import('../src/tooling/node-runtime-bridge.js'),
    import('../src/tooling/command-api.js'),
    import('../src/tooling/command-runtime-execution.js'),
    import('../src/tooling/browser-harness/model-initialization.js'),
    import('../src/tooling/browser-harness/model-resolution.js'),
    import('../src/tooling/browser-harness/text-evidence.js'),
    import('../src/tooling/browser-harness/text-execution.js'),
    import('./compare-native-llamacpp.js'),
  ]);
  return {
    installNodeFileFetchShim: nodeFileFetch.installNodeFileFetchShim,
    ensureNodeWebGPUAvailable: nodeWebgpu.ensureNodeWebGPUAvailable,
    loadRuntimeModules: nodeRuntimeBridge.loadRuntimeModules,
    createRuntimeBridge: nodeRuntimeBridge.createRuntimeBridge,
    normalizeToolingCommandRequest: commandApi.normalizeToolingCommandRequest,
    applyRuntimeInputs: commandRuntimeExecution.applyRuntimeInputs,
    initializeSuiteModel: modelInitialization.initializeSuiteModel,
    resolveDeviceInfo: modelResolution.resolveDeviceInfo,
    resolvePromptTokenIdsForTranscript: textEvidence.resolvePromptTokenIdsForTranscript,
    runTextInference: textExecution.runTextInference,
    buildDopplerCliConfig: compareTool.buildDopplerCliConfig,
  };
}

async function runWorkerMainLoop() {
  const writeStdout = (text) => {
    process.stdout.write(text);
  };
  const writeProtocol = (payload) => {
    writeStdout(formatWorkerProtocolLine(payload));
  };

  // Redirect console logging to stderr so Doppler startup/runtime logs never corrupt stdout JSON-lines framing.
  console.log = (...args) => console.error(...args);
  console.info = (...args) => console.error(...args);
  console.debug = (...args) => console.error(...args);

  let runtime = null;
  let runtimeConfig = null;
  let pipeline = null;
  let deviceInfo = null;
  let modelLoadMs = null;
  let loadCount = 0;
  let runCount = 0;
  let shuttingDown = false;

  async function unloadPipelineSafely() {
    if (!pipeline) return;
    const active = pipeline;
    pipeline = null;
    try {
      if (typeof active.unload === 'function') {
        await active.unload();
      }
    } catch {
      // Best-effort cleanup during worker exit.
    }
  }

  async function handleExitSignal() {
    if (shuttingDown) return;
    shuttingDown = true;
    await unloadPipelineSafely();
    process.exit(0);
  }

  process.on('SIGTERM', () => {
    void handleExitSignal();
  });
  process.on('SIGINT', () => {
    void handleExitSignal();
  });

  async function handleCommand(msg) {
    const id = msg?.id ?? null;
    const cmd = msg?.cmd;
    if (cmd === 'init') {
      if (loadCount > 0 || pipeline) {
        throw new Error('Worker already initialized; spawn a fresh worker for a new cold load.');
      }
      runtime = await loadDopplerWorkerRuntime();
      runtime.installNodeFileFetchShim();
      const gpuStatus = await runtime.ensureNodeWebGPUAvailable();
      const hasNavigatorGpu = typeof globalThis.navigator !== 'undefined' && !!globalThis.navigator.gpu;
      const hasGpuEnums = typeof globalThis.GPUBufferUsage !== 'undefined' && typeof globalThis.GPUShaderStage !== 'undefined';
      if (!gpuStatus?.ok || !hasNavigatorGpu || !hasGpuEnums) {
        const detail = gpuStatus?.result?.detail ? ` Detail: ${gpuStatus.result.detail}` : '';
        throw new Error(`Node WebGPU runtime unavailable in resident worker.${detail}`);
      }

      const modules = await runtime.loadRuntimeModules();
      const runtimeBridge = runtime.createRuntimeBridge(modules);
      const cliConfig = runtime.buildDopplerCliConfig({
        modelId: msg.modelId,
        modelUrl: msg.modelUrl,
        prompt: msg.prompt ?? 'init',
        maxTokens: Number.isInteger(msg.maxTokens) && msg.maxTokens > 0 ? msg.maxTokens : 1,
        seed: Number.isInteger(msg.seed) && msg.seed >= 0 ? msg.seed : 0,
        runtimeProfile: msg.runtimeProfile ?? null,
      });
      const request = runtime.normalizeToolingCommandRequest({
        command: 'bench',
        ...cliConfig.request,
      });
      const applied = await runtime.applyRuntimeInputs(request, runtimeBridge, {});
      runtimeConfig = applied.runtimeConfig;

      const harness = await runtime.initializeSuiteModel({
        command: 'bench',
        workload: 'inference',
        surface: 'node',
        modelId: request.modelId,
        modelUrl: request.modelUrl,
        runtimeProfile: request.runtimeProfile ?? null,
        keepPipeline: true,
      });
      pipeline = harness.pipeline;
      modelLoadMs = finiteNumberOrNull(harness.modelLoadMs) ?? 0;
      deviceInfo = harness.capabilities ?? runtime.resolveDeviceInfo();
      loadCount = 1;
      runCount = 0;

      writeProtocol({
        id,
        ok: true,
        pid: process.pid,
        loadCount,
        modelLoadMs,
        deviceInfo,
      });
      return;
    }

    if (cmd === 'tokenize') {
      if (!pipeline || !runtime) {
        throw new Error('Worker not initialized before tokenize command.');
      }
      const promptTokenIds = runtime.resolvePromptTokenIdsForTranscript(pipeline, msg.prompt, false);
      if (!Array.isArray(promptTokenIds) || !promptTokenIds.every((t) => Number.isInteger(t))) {
        throw new Error('Resident worker tokenizer did not return integer promptTokenIds.');
      }
      writeProtocol({
        id,
        ok: true,
        pid: process.pid,
        promptTokenIds,
      });
      return;
    }

    if (cmd === 'run') {
      if (!pipeline || !runtime || !runtimeConfig) {
        throw new Error('Worker not initialized before run command.');
      }
      const maxTokens = Number.isInteger(msg.maxTokens) && msg.maxTokens > 0 ? msg.maxTokens : 64;
      const seed = Number.isInteger(msg.seed) && msg.seed >= 0 ? msg.seed : 0;
      pipeline.reset?.();
      const run = await runtime.runTextInference(pipeline, runtimeConfig, {
        prompt: msg.prompt,
        maxTokens,
        seed,
        sampling: {
          temperature: 0,
          topK: 1,
          topP: 1,
          repetitionPenalty: 1,
          seed,
        },
        benchmark: true,
        useChatTemplate: false,
      });
      runCount += 1;
      const formatted = formatWorkerRunResult(run, {
        modelLoadMs,
        deviceInfo,
        phase: msg.phase ?? 'warm',
        maxTokens,
        workerPid: process.pid,
        loadCount,
        runCount,
      });
      writeProtocol({
        id,
        ok: true,
        pid: process.pid,
        loadCount,
        runCount,
        result: formatted.result,
      });
      return;
    }

    if (cmd === 'auditLogits') {
      if (!pipeline || !runtime) {
        throw new Error('Worker not initialized before auditLogits command.');
      }
      const maxTokens = Number.isInteger(msg.maxTokens) && msg.maxTokens > 0 ? msg.maxTokens : 64;
      const seed = Number.isInteger(msg.seed) && msg.seed >= 0 ? msg.seed : 0;
      const generatedTokenIds = [];
      let nanLogitCount = 0;
      let infLogitCount = 0;
      let stepsAudited = 0;

      pipeline.reset?.();
      for await (const _tokenText of pipeline.generate(msg.prompt, {
        maxTokens,
        seed,
        temperature: 0,
        topK: 1,
        topP: 1,
        repetitionPenalty: 1,
        useChatTemplate: false,
        benchmark: false,
        disableCommandBatching: true,
        onLogits(logits) {
          const audit = auditLogitsFloat32Array(logits);
          nanLogitCount += audit.nanCount;
          infLogitCount += audit.infCount;
          stepsAudited += 1;
        },
        onToken(tokenId) {
          if (Number.isInteger(tokenId)) {
            generatedTokenIds.push(tokenId);
          }
        },
      })) {
        // Consume stream while collecting per-step logit audits and token IDs.
      }

      writeProtocol({
        id,
        ok: true,
        pid: process.pid,
        generatedTokenIds,
        nanLogitCount,
        infLogitCount,
        stepsAudited,
        logitFinitenessVerified: stepsAudited > 0 && stepsAudited === generatedTokenIds.length,
        auditMode: 'post-timed-separate-pass',
      });
      return;
    }

    if (cmd === 'shutdown') {
      shuttingDown = true;
      await unloadPipelineSafely();
      writeProtocol({ id, ok: true, pid: process.pid });
      process.exit(0);
      return;
    }

    throw new Error(`Unknown resident worker command: "${String(cmd)}"`);
  }

  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  for await (const rawLine of rl) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    let msg;
    try {
      msg = JSON.parse(trimmed);
    } catch (error) {
      writeProtocol({
        id: null,
        ok: false,
        error: `Invalid JSON command: ${error instanceof Error ? error.message : String(error)}`,
      });
      continue;
    }
    try {
      await handleCommand(msg);
    } catch (error) {
      writeProtocol({
        id: msg?.id ?? null,
        ok: false,
        pid: process.pid,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  if (!shuttingDown) {
    shuttingDown = true;
    await unloadPipelineSafely();
  }
}

const isDirectEntrypoint = process.argv[1]
  && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectEntrypoint) {
  runWorkerMainLoop().catch((error) => {
    process.stderr.write(`${error instanceof Error ? error.stack || error.message : String(error)}\n`);
    process.exit(1);
  });
}
