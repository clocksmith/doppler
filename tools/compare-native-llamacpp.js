#!/usr/bin/env node

import { createHash, randomUUID } from 'node:crypto';
import { createReadStream } from 'node:fs';
import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import readline from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import {
  GOAL5_COLD_SPAN_STEPS,
  GOAL5_NATIVE_LLAMACPP_SCHEMA,
  GOAL5_WARM_TIMING_BOUNDARY,
  evaluateGoal5NativeLlamaCpp,
  evaluatePrecisionTrackEligibility,
  validateDeclaredCellMetadata,
} from '../benchmarks/runners/goal5-native-llamacpp-contract.js';
import { parseWorkerProtocolLine } from './doppler-resident-worker.js';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOPPLER_ROOT = path.resolve(__dirname, '..');
export const CANONICAL_DOPPLER_WORKER_PATH = path.resolve(DOPPLER_ROOT, 'tools', 'doppler-resident-worker.js');
export const SYMMETRIC_COLD_SPAN_LABEL = GOAL5_COLD_SPAN_STEPS.join('->');
export const DEFAULT_DOPPLER_MODE = 'resident';
export const DOPPLER_EXECUTION_MODES = Object.freeze(['resident', 'subprocess']);

export const DEFAULT_SHARED_PROMPT = 'Summarize the key properties of matrix multiplication in two short sentences.';
export const DEFAULT_MAX_TOKENS = 64;
export const DEFAULT_WARMUP_PAIRS = 1;
export const DEFAULT_WARM_PAIRS = 6;
export const DEFAULT_COLD_PAIRS = 1;
export const DEFAULT_SEED = 0;

export function usage() {
  return [
    'Usage:',
    '  node tools/compare-native-llamacpp.js --cell <cell.json> [options]',
    '',
    'Options:',
    '  --cell <path>               JSON file with declared Goal 5 cell metadata and optional contract/quality gates.',
    '  --host <id>                 Host identifier (overrides cell.host).',
    '  --model-id <id>             Model identifier (overrides cell.modelId).',
    '  --surface <surface>         Execution surface (overrides cell.surface; must be node-webgpu).',
    '  --precision-track <track>   equal-precision | practical-quantized.',
    '  --doppler-model-dir <dir>   Local Doppler RDRR model directory containing manifest.json and shards.',
    '  --doppler-mode <mode>       resident | subprocess. Default: resident.',
    '  --doppler-worker <path>     Custom Doppler resident worker script (forces mock + unmanaged-doppler-worker).',
    '  --audit-doppler-logits      Run untimed post-request/post-warm Doppler logit finiteness audit (default on in resident mode).',
    '  --no-audit-doppler-logits   Disable post-benchmark Doppler logit finiteness audit.',
    '  --runtime-profile <id>      Optional Doppler runtime profile id forwarded into request.runtimeProfile.',
    '  --gguf <path>               Local GGUF artifact path for llama.cpp.',
    '  --llama-server <path>       Path to llama-server executable (ignored when --llamacpp-url is passed).',
    '  --llamacpp-url <url>        Base URL of an already-running llama-server (or loopback mock server).',
    '  --doppler-runner <path>     Optional ESM module path exporting createDopplerRunner() (marks receipt evidenceMode="mock").',
    '  --evidence-mode <mode>      physical | mock. Automatically forced to mock when injected runner/client is used.',
    '  --port <n>                  Loopback port for spawned llama-server. Default: 18080.',
    '  --prompt <text>             Shared prompt string.',
    '  --max-tokens <n>            Shared output token budget. Default: 64.',
    '  --cold-pairs <n>            Number of cold load + first-request pairs. Default: 1.',
    '  --warmup-pairs <n>          Number of unmeasured warmup pairs. Default: 1.',
    '  --warm-pairs <n>            Number of warm alternating AB/BA pairs. Default: 6.',
    '  --seed <n>                  Greedy seed. Default: 0.',
    '  --gpu-layers <n>            llama-server --n-gpu-layers. Default: 99.',
    '  --cache-type-k <dtype>      llama-server --cache-type-k. Default: f16.',
    '  --cache-type-v <dtype>      llama-server --cache-type-v. Default: f16.',
    '  --flash-attn <on|off>       llama-server --flash-attn. Default: on.',
    '  --out <path>                Write structured Goal 5 JSON receipt to <path>.',
    '  --preflight-only            Run preflight checks only and emit receipt.',
    '  --dry-run                   Alias for --preflight-only.',
    '  --record-gap                Exit 0 when preflight records a structured platform-gap receipt.',
    '  --help, -h                  Show this help text.',
  ].join('\n');
}

export function parseArgs(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (token === '--help' || token === '-h') {
      flags.help = true;
      continue;
    }
    if (
      token === '--preflight-only'
      || token === '--dry-run'
      || token === '--record-gap'
      || token === '--audit-doppler-logits'
      || token === '--no-audit-doppler-logits'
    ) {
      flags[token.slice(2)] = true;
      continue;
    }
    if (!token.startsWith('--')) {
      throw new Error(`Unexpected positional argument: ${token}`);
    }
    const key = token.slice(2);
    const value = argv[i + 1];
    if (value == null || value.startsWith('--')) {
      throw new Error(`Missing value for ${token}`);
    }
    flags[key] = value;
    i += 1;
  }
  return flags;
}

function parseNonNegativeInteger(value, label, fallback) {
  if (value == null || value === '') return fallback;
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < 0) {
    throw new Error(`${label} must be a non-negative integer; got "${value}".`);
  }
  return parsed;
}

function parsePositiveInteger(value, label, fallback) {
  if (value == null || value === '') return fallback;
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`${label} must be a positive integer; got "${value}".`);
  }
  return parsed;
}

export async function hashFileSha256(filePath) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filePath)) {
    hash.update(chunk);
  }
  return hash.digest('hex');
}

export function buildLlamaServerArgs({
  ggufPath,
  port,
  ctxSize,
  gpuLayers = 99,
  cacheTypeK = 'f16',
  cacheTypeV = 'f16',
  flashAttn = 'on',
}) {
  return [
    '--model', ggufPath,
    '--host', '127.0.0.1',
    '--port', String(port),
    '--ctx-size', String(ctxSize),
    '--parallel', '1',
    '--n-gpu-layers', String(gpuLayers),
    '--flash-attn', String(flashAttn),
    '--cache-type-k', String(cacheTypeK),
    '--cache-type-v', String(cacheTypeV),
  ];
}

export function createLlamaServerClient(baseUrl, options = {}) {
  const normalizedBase = String(baseUrl).replace(/\/+$/, '');
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const now = options.now ?? (() => performance.now());
  const requestTimeoutMs = options.requestTimeoutMs ?? 600_000;

  async function waitForHealth(timeoutMs = 300_000, pollIntervalMs = 100, isExited = null) {
    const started = now();
    for (;;) {
      if (typeof isExited === 'function' && isExited()) {
        throw new Error('llama-server exited before becoming healthy.');
      }
      try {
        const res = await fetchImpl(`${normalizedBase}/health`);
        if (res.ok) {
          return { readyMs: now() - started };
        }
      } catch {
        // Server still starting.
      }
      if (now() - started > timeoutMs) {
        throw new Error(`llama-server readiness timeout after ${timeoutMs}ms.`);
      }
      await delay(pollIntervalMs);
    }
  }

  async function tokenize(content, tokenizeOptions = {}) {
    const response = await fetchImpl(`${normalizedBase}/tokenize`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        content,
        add_special: tokenizeOptions.addSpecial ?? true,
        parse_special: tokenizeOptions.parseSpecial ?? true,
      }),
    });
    if (!response.ok) {
      throw new Error(`llama-server /tokenize HTTP ${response.status}: ${await response.text()}`);
    }
    const body = await response.json();
    if (!Array.isArray(body?.tokens) || !body.tokens.every((t) => Number.isInteger(t))) {
      throw new Error('llama-server /tokenize returned invalid token ID array.');
    }
    return body.tokens;
  }

  async function complete(promptTokenIds, completionOptions = {}) {
    const maxTokens = completionOptions.maxTokens ?? DEFAULT_MAX_TOKENS;
    const seed = completionOptions.seed ?? DEFAULT_SEED;
    const begin = now();
    const response = await fetchImpl(`${normalizedBase}/completion`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        prompt: promptTokenIds,
        n_predict: maxTokens,
        temperature: 0,
        top_k: 1,
        top_p: 1,
        min_p: 0,
        repeat_penalty: 1,
        seed,
        cache_prompt: false,
        return_tokens: true,
        stream: true,
      }),
      signal: AbortSignal.timeout(requestTimeoutMs),
    });
    if (!response.ok) {
      throw new Error(`llama-server /completion HTTP ${response.status}: ${await response.text()}`);
    }

    const decoder = new TextDecoder();
    let pending = '';
    let content = '';
    const tokens = [];
    let terminal = null;
    let firstTokenMs = null;

    for await (const chunk of response.body) {
      pending += decoder.decode(chunk, { stream: true });
      const lines = pending.split('\n');
      pending = lines.pop() ?? '';
      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '' || payload === '[DONE]') continue;
        const event = JSON.parse(payload);
        if (event.error) {
          throw new Error(`llama-server /completion error: ${JSON.stringify(event.error)}`);
        }
        if (firstTokenMs === null && ((Array.isArray(event.tokens) && event.tokens.length > 0) || event.content)) {
          firstTokenMs = now() - begin;
        }
        if (typeof event.content === 'string') content += event.content;
        if (Array.isArray(event.tokens)) tokens.push(...event.tokens);
        if (event.stop) terminal = event;
      }
    }
    if (pending.trim().startsWith('data: ')) {
      const payload = pending.trim().slice(6).trim();
      if (payload && payload !== '[DONE]') {
        const event = JSON.parse(payload);
        if (event.error) {
          throw new Error(`llama-server /completion error: ${JSON.stringify(event.error)}`);
        }
        if (firstTokenMs === null && ((Array.isArray(event.tokens) && event.tokens.length > 0) || event.content)) {
          firstTokenMs = now() - begin;
        }
        if (typeof event.content === 'string') content += event.content;
        if (Array.isArray(event.tokens)) tokens.push(...event.tokens);
        if (event.stop) terminal = event;
      }
    }
    if (!terminal) {
      throw new Error('llama-server /completion stream ended without terminal stop event.');
    }

    const measuredEndToEndMs = now() - begin;
    const timings = terminal.timings ?? {};
    const prefillMs = Number.isFinite(timings.prompt_ms) ? timings.prompt_ms : null;
    const decodeMs = Number.isFinite(timings.predicted_ms) ? timings.predicted_ms : null;
    const prefillTokensPerSec = Number.isFinite(timings.prompt_per_second)
      ? timings.prompt_per_second
      : (prefillMs > 0 ? (promptTokenIds.length / prefillMs) * 1000 : null);
    const decodeTokensPerSec = Number.isFinite(timings.predicted_per_second)
      ? timings.predicted_per_second
      : (decodeMs > 0 ? (tokens.length / decodeMs) * 1000 : null);
    const engineInternalEndToEndMs = prefillMs !== null && decodeMs !== null
      ? prefillMs + decodeMs
      : null;
    const reportedEndToEndMs = Number.isFinite(timings.end_to_end_ms)
      ? timings.end_to_end_ms
      : (engineInternalEndToEndMs ?? measuredEndToEndMs);
    const timingBoundary = Number.isFinite(timings.end_to_end_ms)
      ? 'llamacpp-reported-end-to-end'
      : (engineInternalEndToEndMs !== null
        ? 'engine-internal-prefill-plus-decode'
        : 'client-http-sse-wall-time');
    const reportedFirstTokenMs = Number.isFinite(timings.first_token_ms)
      ? timings.first_token_ms
      : firstTokenMs;

    const earlyEos = terminal.stop_type === 'eos' || tokens.length < maxTokens;
    const nanLogitCount = Number.isInteger(terminal.nan_logit_count) ? terminal.nan_logit_count : null;
    const infLogitCount = Number.isInteger(terminal.inf_logit_count) ? terminal.inf_logit_count : null;
    const logitFinitenessVerified = nanLogitCount !== null && infLogitCount !== null;
    const backendLabel = typeof terminal.backend === 'string' && terminal.backend.trim()
      ? terminal.backend.trim().toLowerCase()
      : null;
    const spawnedGpuEvidence = completionOptions.spawnedGpuEvidence ?? null;
    const cpuFallback = terminal.cpu_fallback === true
      || backendLabel === 'cpu'
      || backendLabel === 'software'
      || spawnedGpuEvidence?.cpuFallback === true;
    // A process-wide offload report cannot attest to an individual request.
    const gpuVerified = !cpuFallback && /^(?:metal|cuda|vulkan|rocm|hip|sycl|gpu)$/.test(backendLabel);

    return {
      promptTokenIds: [...promptTokenIds],
      generatedTokenIds: tokens,
      generatedTokenCount: terminal.tokens_predicted ?? tokens.length,
      content,
      modelLoadMs: Number.isFinite(terminal.model_load_ms) ? terminal.model_load_ms : null,
      firstTokenMs: reportedFirstTokenMs,
      firstTokenBoundary: Number.isFinite(timings.first_token_ms) ? 'llamacpp-reported' : 'client-http-sse-wall-time',
      prefillBoundary: 'llamacpp-reported',
      decodeBoundary: 'llamacpp-reported',
      prefillMs,
      prefillTokensPerSec,
      decodeMs,
      decodeTokensPerSec,
      endToEndMs: reportedEndToEndMs,
      engineInternalEndToEndMs,
      clientWallEndToEndMs: measuredEndToEndMs,
      timingBoundary,
      earlyEos,
      stopType: terminal.stop_type ?? null,
      truncated: terminal.truncated === true,
      tokensCached: terminal.tokens_cached ?? null,
      tokensEvaluated: terminal.tokens_evaluated ?? null,
      nanLogitCount,
      infLogitCount,
      logitFinitenessVerified,
      backend: backendLabel,
      gpuVerified,
      cpuFallback,
      qualityPass: typeof terminal.quality_pass === 'boolean' ? terminal.quality_pass : null,
      qualityMissReason: terminal.quality_miss_reason ?? null,
    };
  }

  async function fetchProps() {
    try {
      const res = await fetchImpl(`${normalizedBase}/props`);
      if (!res.ok) return null;
      return await res.json();
    } catch {
      return null;
    }
  }

  return {
    baseUrl: normalizedBase,
    waitForHealth,
    fetchProps,
    tokenize,
    complete,
  };
}

export function parseLlamaServerGpuEvidence(stderrLog = '', propsBody = null) {
  const log = String(stderrLog || '');
  const propsText = propsBody && typeof propsBody === 'object' ? JSON.stringify(propsBody) : '';

  const offloadMatch = log.match(/\boffloaded\s+(\d+)\s*\/\s*(\d+)\s+layers(?:\s+to\s+GPU)?\b/i);
  if (offloadMatch) {
    const offloadedLayers = Number(offloadMatch[1]);
    const totalLayers = Number(offloadMatch[2]);
    const backendMatch = log.match(/\b(metal|cuda|vulkan|rocm|hip|sycl)\b/i);
    if (totalLayers > 0 && offloadedLayers === totalLayers) {
      return {
        gpuVerified: true,
        cpuFallback: false,
        partialOffload: false,
        backend: backendMatch ? backendMatch[1].toLowerCase() : 'gpu',
        offloadedLayers,
        totalLayers,
        reason: null,
      };
    }
    if (offloadedLayers === 0) {
      return {
        gpuVerified: false,
        cpuFallback: true,
        partialOffload: false,
        backend: 'cpu',
        offloadedLayers,
        totalLayers,
        reason: `llama-server offloaded 0/${totalLayers} layers to GPU (CPU-only execution).`,
      };
    }
    return {
      gpuVerified: false,
      cpuFallback: true,
      partialOffload: true,
      backend: backendMatch ? backendMatch[1].toLowerCase() : 'gpu',
      offloadedLayers,
      totalLayers,
      reason: `llama-server partial GPU offload (${offloadedLayers}/${totalLayers} layers); full GPU offload required.`,
    };
  }

  if (/\bCPU\s+only\b/i.test(log)
    || /\bno\s+GPU\b/i.test(log)
    || propsBody?.cpu_fallback === true) {
    return {
      gpuVerified: false,
      cpuFallback: true,
      partialOffload: false,
      backend: 'cpu',
      reason: 'llama-server reported CPU-only execution.',
    };
  }

  const initMatch = log.match(/\bggml_(metal|cuda|vulkan|sycl|hip)_init\b/i);
  if (initMatch) {
    return {
      gpuVerified: true,
      cpuFallback: false,
      partialOffload: false,
      backend: initMatch[1].toLowerCase(),
      reason: null,
    };
  }

  if (propsBody && typeof propsBody === 'object') {
    const propsBackend = typeof propsBody.backend === 'string' ? propsBody.backend.toLowerCase() : null;
    if (propsBackend && !['cpu', 'software', 'unknown'].includes(propsBackend)) {
      return {
        gpuVerified: true,
        cpuFallback: false,
        partialOffload: false,
        backend: propsBackend,
        reason: null,
      };
    }
    if (Number.isInteger(propsBody.n_gpu_layers) && propsBody.n_gpu_layers > 0 && /\b(metal|cuda|vulkan|rocm|hip|sycl)\b/i.test(propsText)) {
      return {
        gpuVerified: true,
        cpuFallback: false,
        partialOffload: false,
        backend: 'gpu',
        reason: null,
      };
    }
  }

  return {
    gpuVerified: false,
    cpuFallback: false,
    partialOffload: false,
    backend: null,
    reason: 'llama-server GPU offload/device telemetry missing; positive physical GPU evidence required.',
  };
}

function defaultGpuProbe() {
  if (process.env.DOPPLER_FORCE_CPU_FALLBACK === '1') {
    return {
      available: false,
      verified: false,
      cpuFallback: true,
      reason: 'CPU fallback forced via DOPPLER_FORCE_CPU_FALLBACK=1.',
    };
  }
  return {
    available: true,
    verified: false,
    cpuFallback: false,
    reason: null,
    note: 'Physical GPU identity must be verified from per-engine adapter/offload telemetry during execution; missing telemetry fails closed as platform-gap.',
  };
}

export async function runPreflightChecks(options = {}) {
  const gaps = [];
  const verified = {
    llamaServerPath: null,
    llamacppUrl: options.llamacppUrl ?? null,
    ggufPath: null,
    ggufSha256: null,
    ggufBytes: null,
    dopplerModelDir: null,
    dopplerManifestPath: null,
    dopplerManifestSha256: null,
    dopplerShardCount: 0,
    gpu: null,
  };

  if (!options.llamacppUrl) {
    const serverPath = options.llamaServerPath ? path.resolve(options.llamaServerPath) : null;
    if (!serverPath) {
      gaps.push('Missing llama-server executable path (--llama-server or --llamacpp-url required).');
    } else {
      try {
        await fs.access(serverPath, fsSync.constants.X_OK);
        verified.llamaServerPath = serverPath;
      } catch {
        gaps.push(`llama-server executable not found or not executable: ${serverPath}`);
      }
    }
  }

  const ggufPath = options.ggufPath ? path.resolve(options.ggufPath) : null;
  if (!ggufPath) {
    gaps.push('Missing GGUF artifact path (--gguf required).');
  } else {
    try {
      const stat = await fs.stat(ggufPath);
      if (!stat.isFile()) {
        gaps.push(`GGUF path is not a file: ${ggufPath}`);
      } else {
        verified.ggufPath = ggufPath;
        verified.ggufBytes = stat.size;
        const actualSha = await hashFileSha256(ggufPath);
        verified.ggufSha256 = actualSha;
        const expectedSha = options.expectedGgufSha256
          ? String(options.expectedGgufSha256).toLowerCase().replace(/^sha256:/, '')
          : null;
        if (expectedSha && expectedSha !== actualSha) {
          gaps.push(`GGUF SHA-256 mismatch: expected ${expectedSha}, got ${actualSha}.`);
        }
      }
    } catch {
      gaps.push(`GGUF artifact file not found: ${ggufPath}`);
    }
  }

  const dopplerModelDir = options.dopplerModelDir ? path.resolve(options.dopplerModelDir) : null;
  if (!dopplerModelDir) {
    gaps.push('Missing Doppler model directory (--doppler-model-dir required).');
  } else {
    const manifestPath = path.join(dopplerModelDir, 'manifest.json');
    try {
      const manifestRaw = await fs.readFile(manifestPath, 'utf8');
      const manifest = JSON.parse(manifestRaw);
      verified.dopplerModelDir = dopplerModelDir;
      verified.dopplerManifestPath = manifestPath;
      const actualManifestSha = await hashFileSha256(manifestPath);
      verified.dopplerManifestSha256 = actualManifestSha;
      const expectedDopplerSha = options.expectedDopplerSha256
        ? String(options.expectedDopplerSha256).toLowerCase().replace(/^sha256:/, '')
        : null;
      if (expectedDopplerSha && expectedDopplerSha !== actualManifestSha) {
        gaps.push(`Doppler manifest SHA-256 mismatch: expected ${expectedDopplerSha}, got ${actualManifestSha}.`);
      }
      const shards = Array.isArray(manifest?.shards) ? manifest.shards : [];
      if (shards.length === 0) {
        gaps.push(`Doppler manifest declares no shards: ${manifestPath}`);
      } else {
        for (const shard of shards) {
          const filename = typeof shard === 'string' ? shard : shard?.filename;
          if (!filename) {
            gaps.push(`Doppler manifest contains shard entry without filename: ${manifestPath}`);
            continue;
          }
          const shardPath = path.join(dopplerModelDir, filename);
          try {
            const stat = await fs.stat(shardPath);
            if (!stat.isFile()) {
              gaps.push(`Doppler shard is not a file: ${shardPath}`);
            } else {
              verified.dopplerShardCount += 1;
            }
          } catch {
            gaps.push(`Doppler shard file missing: ${shardPath}`);
          }
        }
      }
    } catch (error) {
      gaps.push(`Doppler manifest unreadable (${manifestPath}): ${error.message}`);
    }
  }

  const gpuProbe = options.gpuProbe ?? defaultGpuProbe;
  const gpuResult = await gpuProbe();
  verified.gpu = gpuResult;
  if (!gpuResult || gpuResult.available === false || gpuResult.cpuFallback === true) {
    gaps.push(gpuResult?.reason || 'Physical GPU unavailable or CPU fallback detected.');
  }

  return {
    ok: gaps.length === 0,
    gaps,
    cpuFallbackDetected: Boolean(gpuResult?.cpuFallback === true),
    verified,
  };
}

function finiteNumberOrNull(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function buildDopplerCliConfig({
  modelId,
  modelUrl,
  prompt,
  maxTokens = DEFAULT_MAX_TOKENS,
  seed = DEFAULT_SEED,
  runtimeProfile = null,
}) {
  if (typeof modelId !== 'string' || !modelId.trim()) {
    throw new Error('buildDopplerCliConfig requires non-empty modelId.');
  }
  if (typeof modelUrl !== 'string' || !modelUrl.trim()) {
    throw new Error('buildDopplerCliConfig requires non-empty modelUrl.');
  }
  if (typeof prompt !== 'string' || !prompt.trim()) {
    throw new Error('buildDopplerCliConfig requires non-empty prompt.');
  }
  if (!Number.isInteger(maxTokens) || maxTokens <= 0) {
    throw new Error(`buildDopplerCliConfig requires positive integer maxTokens; got "${maxTokens}".`);
  }
  if (!Number.isInteger(seed) || seed < 0) {
    throw new Error(`buildDopplerCliConfig requires non-negative integer seed; got "${seed}".`);
  }

  const normalizedProfile = typeof runtimeProfile === 'string' && runtimeProfile.trim()
    ? runtimeProfile.trim()
    : null;

  return {
    request: {
      workload: 'inference',
      modelId: modelId.trim(),
      modelUrl: modelUrl.trim(),
      inferenceInput: {
        prompt,
        maxTokens,
      },
      ...(normalizedProfile ? { runtimeProfile: normalizedProfile } : {}),
      runtimeConfig: {
        shared: {
          benchmark: {
            run: {
              warmupRuns: 0,
              timedRuns: 1,
              maxNewTokens: maxTokens,
              seed,
              useChatTemplate: false,
              sampling: {
                temperature: 0,
                topK: 1,
                topP: 1,
                seed,
              },
            },
          },
          harness: {
            // Keep diagnostic referenceTranscript instrumentation disabled during timed
            // runs so Doppler does not disable command batching; benchmark-execution.js
            // still emits metrics.referenceTranscript.{prompt,tokens,output} post-run.
            referenceTranscript: {
              enabled: false,
            },
          },
        },
        inference: {
          chatTemplate: {
            enabled: false,
          },
          sampling: {
            temperature: 0,
            topK: 1,
            topP: 1,
            repetitionPenalty: 1,
            seed,
          },
        },
      },
    },
    run: {
      surface: 'node',
    },
  };
}

export function buildDopplerCliArgs(command, cliConfig, cliPath = path.join(DOPPLER_ROOT, 'src', 'cli', 'doppler-cli.js')) {
  return [
    cliPath,
    command,
    '--config',
    JSON.stringify(cliConfig),
    '--surface',
    'node',
    '--json',
  ];
}

export function detectDopplerGpuEvidence(deviceInfo, metrics = null) {
  if (metrics?.cpuFallback === true) {
    return {
      gpuVerified: false,
      cpuFallback: true,
      adapterSummary: null,
      reason: 'Doppler reported cpuFallback=true.',
    };
  }
  if (!deviceInfo || typeof deviceInfo !== 'object') {
    return {
      gpuVerified: false,
      cpuFallback: false,
      adapterSummary: null,
      reason: 'Doppler deviceInfo missing; positive physical GPU evidence required.',
    };
  }
  const adapterInfo = deviceInfo.adapterInfo && typeof deviceInfo.adapterInfo === 'object'
    ? deviceInfo.adapterInfo
    : null;
  const parts = [
    adapterInfo?.vendor,
    adapterInfo?.architecture,
    adapterInfo?.device,
    adapterInfo?.description,
    deviceInfo.backend,
  ]
    .filter((entry) => typeof entry === 'string' && entry.trim().length > 0)
    .map((entry) => entry.trim());
  const adapterText = parts.join(' ').toLowerCase();

  if (
    deviceInfo.isFallbackAdapter === true
    || deviceInfo.fallbackAdapter === true
    || adapterInfo?.isFallbackAdapter === true
    || adapterInfo?.fallbackAdapter === true
    || /\b(?:swiftshader|llvmpipe|lavapipe|microsoft basic render|software|cpu)\b/.test(adapterText)
  ) {
    return {
      gpuVerified: false,
      cpuFallback: true,
      adapterSummary: parts.join(' ') || null,
      reason: 'Doppler reported software or fallback GPU adapter.',
    };
  }

  const concreteParts = [
    adapterInfo?.vendor,
    adapterInfo?.architecture,
    adapterInfo?.device,
    adapterInfo?.description,
  ]
    .filter((entry) => typeof entry === 'string' && entry.trim().length > 0 && entry.trim().toLowerCase() !== 'unknown');

  if (concreteParts.length === 0) {
    return {
      gpuVerified: false,
      cpuFallback: false,
      adapterSummary: null,
      reason: 'Doppler adapterInfo lacks concrete physical GPU identity.',
    };
  }

  return {
    gpuVerified: true,
    cpuFallback: false,
    adapterSummary: concreteParts.join(' '),
    reason: null,
  };
}

export function detectDopplerFallbackAdapter(deviceInfo, metrics = null) {
  return detectDopplerGpuEvidence(deviceInfo, metrics).cpuFallback;
}

export function extractDopplerPromptTokenIdsFromCliResult(parsed) {
  const result = parsed?.result ?? parsed;
  const metrics = result?.metrics ?? {};
  const transcript = metrics.referenceTranscript ?? result?.referenceTranscript ?? null;
  const ids = transcript?.prompt?.ids
    ?? result?.comparisonFingerprint?.identity?.promptTokenIds
    ?? metrics.promptTokenIds
    ?? null;
  if (!Array.isArray(ids) || !ids.every((id) => Number.isInteger(id))) {
    throw new Error(
      'Doppler CLI output did not report integer prompt token IDs '
      + '(expected metrics.referenceTranscript.prompt.ids or comparisonFingerprint.identity.promptTokenIds).'
    );
  }
  return [...ids];
}

export function extractDopplerSampleFromCliResult(parsed, options = {}) {
  const phase = options.phase ?? 'warm';
  const maxTokens = options.maxTokens ?? null;
  const result = parsed?.result ?? parsed;
  if (!result || typeof result !== 'object') {
    throw new Error('Doppler CLI output missing result object.');
  }

  const timing = result.timing && typeof result.timing === 'object' ? result.timing : {};
  const metrics = result.metrics && typeof result.metrics === 'object' ? result.metrics : {};
  const transcript = metrics.referenceTranscript ?? result.referenceTranscript ?? null;

  const endToEndMs = finiteNumberOrNull(timing.totalRunMs) ?? finiteNumberOrNull(metrics.totalRunMs);
  if (endToEndMs === null || endToEndMs <= 0) {
    throw new Error(
      'Doppler CLI output missing positive finite timing.totalRunMs / metrics.totalRunMs; '
      + 'refusing subprocess wall-clock fallback.'
    );
  }

  const rawPromptIds = transcript?.prompt?.ids
    ?? result.comparisonFingerprint?.identity?.promptTokenIds
    ?? metrics.promptTokenIds
    ?? null;
  const promptTokenIds = Array.isArray(rawPromptIds) && rawPromptIds.every((id) => Number.isInteger(id))
    ? [...rawPromptIds]
    : null;

  const rawGeneratedIds = transcript?.tokens?.ids ?? metrics.generatedTokenIds ?? null;
  if (!Array.isArray(rawGeneratedIds) || !rawGeneratedIds.every((id) => Number.isInteger(id))) {
    throw new Error(
      'Doppler CLI output missing integer referenceTranscript.tokens.ids; '
      + 'confirm runtimeConfig.shared.harness.referenceTranscript.enabled is true.'
    );
  }
  const generatedTokenIds = [...rawGeneratedIds];

  const modelLoadMs = phase === 'cold'
    ? (finiteNumberOrNull(timing.modelLoadMs) ?? finiteNumberOrNull(metrics.modelLoadMs))
    : null;
  const firstTokenMs = finiteNumberOrNull(timing.firstTokenMs)
    ?? finiteNumberOrNull(metrics.firstTokenMs)
    ?? finiteNumberOrNull(metrics.ttftMs);
  const prefillMs = finiteNumberOrNull(timing.prefillMs) ?? finiteNumberOrNull(metrics.prefillMs);
  const decodeMs = finiteNumberOrNull(timing.decodeMs) ?? finiteNumberOrNull(metrics.decodeMs);
  const prefillTokensPerSec = finiteNumberOrNull(timing.prefillTokensPerSec)
    ?? finiteNumberOrNull(metrics.medianPrefillTokensPerSec)
    ?? finiteNumberOrNull(metrics.avgPrefillTokensPerSec)
    ?? (prefillMs > 0 && promptTokenIds ? (promptTokenIds.length / prefillMs) * 1000 : null);
  const decodeTokensPerSec = finiteNumberOrNull(timing.decodeTokensPerSec)
    ?? finiteNumberOrNull(metrics.decodeTokensPerSec)
    ?? (decodeMs > 0 && generatedTokenIds.length > 0 ? (generatedTokenIds.length / decodeMs) * 1000 : null);

  const stopReason = typeof transcript?.output?.stopReason === 'string'
    ? transcript.output.stopReason
    : null;
  const earlyEos = stopReason === 'eos'
    || (Number.isInteger(maxTokens) && generatedTokenIds.length < maxTokens);

  const gpuEvidence = detectDopplerGpuEvidence(result.deviceInfo, metrics);
  const nanLogitCount = Number.isInteger(metrics.nanLogitCount) ? metrics.nanLogitCount : null;
  const infLogitCount = Number.isInteger(metrics.infLogitCount) ? metrics.infLogitCount : null;

  return {
    promptTokenIds,
    generatedTokenIds,
    generatedTokenCount: transcript?.output?.tokensGenerated ?? generatedTokenIds.length,
    content: typeof result.output === 'string'
      ? result.output
      : (typeof metrics.generatedText === 'string' ? metrics.generatedText : null),
    stopReason,
    modelLoadMs,
    firstTokenMs,
    firstTokenBoundary: 'doppler-engine-internal',
    prefillBoundary: 'doppler-engine-internal',
    decodeBoundary: 'doppler-engine-internal',
    prefillMs,
    prefillTokensPerSec,
    decodeMs,
    decodeTokensPerSec,
    endToEndMs,
    timingBoundary: 'engine-internal-prefill-plus-decode',
    earlyEos,
    nanLogitCount,
    infLogitCount,
    logitFinitenessVerified: nanLogitCount !== null && infLogitCount !== null,
    gpuVerified: gpuEvidence.gpuVerified,
    gpuEvidence,
    cpuFallback: gpuEvidence.cpuFallback,
    qualityPass: typeof metrics.qualityPass === 'boolean' ? metrics.qualityPass : null,
    qualityMissReason: metrics.qualityMissReason ?? null,
  };
}

export function createSubprocessDopplerRunner({ modelDir, modelId, seed = DEFAULT_SEED, runtimeProfile = null }) {
  const cliPath = path.join(DOPPLER_ROOT, 'src', 'cli', 'doppler-cli.js');
  const modelUrl = pathToFileURL(modelDir).href;
  return {
    // Subprocess invocation loads a fresh Node process per sample; it is NOT resident-warm.
    isWarmResident: false,
    async tokenize(prompt) {
      const cliConfig = buildDopplerCliConfig({
        modelId,
        modelUrl,
        prompt,
        maxTokens: 1,
        seed,
        runtimeProfile,
      });
      const { stdout } = await execFileAsync(
        process.execPath,
        buildDopplerCliArgs('debug', cliConfig, cliPath),
        { maxBuffer: 64 * 1024 * 1024 }
      );
      const parsed = JSON.parse(stdout);
      return extractDopplerPromptTokenIdsFromCliResult(parsed);
    },
    async run({ phase, prompt, promptTokenIds, maxTokens, seed: runSeed }) {
      const cliConfig = buildDopplerCliConfig({
        modelId,
        modelUrl,
        prompt,
        maxTokens,
        seed: runSeed ?? seed,
        runtimeProfile,
      });
      const { stdout } = await execFileAsync(
        process.execPath,
        buildDopplerCliArgs('bench', cliConfig, cliPath),
        { maxBuffer: 64 * 1024 * 1024 }
      );
      const parsed = JSON.parse(stdout);
      return extractDopplerSampleFromCliResult(parsed, { phase, maxTokens, promptTokenIds });
    },
  };
}

function arraysEqualInt(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export async function stopManagedChild(proc) {
  if (!proc || proc.exitCode !== null) return;
  proc.kill('SIGTERM');
  const killTimeoutController = new AbortController();
  try {
    await Promise.race([
      once(proc, 'exit'),
      delay(5000, undefined, { ref: false, signal: killTimeoutController.signal }).catch(() => {}),
    ]);
  } finally {
    killTimeoutController.abort();
  }
  if (proc.exitCode === null) proc.kill('SIGKILL');
}

export async function spawnManagedDopplerWorker({
  workerPath = CANONICAL_DOPPLER_WORKER_PATH,
  modelId,
  modelDir,
  runtimeProfile = null,
  seed = DEFAULT_SEED,
  prompt = DEFAULT_SHARED_PROMPT,
  maxTokens = DEFAULT_MAX_TOKENS,
  initTimeoutMs = 300_000,
  commandTimeoutMs = 600_000,
}) {
  const resolvedWorker = path.resolve(workerPath);
  const modelUrl = pathToFileURL(path.resolve(modelDir)).href;
  const processStartMs = performance.now();
  const proc = spawn(process.execPath, [resolvedWorker], {
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const modelLoadStartMs = performance.now();

  let stderrLog = '';
  proc.stderr?.on('data', (chunk) => {
    if (stderrLog.length < 131_072) stderrLog += String(chunk);
  });

  const pending = new Map();
  let nextId = 1;
  const rl = readline.createInterface({
    input: proc.stdout,
    crlfDelay: Infinity,
  });

  const failAllPending = (reason) => {
    for (const entry of pending.values()) {
      entry.cleanup();
      entry.reject(new Error(reason));
    }
    pending.clear();
  };

  rl.on('line', (line) => {
    let message;
    try {
      message = parseWorkerProtocolLine(line);
    } catch (error) {
      failAllPending(`Malformed resident worker JSON frame: ${error instanceof Error ? error.message : String(error)}`);
      return;
    }
    if (!message || typeof message !== 'object') return;
    const entry = pending.get(message.id);
    if (!entry) return;
    pending.delete(message.id);
    entry.cleanup();
    if (message.ok === false) {
      entry.reject(new Error(message.error || `Doppler resident worker command failed (id=${message.id}).`));
    } else {
      entry.resolve(message);
    }
  });

  proc.on('error', (error) => {
    failAllPending(`Doppler resident worker process error: ${error.message}`);
  });
  proc.on('exit', (code, signal) => {
    const tail = stderrLog.trim() ? ` stderr: ${stderrLog.trim().slice(-500)}` : '';
    failAllPending(`Doppler resident worker exited unexpectedly (code=${code}, signal=${signal}).${tail}`);
  });

  const sendCommand = (cmd, payload = {}, timeoutMs = commandTimeoutMs) => {
    if (proc.exitCode !== null) {
      return Promise.reject(new Error(`Doppler resident worker already exited (code=${proc.exitCode}).`));
    }
    const id = nextId;
    nextId += 1;
    return new Promise((resolve, reject) => {
      const timeoutController = new AbortController();
      const cleanup = () => {
        timeoutController.abort();
      };
      pending.set(id, { resolve, reject, cleanup });
      delay(timeoutMs, undefined, { ref: false, signal: timeoutController.signal })
        .then(() => {
          if (!pending.has(id)) return;
          pending.delete(id);
          const tail = stderrLog.trim() ? ` stderr: ${stderrLog.trim().slice(-500)}` : '';
          reject(new Error(`Doppler resident worker "${cmd}" timeout after ${timeoutMs}ms.${tail}`));
        })
        .catch(() => {
          // Aborted when command finished before timeout.
        });

      try {
        proc.stdin.write(`${JSON.stringify({ id, cmd, ...payload })}\n`);
      } catch (error) {
        pending.delete(id);
        cleanup();
        reject(error);
      }
    });
  };

  const shutdown = async () => {
    try {
      if (proc.exitCode === null) {
        await sendCommand('shutdown', {}, 1500).catch(() => {});
      }
    } finally {
      rl.close();
      await stopManagedChild(proc);
    }
  };

  try {
    const initReply = await sendCommand('init', {
      modelId,
      modelUrl,
      runtimeProfile,
      seed,
      prompt,
      maxTokens,
    }, initTimeoutMs);
    const readyAtMs = performance.now();
    const readyMs = Math.max(0, readyAtMs - processStartMs);

    return {
      proc,
      harnessPid: proc.pid,
      initReply,
      readyMs,
      coldTimestampsStart: {
        'process-start': processStartMs,
        'model-load': modelLoadStartMs,
        ready: readyAtMs,
      },
      async tokenize(content) {
        const reply = await sendCommand('tokenize', { prompt: content });
        if (!Array.isArray(reply.promptTokenIds) || !reply.promptTokenIds.every((t) => Number.isInteger(t))) {
          throw new Error('Doppler resident worker tokenize did not return integer promptTokenIds.');
        }
        return [...reply.promptTokenIds];
      },
      async run({ phase, prompt: runPrompt, promptTokenIds, maxTokens: runMaxTokens, seed: runSeed }) {
        const aliveBefore = proc.exitCode === null;
        const harnessPidBefore = proc.pid;
        const reply = await sendCommand('run', {
          phase,
          prompt: runPrompt,
          maxTokens: runMaxTokens,
          seed: runSeed ?? seed,
        });
        const firstRequestDoneMs = performance.now();
        const aliveAfter = proc.exitCode === null;
        const sample = extractDopplerSampleFromCliResult(reply, {
          phase,
          maxTokens: runMaxTokens,
          promptTokenIds,
        });
        const workerPid = Number.isInteger(reply.pid) ? reply.pid : null;
        const loadCount = Number.isInteger(reply.loadCount) ? reply.loadCount : null;
        const runCount = Number.isInteger(reply.runCount) ? reply.runCount : null;
        sample.workerPid = workerPid;
        sample.harnessPid = harnessPidBefore;
        sample.loadCount = loadCount;
        sample.runCount = runCount;
        sample.harnessAliveDuringRun = aliveBefore && aliveAfter;
        if (phase === 'cold') {
          sample.modelLoadMs = readyMs;
          sample.coldSpan = {
            steps: [...GOAL5_COLD_SPAN_STEPS],
            timestampsMs: {
              'process-start': processStartMs,
              'model-load': modelLoadStartMs,
              ready: readyAtMs,
              'first-request': firstRequestDoneMs,
            },
          };
        }
        return sample;
      },
      async auditLogits({ prompt: auditPrompt, maxTokens: auditMaxTokens, seed: auditSeed }) {
        const reply = await sendCommand('auditLogits', {
          prompt: auditPrompt,
          maxTokens: auditMaxTokens,
          seed: auditSeed ?? seed,
        });
        return {
          pid: Number.isInteger(reply.pid) ? reply.pid : null,
          harnessPid: proc.pid,
          generatedTokenIds: Array.isArray(reply.generatedTokenIds) ? [...reply.generatedTokenIds] : null,
          nanLogitCount: Number.isInteger(reply.nanLogitCount) ? reply.nanLogitCount : null,
          infLogitCount: Number.isInteger(reply.infLogitCount) ? reply.infLogitCount : null,
          stepsAudited: Number.isInteger(reply.stepsAudited) ? reply.stepsAudited : 0,
          logitFinitenessVerified: reply.logitFinitenessVerified === true,
          auditMode: typeof reply.auditMode === 'string' ? reply.auditMode : 'post-timed-separate-pass',
        };
      },
      shutdown,
    };
  } catch (error) {
    rl.close();
    await stopManagedChild(proc);
    throw error;
  }
}

// Use the same clock and await the full worker reply or terminal SSE response.
// Engine-reported durations describe different intervals and are diagnostic only.
async function dispatchRequest(request, run) {
  const { phase, pairIndex, order, engine, callId, clockId } = request;
  const requestStartMs = performance.now();
  const response = await run({ phase, pairIndex, order, engine, callId, clockId, requestStartMs });
  const responseCompleteMs = performance.now();
  request.responseCompleteMs = responseCompleteMs;

  // Keep the dispatch independent of mutable client options and snapshot the reply
  // after timing. A client without observations can still return legacy diagnostics.
  const sample = structuredClone(response);
  const hasObservations = sample?.phaseEvents != null || sample?.requestTelemetry != null;
  if (!sample || typeof sample !== 'object' || Array.isArray(sample)
    || ((hasObservations || sample.callId != null) && sample.callId !== callId)
    || ((hasObservations || sample.clockId != null) && sample.clockId !== clockId)
    || (sample.engine != null && sample.engine !== engine)) {
    request.stage = 'response-identity';
    request.rejectedResponse = sample;
    throw new Error(`Expected ${engine} response for call ${callId} on clock ${clockId}.`);
  }
  sample.reportedCallId = sample.callId ?? null;
  sample.reportedClockId = sample.clockId ?? null;
  sample.callId = callId;
  sample.clockId = clockId;
  if (phase === 'cold') return sample;
  return {
    ...sample,
    reportedEndToEndMs: sample.endToEndMs,
    reportedTimingBoundary: sample.timingBoundary ?? null,
    warmSpan: { requestStartMs, responseCompleteMs },
    endToEndMs: responseCompleteMs - requestStartMs,
    timingBoundary: GOAL5_WARM_TIMING_BOUNDARY,
  };
}

export async function runGoal5NativeComparison(options = {}) {
  const cell = validateDeclaredCellMetadata(options.cell);
  const dopplerMode = options.dopplerMode ?? (options.dopplerRunner ? 'subprocess' : DEFAULT_DOPPLER_MODE);
  if (!DOPPLER_EXECUTION_MODES.includes(dopplerMode)) {
    throw new Error(
      `Invalid --doppler-mode "${dopplerMode}". Expected one of: ${DOPPLER_EXECUTION_MODES.join(', ')}.`
    );
  }

  const resolvedDopplerWorkerPath = options.dopplerWorkerPath
    ? path.resolve(options.dopplerWorkerPath)
    : CANONICAL_DOPPLER_WORKER_PATH;
  const usesCustomDopplerWorker = Boolean(
    options.dopplerWorkerPath && resolvedDopplerWorkerPath !== CANONICAL_DOPPLER_WORKER_PATH
  );
  const usesResidentDoppler = !options.dopplerRunner && dopplerMode === 'resident';
  const auditDopplerLogits = options.auditDopplerLogits !== undefined
    ? Boolean(options.auditDopplerLogits)
    : usesResidentDoppler;

  const usesInjectedMock = Boolean(
    options.dopplerRunner
    || options.llamacppClient
    || usesCustomDopplerWorker
    || options.evidenceMode === 'mock'
  );
  const evidenceMode = usesInjectedMock ? 'mock' : (options.evidenceMode ?? 'physical');

  const prompt = options.prompt ?? DEFAULT_SHARED_PROMPT;
  const maxTokens = options.maxTokens ?? DEFAULT_MAX_TOKENS;
  const coldPairsCount = options.coldPairs ?? DEFAULT_COLD_PAIRS;
  const warmupPairsCount = options.warmupPairs ?? DEFAULT_WARMUP_PAIRS;
  const warmPairsCount = options.warmPairs ?? DEFAULT_WARM_PAIRS;
  const seed = options.seed ?? DEFAULT_SEED;
  const gpuLayers = options.gpuLayers ?? 99;
  const cacheTypeK = options.cacheTypeK ?? 'f16';
  const cacheTypeV = options.cacheTypeV ?? 'f16';
  const flashAttn = options.flashAttn ?? 'on';
  const port = options.port ?? 18080;

  const sharedContract = {
    workloadId: options.workloadId ?? `goal5-p-d${maxTokens}-t0-k1`,
    prompt,
    promptTokenIds: null,
    expectedTokenIds: Array.isArray(options.expectedTokenIds) ? options.expectedTokenIds : null,
    maxTokens,
    coldPairs: coldPairsCount,
    warmupPairs: warmupPairsCount,
    warmPairs: warmPairsCount,
    seed,
    sampling: {
      temperature: 0,
      topK: 1,
      topP: 1,
      repetitionPenalty: 1,
    },
    cachePolicy: {
      cachePrompt: false,
      kvCacheDtypeK: cacheTypeK,
      kvCacheDtypeV: cacheTypeV,
    },
  };

  const engineOverlays = {
    doppler: {
      surface: cell.surface,
      mode: options.dopplerRunner ? 'injected-runner' : dopplerMode,
      workerPath: usesResidentDoppler ? resolvedDopplerWorkerPath : null,
      auditDopplerLogits,
      modelDir: options.dopplerModelDir ? path.resolve(options.dopplerModelDir) : null,
      runtimeProfile: options.runtimeProfile ?? null,
      timingInstrumentation: 'referenceTranscript.enabled=false (command batching preserved in timed window; token IDs collected post-run)',
    },
    llamacpp: {
      surface: 'native-llamacpp',
      llamacppUrl: options.llamacppUrl ?? `http://127.0.0.1:${port}`,
      gpuLayers,
      parallel: 1,
      cacheTypeK,
      cacheTypeV,
      flashAttn,
    },
  };

  const serverManagedByHarness = !options.llamacppUrl && !options.llamacppClient;
  const dopplerWorkerManagedByHarness = !options.dopplerRunner && !usesCustomDopplerWorker;

  const preflight = await runPreflightChecks({
    llamaServerPath: options.llamaServerPath,
    llamacppUrl: options.llamacppUrl,
    ggufPath: options.ggufPath,
    expectedGgufSha256: options.verifyGgufSha256 === false ? null : cell.llamacpp.artifactSha256,
    dopplerModelDir: options.dopplerModelDir,
    expectedDopplerSha256: options.verifyDopplerSha256 === false ? null : cell.doppler.artifactSha256,
    gpuProbe: options.gpuProbe,
  });

  const provenance = {
    serverManagedByHarness,
    dopplerWorkerManagedByHarness,
    ggufSha256Verified: options.verifyGgufSha256 !== false
      && preflight.verified.ggufSha256 === cell.llamacpp.artifactSha256,
    dopplerSha256Verified: options.verifyDopplerSha256 !== false
      && preflight.verified.dopplerManifestSha256 === cell.doppler.artifactSha256,
  };

  if (!preflight.ok) {
    const report = evaluateGoal5NativeLlamaCpp({
      evidenceMode,
      cell,
      sharedContract,
      engineOverlays,
      provenance,
      qualityGates: options.qualityGates,
      qualityPolicy: options.qualityPolicy,
      platformGaps: preflight.gaps,
      preflightAnomalies: { cpuFallbackDetected: preflight.cpuFallbackDetected },
      coldPairs: [],
      warmPairs: [],
      warmupPairs: [],
    });
    report.preflight = preflight;
    return report;
  }

  if (options.preflightOnly) {
    const precisionTrackEligibility = evaluatePrecisionTrackEligibility(cell);
    return {
      schema: GOAL5_NATIVE_LLAMACPP_SCHEMA,
      generatedAt: new Date().toISOString(),
      preflightOnly: true,
      evidenceMode,
      claimable: false,
      claimGatePassed: false,
      cell,
      precisionTrackEligibility,
      sharedContract,
      engineOverlays,
      provenance,
      preflight,
      verdict: {
        status: precisionTrackEligibility.eligible ? 'preflight-passed' : 'quality-gate-failed',
        thresholdBucket: null,
        belowUnityCiUpper: false,
        withinTolerance: false,
        claimGatePassed: false,
        claimable: false,
        qualifiesForDeclaredTrack: false,
        label: precisionTrackEligibility.eligible
          ? `preflight-passed (${evidenceMode}, no timed execution)`
          : 'quality-gate-failed',
        reasons: precisionTrackEligibility.eligible
          ? ['Preflight checks passed; timed execution skipped (--preflight-only / --dry-run).']
          : precisionTrackEligibility.reasons,
      },
    };
  }

  const dopplerRunner = usesResidentDoppler
    ? null
    : (options.dopplerRunner ?? createSubprocessDopplerRunner({
      modelDir: preflight.verified.dopplerModelDir,
      modelId: cell.modelId,
      seed,
      runtimeProfile: options.runtimeProfile ?? null,
    }));

  const dopplerColdSpanLabel = usesResidentDoppler
    ? SYMMETRIC_COLD_SPAN_LABEL
    : 'initializeInference-model-load-plus-engine-internal-run (excludes Node start and module import)';
  const llamacppColdSpanLabel = serverManagedByHarness
    ? SYMMETRIC_COLD_SPAN_LABEL
    : 'attached-server-first-request (excludes process spawn and model load)';

  const baseExecutionResidency = {
    dopplerWarmResident: false,
    llamacppColdFreshProcessPerPair: serverManagedByHarness,
    dopplerColdFreshProcessPerPair: usesResidentDoppler,
    coldBoundariesMatched: usesResidentDoppler && serverManagedByHarness,
    coldBoundaries: {
      dopplerSpan: dopplerColdSpanLabel,
      llamacppSpan: llamacppColdSpanLabel,
    },
    harnessWarmResidency: null,
  };

  async function spawnManagedLlamaServer() {
    const ctxSize = options.ctxSize ?? (4096 + maxTokens);
    const serverArgs = buildLlamaServerArgs({
      ggufPath: preflight.verified.ggufPath,
      port,
      ctxSize,
      gpuLayers,
      cacheTypeK,
      cacheTypeV,
      flashAttn,
    });
    engineOverlays.llamacpp.serverArgs = serverArgs;
    const processStartMs = performance.now();
    const proc = spawn(preflight.verified.llamaServerPath, serverArgs, {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const modelLoadStartMs = performance.now();
    try {
      let stderrLog = '';
      proc.stderr?.on('data', (chunk) => {
        if (stderrLog.length < 131_072) stderrLog += String(chunk);
      });
      const client = createLlamaServerClient(`http://127.0.0.1:${port}`, { fetchImpl: options.fetchImpl });
      const healthTimeoutMs = options.healthTimeoutMs ?? 300_000;
      const healthPollMs = Math.min(250, Math.max(10, Math.floor(healthTimeoutMs / 5)));
      await client.waitForHealth(
        healthTimeoutMs,
        healthPollMs,
        () => proc.exitCode !== null
      );
      const readyAtMs = performance.now();
      const readyMs = Math.max(0, readyAtMs - processStartMs);
      const props = await client.fetchProps();
      const spawnedGpuEvidence = parseLlamaServerGpuEvidence(stderrLog, props);
      return {
        proc,
        client,
        readyMs,
        coldTimestampsStart: {
          'process-start': processStartMs,
          'model-load': modelLoadStartMs,
          ready: readyAtMs,
        },
        spawnedGpuEvidence,
      };
    } catch (error) {
      await stopManagedChild(proc);
      throw error;
    }
  }

  const spawnResidentDoppler = () => spawnManagedDopplerWorker({
    workerPath: resolvedDopplerWorkerPath,
    modelId: cell.modelId,
    modelDir: preflight.verified.dopplerModelDir,
    runtimeProfile: options.runtimeProfile ?? null,
    seed,
    prompt,
    maxTokens,
    initTimeoutMs: options.workerInitTimeoutMs ?? 300_000,
    commandTimeoutMs: options.workerCommandTimeoutMs ?? 600_000,
  });

  let activeManagedLlama = null;
  let activeDopplerWorker = null;
  let attachedClient = options.llamacppClient ?? null;
  let attachedGpuEvidence = null;
  let dopplerLogitAudit = null;
  const coldPairs = [];
  const warmupPairs = [];
  const warmPairs = [];
  const coldLogitAudits = [];
  const clockId = randomUUID();
  let nextCall = 0;
  let activeRequest = null;

  // Commit only complete pairs to the phase. A failed pair keeps its completed arms
  // separately so neither their timings nor a placeholder enter the paired statistics.
  async function executePair(phase, pairIndex, order, runDoppler, runLlama) {
    const completedArms = {};
    const engines = order === 'AB' ? ['doppler', 'llamacpp'] : ['llamacpp', 'doppler'];
    for (const engine of engines) {
      const callId = `${clockId}-${++nextCall}`;
      activeRequest = { phase, pairIndex, order, engine, callId, clockId, stage: 'request', completedArms };
      const run = engine === 'doppler' ? runDoppler : runLlama;
      completedArms[engine] = await run(activeRequest);
    }
    activeRequest = null;
    return {
      phase,
      pairIndex,
      order,
      promptTokenIds: sharedContract.promptTokenIds,
      requestedMaxTokens: maxTokens,
      ...completedArms,
    };
  }

  try {
    let tokenizeClient = attachedClient;
    if (!tokenizeClient) {
      if (options.llamacppUrl) {
        attachedClient = createLlamaServerClient(options.llamacppUrl, { fetchImpl: options.fetchImpl });
        await attachedClient.waitForHealth(options.healthTimeoutMs ?? 30_000, 50);
        const props = await attachedClient.fetchProps();
        attachedGpuEvidence = parseLlamaServerGpuEvidence('', props);
        tokenizeClient = attachedClient;
      } else {
        activeManagedLlama = await spawnManagedLlamaServer();
        tokenizeClient = activeManagedLlama.client;
      }
    }

    if (usesResidentDoppler) {
      activeDopplerWorker = await spawnResidentDoppler();
    }

    // Fail-closed token-ID identity check BEFORE any timed run.
    const [dopplerPromptIds, llamacppPromptIds] = await Promise.all([
      usesResidentDoppler ? activeDopplerWorker.tokenize(prompt) : dopplerRunner.tokenize(prompt),
      tokenizeClient.tokenize(prompt),
    ]);

    const tokenIdsEqual = Array.isArray(dopplerPromptIds)
      && Array.isArray(llamacppPromptIds)
      && dopplerPromptIds.length === llamacppPromptIds.length
      && dopplerPromptIds.every((id, idx) => id === llamacppPromptIds[idx]);

    if (!tokenIdsEqual) {
      const report = evaluateGoal5NativeLlamaCpp({
        evidenceMode,
        cell,
        sharedContract: {
          ...sharedContract,
          promptTokenIds: null,
          dopplerPromptTokenIds: dopplerPromptIds,
          llamacppPromptTokenIds: llamacppPromptIds,
        },
        engineOverlays,
        provenance,
        executionResidency: baseExecutionResidency,
        qualityGates: options.qualityGates,
        qualityPolicy: options.qualityPolicy,
        preflightAnomalies: { promptTokenMismatchCount: 1 },
        coldPairs: [],
        warmPairs: [],
        warmupPairs: [],
      });
      report.preflight = preflight;
      return report;
    }

    sharedContract.promptTokenIds = [...dopplerPromptIds];

    // If cold pairs are requested, shut down BOTH tokenizer probe processes cleanly so every
    // cold pair starts a genuinely fresh process for each managed engine.
    if (coldPairsCount > 0) {
      if (serverManagedByHarness && activeManagedLlama) {
        await stopManagedChild(activeManagedLlama.proc);
        activeManagedLlama = null;
      }
      if (usesResidentDoppler && activeDopplerWorker) {
        await activeDopplerWorker.shutdown();
        activeDopplerWorker = null;
      }
    }

    const dispatchDoppler = (request, runner) => dispatchRequest(request, (call) => runner.run({
      ...call, prompt, promptTokenIds: sharedContract.promptTokenIds, maxTokens, seed,
    }));
    const dispatchLlama = (request, client, spawnedGpuEvidence) => dispatchRequest(request, (call) =>
      client.complete(sharedContract.promptTokenIds, { ...call, maxTokens, seed, spawnedGpuEvidence }));

    const executeManagedColdDoppler = async (request) => {
      const { pairIndex, order } = request;
      if (usesResidentDoppler) {
        const coldWorker = await spawnResidentDoppler();
        activeDopplerWorker = coldWorker;
        try {
          const sample = await dispatchDoppler(request, coldWorker);
          // Untimed post-request logit audit on the same fresh cold worker; runs strictly AFTER
          // coldWorker.run() has captured endToEndMs and coldSpan.timestampsMs['first-request'].
          if (auditDopplerLogits) {
            activeRequest.completedArms.doppler = sample;
            activeRequest.stage = 'logit-audit';
            const audit = await coldWorker.auditLogits({ prompt, maxTokens, seed });
            const hasFiniteCounts = Number.isInteger(audit.nanLogitCount) && audit.nanLogitCount >= 0
              && Number.isInteger(audit.infLogitCount) && audit.infLogitCount >= 0;
            const pidMatched = audit.pid === coldWorker.harnessPid && audit.harnessPid === coldWorker.harnessPid;
            const tokenIdsMatched = Array.isArray(audit.generatedTokenIds)
              && audit.generatedTokenIds.length > 0
              && arraysEqualInt(sample.generatedTokenIds, audit.generatedTokenIds);
            const verifiedFinite = audit.logitFinitenessVerified === true
              && hasFiniteCounts
              && pidMatched
              && tokenIdsMatched;
            const observedNan = Number.isInteger(audit.nanLogitCount) && audit.nanLogitCount >= 0
              ? audit.nanLogitCount
              : 0;
            const observedInf = Number.isInteger(audit.infLogitCount) && audit.infLogitCount >= 0
              ? audit.infLogitCount
              : 0;

            sample.logitAuditMode = audit.auditMode;
            if (observedNan > 0 || observedInf > 0) {
              sample.nanLogitCount = observedNan;
              sample.infLogitCount = observedInf;
              sample.logitFinitenessVerified = verifiedFinite;
            } else if (verifiedFinite) {
              sample.nanLogitCount = 0;
              sample.infLogitCount = 0;
              sample.logitFinitenessVerified = true;
            } else {
              sample.nanLogitCount = null;
              sample.infLogitCount = null;
              sample.logitFinitenessVerified = false;
            }

            coldLogitAudits.push({
              pairIndex,
              order,
              executedAfterColdRequest: true,
              auditMode: audit.auditMode,
              workerPid: audit.pid,
              harnessPid: audit.harnessPid,
              stepsAudited: audit.stepsAudited,
              generatedTokenIds: audit.generatedTokenIds,
              tokenIdsMatchedColdPair: tokenIdsMatched,
              nanLogitCount: audit.nanLogitCount,
              infLogitCount: audit.infLogitCount,
              logitFinitenessVerified: verifiedFinite,
            });
          }
          return sample;
        } finally {
          await coldWorker.shutdown();
          if (activeDopplerWorker === coldWorker) activeDopplerWorker = null;
        }
      }
      return dispatchDoppler(request, dopplerRunner);
    };

    const executeManagedColdLlama = async (request) => {
      if (serverManagedByHarness) {
        const coldManaged = await spawnManagedLlamaServer();
        activeManagedLlama = coldManaged;
        try {
          const res = await dispatchLlama(request, coldManaged.client, coldManaged.spawnedGpuEvidence);
          res.modelLoadMs = coldManaged.readyMs;
          res.coldSpan = {
            steps: [...GOAL5_COLD_SPAN_STEPS],
            timestampsMs: {
              ...coldManaged.coldTimestampsStart,
              'first-request': request.responseCompleteMs,
            },
          };
          return res;
        } finally {
          await stopManagedChild(coldManaged.proc);
          if (activeManagedLlama === coldManaged) activeManagedLlama = null;
        }
      }
      return dispatchLlama(request, attachedClient, attachedGpuEvidence);
    };

    for (let i = 0; i < coldPairsCount; i += 1) {
      const order = i % 2 === 0 ? 'AB' : 'BA';
      coldPairs.push(await executePair(
        'cold', i, order, executeManagedColdDoppler, executeManagedColdLlama
      ));
    }

    let harnessWarmSpawnCount = 0;
    let harnessWarmInitCount = 0;
    const harnessWarmObservedPids = [];
    let harnessWarmAliveOnAllPairs = true;
    let harnessPidMatchesWorkerReplyOnAllPairs = true;

    if (warmupPairsCount > 0 || warmPairsCount > 0) {
      const phase = warmupPairsCount > 0 ? 'warmup' : 'warm';
      if (serverManagedByHarness && !activeManagedLlama) {
        activeRequest = { phase, pairIndex: 0, engine: 'llamacpp', stage: 'startup', completedArms: {} };
        activeManagedLlama = await spawnManagedLlamaServer();
      }
      if (usesResidentDoppler) {
        if (!activeDopplerWorker) {
          activeRequest = { phase, pairIndex: 0, engine: 'doppler', stage: 'startup', completedArms: {} };
          activeDopplerWorker = await spawnResidentDoppler();
        }
        // Exactly one resident Doppler worker process serves the entire warmup + warm phase.
        harnessWarmSpawnCount = 1;
        harnessWarmInitCount = 1;
      }
    }

    const warmLlamaClient = serverManagedByHarness ? activeManagedLlama?.client : attachedClient;
    const warmLlamaGpuEvidence = serverManagedByHarness ? activeManagedLlama?.spawnedGpuEvidence : attachedGpuEvidence;

    const executeResidentWarmPair = async (phase, pairIndex, order) => {
      const runDoppler = async (request) => {
        const runner = usesResidentDoppler ? activeDopplerWorker : dopplerRunner;
        const sample = await dispatchDoppler(request, runner);
        if (usesResidentDoppler && phase === 'warm') {
          const harnessPid = activeDopplerWorker.harnessPid;
          harnessWarmObservedPids.push(harnessPid);
          if (!sample.harnessAliveDuringRun || activeDopplerWorker.proc.exitCode !== null) {
            harnessWarmAliveOnAllPairs = false;
          }
          if (sample.workerPid !== harnessPid || sample.loadCount !== 1) {
            harnessPidMatchesWorkerReplyOnAllPairs = false;
          }
        }
        return sample;
      };
      const runLlama = (request) => dispatchLlama(request, warmLlamaClient, warmLlamaGpuEvidence);

      return executePair(phase, pairIndex, order, runDoppler, runLlama);
    };

    for (let i = 0; i < warmupPairsCount; i += 1) {
      const order = i % 2 === 0 ? 'AB' : 'BA';
      warmupPairs.push(await executeResidentWarmPair('warmup', i, order));
    }

    for (let i = 0; i < warmPairsCount; i += 1) {
      const order = i % 2 === 0 ? 'AB' : 'BA';
      warmPairs.push(await executeResidentWarmPair('warm', i, order));
    }

    // Post-timed untimed Doppler logit-finiteness audit (runs strictly AFTER all timed warm pairs).
    let warmLogitAudit = null;
    if (usesResidentDoppler && activeDopplerWorker && auditDopplerLogits && warmPairs.length > 0) {
      activeRequest = { phase: 'warm', pairIndex: null, engine: 'doppler', stage: 'logit-audit', completedArms: {} };
      const audit = await activeDopplerWorker.auditLogits({ prompt, maxTokens, seed });
      activeRequest = null;
      const mismatchedPairIndices = [];
      for (let i = 0; i < warmPairs.length; i += 1) {
        if (!arraysEqualInt(warmPairs[i].doppler.generatedTokenIds, audit.generatedTokenIds)) {
          mismatchedPairIndices.push(i);
        }
      }
      const hasFiniteCounts = Number.isInteger(audit.nanLogitCount) && audit.nanLogitCount >= 0
        && Number.isInteger(audit.infLogitCount) && audit.infLogitCount >= 0;
      const pidMatched = audit.pid === activeDopplerWorker.harnessPid
        && audit.harnessPid === activeDopplerWorker.harnessPid;
      const tokenIdsMatchedAllWarmPairs = Array.isArray(audit.generatedTokenIds)
        && audit.generatedTokenIds.length > 0
        && mismatchedPairIndices.length === 0;
      const verifiedFinite = audit.logitFinitenessVerified === true
        && hasFiniteCounts
        && pidMatched
        && tokenIdsMatchedAllWarmPairs;

      warmLogitAudit = {
        executedAfterWarmPairs: true,
        auditMode: audit.auditMode,
        workerPid: audit.pid,
        harnessPid: audit.harnessPid,
        stepsAudited: audit.stepsAudited,
        generatedTokenIds: audit.generatedTokenIds,
        tokenIdsMatchedAllWarmPairs,
        mismatchedPairIndices,
        nanLogitCount: audit.nanLogitCount,
        infLogitCount: audit.infLogitCount,
        logitFinitenessVerified: verifiedFinite,
      };

      const observedNan = Number.isInteger(audit.nanLogitCount) && audit.nanLogitCount >= 0
        ? audit.nanLogitCount
        : 0;
      const observedInf = Number.isInteger(audit.infLogitCount) && audit.infLogitCount >= 0
        ? audit.infLogitCount
        : 0;
      for (let i = 0; i < warmPairs.length; i += 1) {
        const d = warmPairs[i].doppler;
        d.logitAuditMode = audit.auditMode;
        if (observedNan > 0 || observedInf > 0) {
          d.nanLogitCount = i === 0 ? observedNan : 0;
          d.infLogitCount = i === 0 ? observedInf : 0;
          d.logitFinitenessVerified = verifiedFinite;
        } else if (verifiedFinite) {
          d.nanLogitCount = 0;
          d.infLogitCount = 0;
          d.logitFinitenessVerified = true;
        } else {
          d.nanLogitCount = null;
          d.infLogitCount = null;
          d.logitFinitenessVerified = false;
        }
      }
    }

    if (warmLogitAudit || coldLogitAudits.length > 0) {
      const allColdAuditsVerified = coldLogitAudits.every((entry) => entry.logitFinitenessVerified === true);
      if (warmLogitAudit) {
        dopplerLogitAudit = {
          ...warmLogitAudit,
          coldAudits: coldLogitAudits,
          coldLogitFinitenessVerified: coldLogitAudits.length > 0 ? allColdAuditsVerified : null,
          warmLogitFinitenessVerified: warmLogitAudit.logitFinitenessVerified,
          logitFinitenessVerified: warmLogitAudit.logitFinitenessVerified
            && (coldLogitAudits.length === 0 || allColdAuditsVerified),
        };
      } else {
        dopplerLogitAudit = {
          executedAfterWarmPairs: false,
          auditMode: coldLogitAudits[0].auditMode,
          coldAudits: coldLogitAudits,
          coldLogitFinitenessVerified: allColdAuditsVerified,
          warmLogitFinitenessVerified: null,
          logitFinitenessVerified: allColdAuditsVerified,
        };
      }
      engineOverlays.doppler.logitAudit = dopplerLogitAudit;
    }

    const distinctHarnessPids = [...new Set(harnessWarmObservedPids)];
    const harnessWarmResidency = usesResidentDoppler
      ? {
        observedPids: distinctHarnessPids,
        perPairHarnessPids: [...harnessWarmObservedPids],
        harnessSpawnCount: harnessWarmSpawnCount,
        harnessInitCount: harnessWarmInitCount,
        allProcessAliveDuringWarm: harnessWarmAliveOnAllPairs,
        workerPidMatchesHarnessPid: harnessPidMatchesWorkerReplyOnAllPairs,
        verified: Boolean(
          warmPairs.length > 0
          && harnessWarmSpawnCount === 1
          && harnessWarmInitCount === 1
          && distinctHarnessPids.length === 1
          && harnessWarmObservedPids.length === warmPairs.length
          && harnessWarmAliveOnAllPairs
          && harnessPidMatchesWorkerReplyOnAllPairs
        ),
      }
      : null;

    const executionResidency = {
      ...baseExecutionResidency,
      dopplerWarmResident: Boolean(harnessWarmResidency?.verified),
      harnessWarmResidency,
    };

    const report = evaluateGoal5NativeLlamaCpp({
      evidenceMode,
      cell,
      sharedContract,
      engineOverlays,
      provenance,
      executionResidency,
      qualityGates: options.qualityGates,
      qualityPolicy: options.qualityPolicy,
      coldPairs,
      warmPairs,
      warmupPairs,
    });
    report.preflight = preflight;
    if (dopplerLogitAudit) {
      report.dopplerLogitAudit = dopplerLogitAudit;
    }
    return report;
  } catch (error) {
    if (!activeRequest) throw error;
    const message = error instanceof Error ? error.message : String(error);
    const { phase, pairIndex, engine, stage } = activeRequest;
    const location = pairIndex === null ? phase : `${phase} pair ${pairIndex}`;
    const report = evaluateGoal5NativeLlamaCpp({
      evidenceMode, cell, sharedContract, engineOverlays, provenance,
      executionResidency: baseExecutionResidency,
      qualityGates: options.qualityGates,
      qualityPolicy: options.qualityPolicy,
      coldPairs, warmupPairs, warmPairs,
      platformGaps: [`${location} ${engine} ${stage} failed: ${message}`],
    });
    report.failure = { ...activeRequest, message };
    report.preflight = preflight;
    if (coldLogitAudits.length > 0) report.dopplerLogitAudit = { coldAudits: coldLogitAudits };
    return report;
  } finally {
    try {
      if (activeDopplerWorker) await activeDopplerWorker.shutdown();
    } finally {
      if (activeManagedLlama) await stopManagedChild(activeManagedLlama.proc);
    }
  }
}

export async function main(argv = process.argv.slice(2)) {
  const flags = parseArgs(argv);
  if (flags.help) {
    console.log(usage());
    return { exitCode: 0, report: null };
  }

  let cellConfig = {};
  if (flags.cell) {
    cellConfig = JSON.parse(await fs.readFile(path.resolve(flags.cell), 'utf8'));
  }
  const baseCell = cellConfig.cell ?? cellConfig;
  const cell = {
    ...baseCell,
    host: flags.host ?? baseCell.host,
    modelId: flags['model-id'] ?? baseCell.modelId,
    surface: flags.surface ?? baseCell.surface,
    precisionTrack: flags['precision-track'] ?? baseCell.precisionTrack,
  };

  let dopplerRunner = null;
  if (flags['doppler-runner']) {
    const mod = await import(pathToFileURL(path.resolve(flags['doppler-runner'])).href);
    if (typeof mod.createDopplerRunner === 'function') {
      dopplerRunner = await mod.createDopplerRunner({ cell, flags });
    } else if (typeof mod.tokenize === 'function' && typeof mod.run === 'function') {
      dopplerRunner = mod;
    } else {
      throw new Error(
        `--doppler-runner module must export createDopplerRunner() or { tokenize, run }: ${flags['doppler-runner']}`
      );
    }
  }

  const auditDopplerLogitsFlag = flags['no-audit-doppler-logits']
    ? false
    : (flags['audit-doppler-logits'] ? true : undefined);

  const report = await runGoal5NativeComparison({
    cell,
    evidenceMode: flags['evidence-mode'] ?? (dopplerRunner ? 'mock' : undefined),
    dopplerMode: flags['doppler-mode'] ?? cellConfig.dopplerMode ?? undefined,
    dopplerWorkerPath: flags['doppler-worker'] ?? cellConfig.dopplerWorkerPath ?? null,
    auditDopplerLogits: auditDopplerLogitsFlag,
    prompt: flags.prompt ?? cellConfig.prompt ?? DEFAULT_SHARED_PROMPT,
    maxTokens: parsePositiveInteger(flags['max-tokens'], '--max-tokens', cellConfig.maxTokens ?? DEFAULT_MAX_TOKENS),
    coldPairs: parseNonNegativeInteger(flags['cold-pairs'], '--cold-pairs', cellConfig.coldPairs ?? DEFAULT_COLD_PAIRS),
    warmupPairs: parseNonNegativeInteger(flags['warmup-pairs'], '--warmup-pairs', cellConfig.warmupPairs ?? DEFAULT_WARMUP_PAIRS),
    warmPairs: parseNonNegativeInteger(flags['warm-pairs'], '--warm-pairs', cellConfig.warmPairs ?? DEFAULT_WARM_PAIRS),
    seed: parseNonNegativeInteger(flags.seed, '--seed', cellConfig.seed ?? DEFAULT_SEED),
    gpuLayers: parsePositiveInteger(flags['gpu-layers'], '--gpu-layers', 99),
    cacheTypeK: flags['cache-type-k'] ?? 'f16',
    cacheTypeV: flags['cache-type-v'] ?? 'f16',
    flashAttn: flags['flash-attn'] ?? 'on',
    port: parsePositiveInteger(flags.port, '--port', 18080),
    dopplerModelDir: flags['doppler-model-dir'] ?? cellConfig.dopplerModelDir ?? null,
    runtimeProfile: flags['runtime-profile'] ?? cellConfig.runtimeProfile ?? null,
    ggufPath: flags.gguf ?? cellConfig.ggufPath ?? null,
    llamaServerPath: flags['llama-server'] ?? cellConfig.llamaServerPath ?? null,
    llamacppUrl: flags['llamacpp-url'] ?? cellConfig.llamacppUrl ?? null,
    qualityGates: cellConfig.qualityGates ?? null,
    qualityPolicy: cellConfig.qualityPolicy ?? null,
    expectedTokenIds: cellConfig.expectedTokenIds ?? null,
    preflightOnly: Boolean(flags['preflight-only'] || flags['dry-run']),
    dopplerRunner,
  });

  if (flags.out) {
    const outPath = path.resolve(flags.out);
    await fs.mkdir(path.dirname(outPath), { recursive: true });
    await fs.writeFile(outPath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
  }

  console.log(JSON.stringify(report, null, 2));

  let exitCode = 0;
  if (report.failure) {
    exitCode = 1;
  } else if (report.verdict.status === 'platform-gap') {
    exitCode = flags['record-gap'] ? 0 : 1;
  } else if (report.verdict.status === 'quality-gate-failed') {
    exitCode = 1;
  }

  return { exitCode, report };
}

const isDirectEntrypoint = process.argv[1]
  && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectEntrypoint) {
  main()
    .then(({ exitCode }) => {
      // Let stdout drain the entire receipt even on a failed request.
      process.exitCode = exitCode;
    })
    .catch((error) => {
      console.error(JSON.stringify({
        schema: GOAL5_NATIVE_LLAMACPP_SCHEMA,
        error: error instanceof Error ? error.message : String(error),
      }, null, 2));
      process.exit(1);
    });
}
