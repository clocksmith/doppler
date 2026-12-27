#!/usr/bin/env node
/**
 * Physical-GPU benchmark for Demo 2: live mid-prefill Doppler scheduling policy
 * switch while a WebGPU canvas animates on the same GPUDevice.
 *
 * Uses Doppler's real CommandRecorder, submitPrefillLayerChunk, and
 * normalizePrefillSchedulingPolicy over a synthetic 32-layer compute workload
 * (no external model weights required; pure GPU scheduling & frame-pacing proof).
 *
 * Runs on both Stock Chrome (ordinary WebGPU / Dawn) and Installed Fawn
 * (forced Doe via Fawn.app wrapper).
 *
 * Usage:
 *   node tools/bench-prefill-canvas-policy.js [--layers=32] [--out=artifacts/prefill-canvas-policy]
 */
import http from 'node:http';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, '..');
const FAWN_PLAYWRIGHT = resolve(REPO_ROOT, '../fawn/browser/chromium/node_modules/playwright-core');
const require = createRequire(import.meta.url);
const { chromium } = require(existsSync(FAWN_PLAYWRIGHT) ? FAWN_PLAYWRIGHT : 'playwright-core');

function parseArg(name, fallback) {
  const prefix = `--${name}=`;
  const match = process.argv.find((arg) => arg.startsWith(prefix));
  return match ? match.slice(prefix.length) : fallback;
}

const NUM_LAYERS = Number.parseInt(parseArg('layers', '32'), 10);
const OUT_DIR = resolve(REPO_ROOT, parseArg('out', 'artifacts/prefill-canvas-policy'));
const FAWN_BIN = parseArg('fawn-bin', '/Users/xyz/Applications/Fawn.app/Contents/MacOS/Chromium');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

function startStaticServer(rootDir) {
  return new Promise((resolveServer, rejectServer) => {
    const server = http.createServer((req, res) => {
      const headers = {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'require-corp',
      };
      const urlPath = (req.url || '/').split('?')[0];
      if (urlPath === '/' || urlPath === '/index.html') {
        res.writeHead(200, { ...headers, 'Content-Type': 'text/html; charset=utf-8' });
        res.end('<!doctype html><meta charset="utf-8"><canvas id="c" width="512" height="512"></canvas>');
        return;
      }
      const filePath = resolve(rootDir, '.' + urlPath);
      if (!filePath.startsWith(rootDir) || !existsSync(filePath)) {
        res.writeHead(404, headers);
        res.end('Not found');
        return;
      }
      const ext = extname(filePath);
      res.writeHead(200, { ...headers, 'Content-Type': MIME[ext] || 'application/octet-stream' });
      res.end(readFileSync(filePath));
    });
    server.on('error', rejectServer);
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolveServer({ server, baseUrl: `http://127.0.0.1:${port}` });
    });
  });
}

async function runLane({ laneId, baseUrl, launchOptions }) {
  const browser = await chromium.launch(launchOptions);
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    page.on('pageerror', (err) => console.error(`[${laneId} pageerror]`, err));
    await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });

    const result = await page.evaluate(async ({ numLayers }) => {
      const {
        normalizePrefillSchedulingPolicy,
        createPrefillPace,
        submitPrefillLayerChunk,
      } = await import('/src/inference/pipelines/text/generator/prefill/prefill-scheduling-policy.js');
      const { CommandRecorder } = await import('/src/gpu/command-recorder.js');

      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('navigator.gpu.requestAdapter() returned null');
      const adapterInfo = adapter.info ? {
        vendor: adapter.info.vendor,
        architecture: adapter.info.architecture,
        isFallbackAdapter: Boolean(adapter.isFallbackAdapter ?? adapter.info.isFallbackAdapter),
      } : null;
      const device = await adapter.requestDevice();

      // Configure interactive WebGPU canvas on the SAME GPUDevice.
      const canvas = document.getElementById('c');
      const gpuCtx = canvas.getContext('webgpu');
      const format = navigator.gpu.getPreferredCanvasFormat();
      gpuCtx.configure({ device, format, alphaMode: 'opaque' });

      const renderModule = device.createShaderModule({
        code: `
struct Uniforms { t: f32, px: f32, py: f32, _pad: f32 };
@group(0) @binding(0) var<uniform> u: Uniforms;
@vertex fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
  var pos = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  return vec4(pos[idx], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = p.xy / 512.0;
  let d = length(uv - vec2(u.px, u.py));
  let wave = 0.5 + 0.5 * sin(d * 24.0 - u.t * 4.0);
  return vec4(wave, 0.3 + 0.4 * uv.x, 0.5 + 0.4 * uv.y, 1.0);
}`,
      });
      const renderPipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: renderModule, entryPoint: 'vs' },
        fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      const uniformBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const renderBindGroup = device.createBindGroup({
        layout: renderPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uniformBuf } }],
      });

      // Heavy transformer-style compute layer (resident weights + hidden state).
      const ELEMS = 65536; // 256 KiB f32 hidden state + 256 KiB resident weights
      const BYTES = ELEMS * 4;
      const computeModule = device.createShaderModule({
        code: `
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read_write> hidden: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= ${ELEMS}u) { return; }
  var acc = hidden[i];
  let w = weights[i];
  for (var k = 0u; k < 8192u; k = k + 1u) {
    acc = ((acc * 1664525u + w + k) ^ (acc >> 13u));
  }
  hidden[i] = acc;
}`,
      });
      const computePipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: computeModule, entryPoint: 'main' },
      });
      const weightsBuf = device.createBuffer({
        size: BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const hiddenBuf = device.createBuffer({
        size: BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      const readbackBuf = device.createBuffer({
        size: BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const initWeights = new Uint32Array(ELEMS);
      for (let i = 0; i < ELEMS; i += 1) initWeights[i] = ((i * 2654435761) >>> 0) ^ 0x9e3779b9;
      device.queue.writeBuffer(weightsBuf, 0, initWeights);
      const zeroHidden = new Uint32Array(ELEMS);
      const computeBindGroup = device.createBindGroup({
        layout: computePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: weightsBuf } },
          { binding: 1, resource: { buffer: hiddenBuf } },
        ],
      });

      async function sha256Hex(buffer) {
        const digest = await crypto.subtle.digest('SHA-256', buffer);
        return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, '0')).join('');
      }

      // Live canvas animation loop measuring frame gaps during prefill.
      let rafActive = false;
      let frameTimestamps = [];
      let rafHandle = 0;
      function startCanvasLoop() {
        rafActive = true;
        frameTimestamps = [performance.now()];
        const tick = (now) => {
          if (!rafActive) return;
          frameTimestamps.push(now);
          const t = now * 0.001;
          device.queue.writeBuffer(uniformBuf, 0, new Float32Array([t, 0.5 + 0.3 * Math.cos(t), 0.5 + 0.3 * Math.sin(t), 0]));
          const enc = device.createCommandEncoder({ label: 'canvas-frame' });
          const pass = enc.beginRenderPass({
            colorAttachments: [{
              view: gpuCtx.getCurrentTexture().createView(),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0.05, g: 0.06, b: 0.09, a: 1 },
            }],
          });
          pass.setPipeline(renderPipeline);
          pass.setBindGroup(0, renderBindGroup);
          pass.draw(3);
          pass.end();
          device.queue.submit([enc.finish()]);
          rafHandle = requestAnimationFrame(tick);
        };
        rafHandle = requestAnimationFrame(tick);
      }
      function stopCanvasLoop() {
        rafActive = false;
        cancelAnimationFrame(rafHandle);
        const deltas = [];
        for (let i = 1; i < frameTimestamps.length; i += 1) {
          deltas.push(frameTimestamps[i] - frameTimestamps[i - 1]);
        }
        return { timestamps: frameTimestamps, deltas };
      }

      function summarizeFrames(deltas) {
        if (!deltas.length) return { frameCount: 0, missedFramesGt25ms: 0, maxGapMs: null, p95GapMs: null };
        const sorted = [...deltas].sort((a, b) => a - b);
        const p95Idx = Math.min(sorted.length - 1, Math.ceil(0.95 * sorted.length) - 1);
        return {
          frameCount: deltas.length,
          missedFramesGt25ms: deltas.filter((d) => d > 25).length,
          maxGapMs: Number(sorted[sorted.length - 1].toFixed(2)),
          p95GapMs: Number(sorted[p95Idx].toFixed(2)),
        };
      }

      async function runScenario({ scenarioId, initialPolicy, switchAtLayer = null, switchToPolicy = null }) {
        // Reset hidden state only; resident weightsBuf is NEVER reuploaded.
        device.queue.writeBuffer(hiddenBuf, 0, zeroHidden);
        await device.queue.onSubmittedWorkDone();

        const state = {
          prefillSchedulingPolicy: normalizePrefillSchedulingPolicy(initialPolicy),
          stats: { prefillChunkCount: 0, prefillPolicyTransitions: [] },
        };
        const submittedChunks = [];
        const settleSubmittedChunks = async () => {
          for (const chunk of submittedChunks.splice(0)) {
            await chunk.completeDeferredCleanup();
          }
        };

        startCanvasLoop();
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const startMs = performance.now();
        let switchTimestampMs = null;

        let currentRecorder = new CommandRecorder(device, `${scenarioId}-chunk0`);
        let layersSinceChunkSubmit = 0;
        let lastPolicyId = state.prefillSchedulingPolicy?.id ?? 'default';
        const boundaries = [];

        for (let l = 0; l < numLayers; l += 1) {
          const enc = currentRecorder.getEncoder();
          const pass = enc.beginComputePass();
          pass.setPipeline(computePipeline);
          pass.setBindGroup(0, computeBindGroup);
          // 4 sequential dispatches per layer to model QKV/Attn/FFN/Norm work.
          for (let d = 0; d < 4; d += 1) {
            pass.dispatchWorkgroups(ELEMS / 64, 1, 1);
          }
          pass.end();

          layersSinceChunkSubmit += 1;
          const activeChunkLayers = state.prefillSchedulingPolicy?.chunkLayers ?? 8;
          if (l < numLayers - 1 && layersSinceChunkSubmit >= activeChunkLayers) {
            const layers = layersSinceChunkSubmit;
            layersSinceChunkSubmit = 0;
            const res = await submitPrefillLayerChunk({
              state,
              layer: l,
              layers,
              pace: createPrefillPace(0, null), // measures the policies as given
              numLayers,
              numTokens: 512,
              startPos: 0,
              baseChunkLayers: 8,
              fallbackSubmitMode: 'async',
              resolveMaxInFlight: () => 2,
              lastPolicyId,
              currentRecorder,
              submittedChunks,
              settleSubmittedChunks,
              recordRecorderStats: () => {},
              recordProfile: async () => {},
              opts: {
                onPrefillChunkBoundary(ev) {
                  boundaries.push(ev);
                  if (switchAtLayer !== null && ev.layer === switchAtLayer && switchToPolicy) {
                    switchTimestampMs = performance.now();
                    state.prefillSchedulingPolicy = normalizePrefillSchedulingPolicy(switchToPolicy);
                  }
                },
              },
            });
            lastPolicyId = res.policyId;
            currentRecorder = new CommandRecorder(device, `${scenarioId}-chunk-${l + 1}`);
          }
        }

        // Final chunk + readback checksum.
        if (submittedChunks.length > 0) await settleSubmittedChunks();
        const finalEnc = currentRecorder.getEncoder();
        finalEnc.copyBufferToBuffer(hiddenBuf, 0, readbackBuf, 0, BYTES);
        await currentRecorder.submitAndWait();
        const prefillMs = performance.now() - startMs;

        const { timestamps, deltas } = stopCanvasLoop();
        await readbackBuf.mapAsync(GPUMapMode.READ);
        const hash = await sha256Hex(readbackBuf.getMappedRange().slice(0));
        readbackBuf.unmap();

        let beforeSwitch = null;
        let afterSwitch = null;
        if (switchTimestampMs !== null) {
          const beforeDeltas = [];
          const afterDeltas = [];
          for (let i = 1; i < timestamps.length; i += 1) {
            const delta = timestamps[i] - timestamps[i - 1];
            if (timestamps[i] <= switchTimestampMs) beforeDeltas.push(delta);
            else afterDeltas.push(delta);
          }
          beforeSwitch = summarizeFrames(beforeDeltas);
          afterSwitch = summarizeFrames(afterDeltas);
        }

        return {
          scenarioId,
          prefillMs: Number(prefillMs.toFixed(2)),
          chunkCount: state.stats.prefillChunkCount + 1,
          policyTransitions: state.stats.prefillPolicyTransitions,
          outputHash: hash,
          canvas: summarizeFrames(deltas),
          beforeSwitch,
          afterSwitch,
        };
      }

      const throughputPolicy = {
        id: 'throughput',
        chunkLayers: 8,
        chunkSubmitMode: 'async',
        maxInFlightChunks: 2,
        yieldBetweenChunks: 'none',
      };
      const interactivePolicy = {
        id: 'interactive',
        chunkLayers: 1,
        chunkSubmitMode: 'sync',
        maxInFlightChunks: 1,
        yieldBetweenChunks: 'animation-frame',
      };

      // Warmup once to compile pipelines.
      await runScenario({ scenarioId: 'warmup', initialPolicy: throughputPolicy });

      const throughputOnly = await runScenario({
        scenarioId: 'throughput-only',
        initialPolicy: throughputPolicy,
      });
      const liveSwitchMidPrefill = await runScenario({
        scenarioId: 'live-switch-mid-prefill',
        initialPolicy: throughputPolicy,
        switchAtLayer: 7,
        switchToPolicy: interactivePolicy,
      });
      const interactiveOnly = await runScenario({
        scenarioId: 'interactive-only',
        initialPolicy: interactivePolicy,
      });

      return {
        userAgent: navigator.userAgent,
        crossOriginIsolated: globalThis.crossOriginIsolated === true,
        adapterInfo,
        allHashesMatch:
          throughputOnly.outputHash === liveSwitchMidPrefill.outputHash
          && throughputOnly.outputHash === interactiveOnly.outputHash,
        scenarios: { throughputOnly, liveSwitchMidPrefill, interactiveOnly },
      };
    }, { numLayers: NUM_LAYERS });

    let doeDylibMapped = false;
    if (laneId.includes('fawn')) {
      try {
        const pids = execFileSync('pgrep', ['-f', 'Fawn.app'], { encoding: 'utf8' }).trim().split(/\s+/).filter(Boolean);
        if (pids.length) {
          const lsofOut = execFileSync('lsof', ['-p', pids.join(',')], { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
          doeDylibMapped = lsofOut.includes('libwebgpu_doe');
        }
      } catch {
        doeDylibMapped = false;
      }
    }

    await browser.close();
    return { laneId, doeDylibMapped, ...result };
  } catch (error) {
    await browser.close();
    throw error;
  }
}

mkdirSync(OUT_DIR, { recursive: true });
const { server, baseUrl } = await startStaticServer(REPO_ROOT);

try {
  const stockChrome = await runLane({
    laneId: 'stock-chrome-webgpu',
    baseUrl,
    launchOptions: {
      channel: 'chrome',
      headless: false,
      args: ['--enable-unsafe-webgpu', '--window-size=600,600'],
    },
  });
  const installedFawn = await runLane({
    laneId: 'installed-fawn-forced-doe',
    baseUrl,
    launchOptions: {
      executablePath: FAWN_BIN,
      headless: false,
      args: ['--enable-unsafe-webgpu', '--window-size=600,600'],
    },
  });

  const summary = {
    generatedAt: new Date().toISOString(),
    numLayers: NUM_LAYERS,
    workloadNote: 'Synthetic 32-layer compute workload over resident 256 KiB weights using real Doppler CommandRecorder + submitPrefillLayerChunk alongside a live WebGPU canvas on the same GPUDevice.',
    crossBrowserHashMatch:
      stockChrome.scenarios.throughputOnly.outputHash === installedFawn.scenarios.throughputOnly.outputHash,
    lanes: { stockChrome, installedFawn },
  };
  writeFileSync(join(OUT_DIR, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log(JSON.stringify(summary, null, 2));
} finally {
  server.close();
}
