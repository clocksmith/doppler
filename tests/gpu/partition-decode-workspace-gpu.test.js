import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { probeNodeGPU } from '../helpers/gpu-probe.js';
import { getDevice, destroyDevice } from '../../src/gpu/device.js';
import { createTensor } from '../../src/gpu/tensor.js';
import { createWeightBuffer } from '../../src/gpu/weight-buffer.js';
import { acquireBuffer, releaseBuffer, readBuffer, uploadData, getBufferPool } from '../../src/memory/buffer-pool.js';
import { recordRMSNorm } from '../../src/gpu/kernels/rmsnorm.js';
import { recordMatmul } from '../../src/gpu/kernels/matmul.js';
import { KVCache } from '../../src/inference/kv-cache/base.js';
import { releaseNodeWebGPU } from '../../src/tooling/node-webgpu.js';

const requireGpu = process.argv.includes('--require-gpu');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  assert(!requireGpu, probe.reason);
  console.log(`partition-decode-workspace-gpu: skipped (${probe.reason})`);
  process.exit(0);
}

const device = getDevice();
const gpuErrors = [];
device.addEventListener('uncapturederror', (event) => gpuErrors.push(event.error.message));

// Track direct device buffer allocations/destroys (DecodeBufferManager + PreparedDecodeWorkspace).
const origCreateBuffer = device.createBuffer.bind(device);
const trackedDirect = [];
device.createBuffer = function trackedCreateBuffer(descriptor) {
  const buf = origCreateBuffer(descriptor);
  const label = descriptor?.label ?? '';
  if (label.startsWith('decode_') || label.startsWith('prepared_decode_')) {
    const entry = { label, destroyed: false };
    const origDestroy = buf.destroy.bind(buf);
    buf.destroy = function trackedDestroy() {
      entry.destroyed = true;
      return origDestroy();
    };
    trackedDirect.push(entry);
  }
  return buf;
};

const execTarget = new URL('../../src/inference/pipelines/text/partitions/partition-execution.js', import.meta.url).href;
const attemptTarget = new URL('../../src/inference/pipelines/text/partitions/partition-attempt.js', import.meta.url).href;

const HIDDEN = 64;
const VOCAB = 128;

let currentPartition = null;
const layerWeights = [];

globalThis.partitionDecodeWorkspaceGpuHarness = {
  resolvePartition: () => currentPartition,
  createCache: (config) => new KVCache({
    numLayers: 3, numHeads: 1, headDim: 16, maxSeqLen: config.session.kvcache.maxSeqLen,
    pageSize: 4, kvDtype: 'f32', layout: 'paged', useGPU: true,
  }),
  async runRealLayer(layerIdx, hiddenBuffer, numTokens, _prefill, context) {
    const { normWeight, projWeight } = layerWeights[layerIdx];
    const recorder = context.recorder;
    const inputTensor = createTensor(hiddenBuffer, 'f32', [numTokens, HIDDEN], `layer_${layerIdx}_in`);
    const ws = recorder?.decodeWorkspace ?? null;
    const normOut = ws ? ws.getBuffer(`norm:${layerIdx}:input_norm`, numTokens * HIDDEN * 4) : undefined;
    const normed = await recordRMSNorm(recorder, inputTensor, normWeight, 1e-5, {
      batchSize: numTokens,
      hiddenSize: HIDDEN,
      rmsNormWeightOffset: false,
      outputBuffer: normOut,
      layerIdx,
      role: 'input_norm',
    });
    const outBuf = context.decodeBuffers?.getOutputHiddenBuffer() ?? undefined;
    const projected = await recordMatmul(recorder, normed, projWeight, numTokens, HIDDEN, HIDDEN, {
      transposeB: 'auto',
      outputDtype: 'f32',
      outputBuffer: outBuf,
      workspaceSlot: `proj:${layerIdx}`,
    });
    if (!ws?.ownsBuffer(normed.buffer)) recorder.trackTemporaryBuffer(normed.buffer);
    return projected.buffer;
  },
};

const execMods = {
  '../execution/layer.js': 'export const processLayer = (...a) => partitionDecodeWorkspaceGpuHarness.runRealLayer(...a);',
  '../execution/layer-partition-contract.js': `export { validateActivationTensorShape, getPartitionActivationContract } from '${new URL('../../src/inference/pipelines/text/execution/layer-partition-contract.js', import.meta.url).href}';
    export const resolveLayerPartition = () => partitionDecodeWorkspaceGpuHarness.resolvePartition();`,
};
const attemptMods = {
  '../init.js': 'export const createKVCache = (_m, _g, _d, config) => partitionDecodeWorkspaceGpuHarness.createCache(config);',
  '../execution/layer-partition-contract.js': 'export const resolveLayerPartition = () => partitionDecodeWorkspaceGpuHarness.resolvePartition();',
};

const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL === execTarget && execMods[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(execMods[specifier])}`, shortCircuit: true };
    }
    if (context.parentURL === attemptTarget && attemptMods[specifier]) {
      return { url: `data:text/javascript,${encodeURIComponent(attemptMods[specifier])}`, shortCircuit: true };
    }
    return next(specifier, context);
  },
});

const ownedWeights = [];
function uploadWeight(data, label) {
  const buf = acquireBuffer(data.byteLength, undefined, label);
  uploadData(buf, data);
  ownedWeights.push(buf);
  return buf;
}

const summary = [];
try {
  const { executePartitionLayers } = await import(execTarget);
  const { createPartitionAttempt } = await import(attemptTarget);

  for (let l = 0; l < 3; l++) {
    const norm = Float32Array.from({ length: HIDDEN }, (_, i) => 0.9 + 0.1 * Math.cos((i + l + 1) * 0.19));
    const proj = Float32Array.from({ length: HIDDEN * HIDDEN }, (_, i) => Math.sin((i + l * 31 + 1) * 0.07) * 0.12);
    const normWeight = uploadWeight(norm, `w_norm_${l}`);
    const projBuf = uploadWeight(proj, `w_proj_${l}`);
    layerWeights.push({
      normWeight,
      projWeight: createWeightBuffer(projBuf, 'f32', 'row', [HIDDEN, HIDDEN], `w_proj_${l}`),
    });
  }
  const finalNormBuf = uploadWeight(Float32Array.from({ length: HIDDEN }, (_, i) => 1.0 + 0.05 * Math.sin(i * 0.2)), 'w_final_norm');
  const lmHeadBuf = uploadWeight(Float32Array.from({ length: VOCAB * HIDDEN }, (_, i) => Math.cos((i + 1) * 0.05) * 0.1), 'w_lm_head');
  const lmHeadWeight = createWeightBuffer(lmHeadBuf, 'f32', 'row', [VOCAB, HIDDEN], 'w_lm_head');

  const makeOwner = (usePreparedDecodeWorkspace) => ({
    useGPU: true,
    manifest: {},
    modelPartition: { index: 1, plan: { activationDtype: 'f32', hiddenSize: HIDDEN, vocabSize: VOCAB } },
    modelConfig: {
      hiddenSize: HIDDEN, intermediateSize: HIDDEN * 2, vocabSize: VOCAB, maxSeqLen: 16,
      useMoE: false, numKvSharedLayers: 0, hiddenSizePerLayerInput: null,
      decodeStrategy: 'incremental', causalAttention: true, normalizationType: 'rmsnorm',
      rmsNormEps: 1e-5, rmsNormWeightOffset: false, finalNormBiasTensor: null, finalLogitSoftcapping: 30.0,
      logitInputScale: 1, logitOutputScale: 1,
    },
    weights: new Map([['final_norm', finalNormBuf], ['lm_head', lmHeadWeight]]),
    gpuContext: { device },
    executionPlanState: {
      primaryPlan: { activationDtype: 'f32', finitenessGuardEnabled: false, defaultDisableCommandBatching: false },
    },
    resolvedRuntimeSession: {
      runtime: { session: { intermediatePrecision: 'f32', usePreparedDecodeWorkspace } },
    },
    runtimeConfig: {
      shared: { debug: { profiler: { enabled: false }, probes: null } },
      inference: {
        compute: { activationDtype: 'f32' },
        largeWeights: { enabled: false },
        session: {
          usePostFfnNextInputRMSNormPairFusion: false,
          prefillChunkLayers: 4,
          prefillTokenChunkSize: null,
          usePreparedDecodeWorkspace,
          kvcache: { maxSeqLen: 16 },
        },
      },
    },
  });

  const tok1Input = Float32Array.from({ length: HIDDEN }, (_, i) => Math.sin((i + 1) * 0.31) * 0.5);
  const tok2Input = Float32Array.from({ length: HIDDEN }, (_, i) => Math.cos((i + 3) * 0.27) * 0.6);
  const signal = new AbortController().signal;

  for (const [label, layerRange] of [['even_2L', [0, 1]], ['odd_3L', [0, 2]]]) {
    for (const hasLmHead of [false, true]) {
      currentPartition = { layerRange, hasEmbedding: false, hasLmHead };
      const poolBefore = getBufferPool().getStats().resources.active.bytes;
      const directStart = trackedDirect.length;

      const ordinary = createPartitionAttempt(makeOwner(false), 16);
      const prepared = createPartitionAttempt(makeOwner(true), 16);
      let hitsTok1 = 0;
      let hitsTok2 = 0;
      try {
        const readResult = async (res) => {
          if (hasLmHead) {
            try { return new Float32Array(await readBuffer(res.logits.logitsBuffer, VOCAB * 4)); }
            finally { releaseBuffer(res.logits.logitsBuffer); }
          }
          return new Float32Array(res.activationBytes);
        };

        for (const [stepIdx, input] of [[1, tok1Input], [2, tok2Input]]) {
          ordinary.state.currentSeqLen = stepIdx;
          prepared.state.currentSeqLen = stepIdx;
          const ordOut = await readResult(await executePartitionLayers(ordinary.state, { numTokens: 1, activationBytes: input }, signal));
          const prepOut = await readResult(await executePartitionLayers(prepared.state, { numTokens: 1, activationBytes: input }, signal));
          assert.equal(prepOut.length, ordOut.length);
          const ordBits = new Uint32Array(ordOut.buffer, ordOut.byteOffset, ordOut.length);
          const prepBits = new Uint32Array(prepOut.buffer, prepOut.byteOffset, prepOut.length);
          for (let i = 0; i < ordBits.length; i++) {
            assert.equal(prepBits[i], ordBits[i], `${label} hasLmHead=${hasLmHead} step=${stepIdx}[${i}] bit mismatch (${prepOut[i]} vs ${ordOut[i]})`);
          }
          const ws = prepared.state.decodeBuffers?.getWorkspace(device);
          assert.ok(ws, `${label} hasLmHead=${hasLmHead}: workspace active`);
          if (stepIdx === 1) hitsTok1 = ws.getStats().hits;
          else hitsTok2 = ws.getStats().hits;
        }
        assert.ok(hitsTok2 > hitsTok1, `${label} hasLmHead=${hasLmHead}: cross-token hits must grow (${hitsTok1} -> ${hitsTok2})`);
      } finally {
        await ordinary.close();
        await prepared.close();
      }

      const caseDirect = trackedDirect.slice(directStart);
      assert.ok(caseDirect.length >= 4, `${label} hasLmHead=${hasLmHead}: direct decode/workspace buffers allocated`);
      assert.ok(caseDirect.every(entry => entry.destroyed), `${label} hasLmHead=${hasLmHead}: every direct decode/workspace buffer destroyed on close`);
      const poolAfter = getBufferPool().getStats().resources.active.bytes;
      assert.equal(poolAfter, poolBefore, `${label} hasLmHead=${hasLmHead}: zero leaked global buffer-pool bytes`);
      summary.push({ case: `${label}_${hasLmHead ? 'logits' : 'carry'}`, hitsTok1, hitsTok2, directBuffersDestroyed: caseDirect.length, bitDiffs: 0 });
    }
  }

  assert.deepEqual(gpuErrors, [], `WebGPU validation errors: ${gpuErrors.join('; ')}`);
  console.log(JSON.stringify({ test: 'partition-decode-workspace-gpu', passed: true, summary }));
} finally {
  hooks.deregister();
  for (const b of ownedWeights) releaseBuffer(b);
  device.createBuffer = origCreateBuffer;
  destroyDevice();
  releaseNodeWebGPU();
}
