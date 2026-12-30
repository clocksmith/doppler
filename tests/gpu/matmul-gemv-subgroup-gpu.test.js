import assert from 'node:assert/strict';
import {
  EXECUTION_V1_SCHEMA_ID,
  expandExecutionV1,
} from '../../src/config/schema/index.js';
import { compileExecutionV1 } from '../../src/inference/pipelines/text/execution/execution-v1.js';

// Previous matmul_gemv_subgroup.wgsl digests (pre-cooperative refactor) to verify
// existing execution-v1 manifests remain schema- and compilation-compatible.
const PREVIOUS_DIGESTS = Object.freeze({
  main: 'sha256:4580bf1b828a185612ccec3d59669430826a7bc4d7dadd92716b3ba98d277d0d',
  main_multicol: 'sha256:e41f94574d5ac54dd2710036da5d5acc643a483b79b2d74b86825efdaaa7438f',
  main_vec4: 'sha256:2ea9aea659367210fbf61d922c0d4ee17cdac68ffb506b3bc5516e498071e011',
});

function assertOldManifestDigestCompatibility() {
  const manifestInference = {
    schema: EXECUTION_V1_SCHEMA_ID,
    session: {
      compute: {
        defaults: {
          activationDtype: 'f32',
          mathDtype: 'f16',
          accumDtype: 'f32',
          outputDtype: 'f32',
        },
      },
      kvcache: { kvDtype: 'f16' },
    },
    execution: {
      kernels: {
        gemv_vec4: {
          kernel: 'matmul_gemv_subgroup.wgsl',
          entry: 'main_vec4',
          digest: PREVIOUS_DIGESTS.main_vec4,
        },
        gemv_multicol: {
          kernel: 'matmul_gemv_subgroup.wgsl',
          entry: 'main_multicol',
          digest: PREVIOUS_DIGESTS.main_multicol,
          constants: {
            MULTICOL_COLS_PER_WG: 8,
            MULTICOL_THREADS_PER_COL: 32,
          },
        },
      },
      preLayer: [],
      decode: [
        ['q_proj', 'gemv_vec4', 'layer.{L}.self_attn.q_proj'],
      ],
      prefill: [],
      postLayer: [
        ['lm_head', 'gemv_multicol', 'lm_head'],
      ],
    },
  };

  const expanded = expandExecutionV1(manifestInference.execution);
  assert.equal(expanded.length, 2);
  assert.equal(expanded[0].digest, PREVIOUS_DIGESTS.main_vec4);
  assert.equal(expanded[1].digest, PREVIOUS_DIGESTS.main_multicol);

  const compiled = compileExecutionV1({
    manifestInference,
    modelId: 'old-digest-compat-check',
    numLayers: 1,
    headDim: 64,
    capabilities: {
      hasSubgroups: true,
      hasSubgroupsF16: true,
      hasF16: true,
      hasTimestampQuery: false,
      maxBufferSize: 1024 * 1024 * 1024,
      maxWorkgroupSize: 256,
      maxWorkgroupStorageSize: 16384,
      adapterInfo: {
        vendor: 'test',
        architecture: 'test',
        device: 'test',
        description: 'old-digest-compat',
      },
    },
  });
  assert.ok(compiled.resolvedSteps.all.length >= 2);
  const compiledByOp = new Map(compiled.resolvedSteps.all.map((step) => [step.op, step]));
  assert.equal(compiledByOp.get('q_proj')?.kernelRef?.digest, PREVIOUS_DIGESTS.main_vec4);
  assert.equal(compiledByOp.get('lm_head')?.kernelRef?.digest, PREVIOUS_DIGESTS.main_multicol);
}

assertOldManifestDigestCompatibility();

const { probeNodeGPU } = await import('../helpers/gpu-probe.js');
const probe = await probeNodeGPU({ installFileFetchShim: true });
if (!probe.ready) {
  console.log(`matmul-gemv-subgroup-gpu.test: skipped (${probe.reason})`);
  process.exit(0);
}

const { getDevice, getKernelCapabilities, destroyDevice } = await import('../../src/gpu/device.js');
const caps = getKernelCapabilities();
if (!caps?.hasF16 || !caps?.hasSubgroups) {
  console.log(
    `matmul-gemv-subgroup-gpu.test: skipped (hasF16=${Boolean(caps?.hasF16)}, hasSubgroups=${Boolean(caps?.hasSubgroups)})`
  );
  destroyDevice();
  process.exit(0);
}

const { acquireBuffer, releaseBuffer, uploadData, readBuffer } = await import('../../src/memory/buffer-pool.js');
const { createTensor } = await import('../../src/gpu/tensor.js');
const { createWeightBuffer } = await import('../../src/gpu/weight-buffer.js');
const { createCommandRecorder } = await import('../../src/gpu/command-recorder.js');
const { f32ToF16Array, f16ToF32Array } = await import('../../src/inference/kv-cache/types.js');
const { getKernelConfig } = await import('../../src/gpu/kernels/kernel-configs.js');
const { getMatmulPipeline, createMatmulUniformBuffer } = await import('../../src/gpu/kernels/matmul-dispatch.js');
const { runMatmul, recordMatmul } = await import('../../src/gpu/kernels/matmul.js');
const { observeKernelDispatches } = await import('../helpers/kernel-dispatch-observer.js');
const { releaseUniformBuffer } = await import('../../src/gpu/uniform-cache.js');

const device = getDevice();
const errors = [];
device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));

const TAIL_CANARY = -12345.0;
const TAIL_LEN = 16;

function makeInputs(K) {
  const arr = new Float32Array(K);
  for (let k = 0; k < K; k++) {
    arr[k] = Math.sin((k + 1) * 0.13) * 0.35 + Math.cos((k + 1) * 0.07) * 0.15;
  }
  return arr;
}

function makeF16Weights(N, K) {
  const total = N * K;
  const raw = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    raw[i] = Math.cos((i + 1) * 0.05) * 0.25 - Math.sin((i + 1) * 0.11) * 0.125;
  }
  const f16Bits = f32ToF16Array(raw);
  const decoded = f16ToF32Array(f16Bits);
  return { f16Bits, decoded };
}

function referenceGemvF64(aF32, bDecodedF32, N, K, transposeB, alpha) {
  const out = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    let sum = 0.0;
    if (transposeB) {
      const row = n * K;
      for (let k = 0; k < K; k++) {
        sum += aF32[k] * bDecodedF32[row + k];
      }
    } else {
      for (let k = 0; k < K; k++) {
        sum += aF32[k] * bDecodedF32[k * N + n];
      }
    }
    out[n] = sum * alpha;
  }
  return out;
}

function uploadBytes(owned, typedArray) {
  const byteLength = Math.max(16, Math.ceil(typedArray.byteLength / 4) * 4);
  const padded = new Uint8Array(byteLength);
  if (typedArray.byteLength > 0) {
    padded.set(new Uint8Array(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength));
  }
  const buffer = acquireBuffer(byteLength);
  uploadData(buffer, padded);
  owned.push(buffer);
  return buffer;
}

async function runDirectCase({
  variant,
  constants,
  colsPerWg,
  N,
  K,
  transposeB,
  alpha,
  force2DWorkgroupsX = null,
}) {
  const owned = [];
  let uniformBuffer = null;
  try {
    const aF32 = makeInputs(K);
    const { f16Bits, decoded } = makeF16Weights(N, K);
    const expected = referenceGemvF64(aF32, decoded, N, K, transposeB, alpha);

    // When K === 0, poison dummy A/B buffers with NaN so any OOB read is caught immediately.
    const aUpload = K === 0 ? new Float32Array(4).fill(Number.NaN) : aF32;
    const bUpload = K === 0 ? new Uint16Array(8).fill(0x7e00) : f16Bits;
    const aBuf = uploadBytes(owned, aUpload);
    const bBuf = uploadBytes(owned, bUpload);

    const outInit = new Float32Array(N + TAIL_LEN);
    outInit.fill(Number.NaN, 0, N);
    outInit.fill(TAIL_CANARY, N, N + TAIL_LEN);
    const cBuf = uploadBytes(owned, outInit);

    const totalWg = Math.ceil(N / colsPerWg);
    const wgX = force2DWorkgroupsX != null ? force2DWorkgroupsX : totalWg;
    const wgY = Math.ceil(totalWg / wgX);
    if (force2DWorkgroupsX != null) {
      assert.ok(wgY > 1, `Expected 2D dispatch with wgY > 1 for N=${N}, colsPerWg=${colsPerWg}, wgX=${wgX}`);
    }

    const config = getKernelConfig('matmul', variant);
    const pipeline = await getMatmulPipeline(variant, constants);
    uniformBuffer = createMatmulUniformBuffer(
      `test_${variant}`,
      config,
      1,
      N,
      K,
      alpha,
      false,
      transposeB,
      wgX,
      null,
      device
    );

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: aBuf } },
        { binding: 2, resource: { buffer: bBuf } },
        { binding: 3, resource: { buffer: cBuf } },
      ],
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(wgX, wgY, 1);
    pass.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    const actual = new Float32Array(await readBuffer(cBuf, (N + TAIL_LEN) * 4));
    let maxAbs = 0;
    for (let n = 0; n < N; n++) {
      assert.ok(
        Number.isFinite(actual[n]),
        `Non-finite output at col ${n}/${N} for ${variant} constants=${JSON.stringify(constants)} K=${K} transposeB=${transposeB}`
      );
      const delta = Math.abs(actual[n] - expected[n]);
      maxAbs = Math.max(maxAbs, delta);
      const tol = 1e-4 + 1e-4 * Math.abs(expected[n]);
      assert.ok(
        delta <= tol,
        `Parity mismatch at col ${n}/${N} for ${variant} constants=${JSON.stringify(constants)} K=${K} transposeB=${transposeB} wg=(${wgX},${wgY}): actual=${actual[n]} expected=${expected[n]} delta=${delta}`
      );
    }
    for (let t = 0; t < TAIL_LEN; t++) {
      assert.equal(
        actual[N + t],
        TAIL_CANARY,
        `Tail canary overwritten at +${t} for ${variant} N=${N} K=${K}`
      );
    }
    return maxAbs;
  } finally {
    if (uniformBuffer) releaseUniformBuffer(uniformBuffer);
    for (const buf of owned) releaseBuffer(buf);
  }
}

async function runWrapperChecks() {
  const layouts = [
    {
      variant: 'gemv_subgroup_multicol',
      entry: 'main_multicol',
      constants: { WORKGROUP_SIZE: 256, MULTICOL_COLS_PER_WG: 64, MULTICOL_THREADS_PER_COL: 4 },
    },
    {
      variant: 'gemv_subgroup_multicol',
      entry: 'main_multicol',
      constants: { WORKGROUP_SIZE: 256, MULTICOL_COLS_PER_WG: 32, MULTICOL_THREADS_PER_COL: 8 },
    },
    {
      variant: 'gemv_subgroup_multicol',
      entry: 'main_multicol',
      constants: { WORKGROUP_SIZE: 256, MULTICOL_COLS_PER_WG: 8, MULTICOL_THREADS_PER_COL: 32 },
    },
    {
      variant: 'gemv_subgroup_vec4',
      entry: 'main_vec4',
      constants: { WORKGROUP_SIZE: 256 },
    },
  ];

  const N = 65;
  const alpha = 0.37;

  for (const layout of layouts) {
    const K = layout.variant === 'gemv_subgroup_vec4' ? 256 : 257;
    const aF32 = makeInputs(K);
    const { f16Bits, decoded } = makeF16Weights(N, K);
    for (const transposeB of [true, false]) {
      const expected = referenceGemvF64(aF32, decoded, N, K, transposeB, alpha);
      const owned = [];
      try {
        const A = createTensor(uploadBytes(owned, aF32), 'f32', [1, K]);
        const B = createWeightBuffer(
          uploadBytes(owned, f16Bits),
          'f16',
          transposeB ? 'row' : 'column',
          transposeB ? [N, K] : [K, N]
        );
        const step = {
          op: 'q_proj',
          kernel: 'matmul_gemv_subgroup.wgsl',
          entry: layout.entry,
          constants: layout.constants,
        };
        const kernelPath = {
          activationDtype: 'f32',
          decode: { steps: [step] },
          prefill: { steps: [step] },
        };

        for (const recorded of [false, true]) {
          const outInit = new Float32Array(N + TAIL_LEN);
          outInit.fill(Number.NaN, 0, N);
          outInit.fill(TAIL_CANARY, N, N + TAIL_LEN);
          const outputBuffer = uploadBytes(owned, outInit);
          const options = {
            role: 'q_proj',
            outputDtype: 'f32',
            transposeB,
            alpha,
            kernelPath,
            outputBuffer,
          };
          const observation = await observeKernelDispatches(async () => {
            const recorder = recorded ? createCommandRecorder('gemv-subgroup-wrapper') : null;
            try {
              const out = recorder
                ? await recordMatmul(recorder, A, B, 1, N, K, options)
                : await runMatmul(A, B, 1, N, K, options);
              if (recorder) await recorder.submitAndWait();
              return out;
            } finally {
              await recorder?.abort();
            }
          });
          assert.equal(observation.dispatches.length, 1);
          assert.equal(observation.dispatches[0].pipeline?.shaderFile, 'matmul_gemv_subgroup.wgsl');
          assert.equal(observation.dispatches[0].pipeline?.entryPoint, layout.entry);

          const actual = new Float32Array(await readBuffer(outputBuffer, (N + TAIL_LEN) * 4));
          for (let n = 0; n < N; n++) {
            assert.ok(Number.isFinite(actual[n]), `Wrapper non-finite at ${n}`);
            const delta = Math.abs(actual[n] - expected[n]);
            assert.ok(
              delta <= 1e-4 + 1e-4 * Math.abs(expected[n]),
              `Wrapper parity mismatch ${layout.entry} transposeB=${transposeB} recorded=${recorded} col=${n}: ${actual[n]} vs ${expected[n]}`
            );
          }
          for (let t = 0; t < TAIL_LEN; t++) {
            assert.equal(actual[N + t], TAIL_CANARY, 'Wrapper tail canary overwritten');
          }
        }
      } finally {
        await device.queue.onSubmittedWorkDone();
        for (const buf of owned) releaseBuffer(buf);
      }
    }
  }
}

try {
  let totalCases = 0;
  let globalMaxAbs = 0;
  const record = (maxAbs) => {
    totalCases += 1;
    globalMaxAbs = Math.max(globalMaxAbs, maxAbs);
  };

  const multicolLayouts = [
    { name: '64x4', colsPerWg: 64, constants: { WORKGROUP_SIZE: 256, MULTICOL_COLS_PER_WG: 64, MULTICOL_THREADS_PER_COL: 4 } },
    { name: '32x8', colsPerWg: 32, constants: { WORKGROUP_SIZE: 256, MULTICOL_COLS_PER_WG: 32, MULTICOL_THREADS_PER_COL: 8 } },
    { name: '8x32', colsPerWg: 8, constants: { WORKGROUP_SIZE: 256, MULTICOL_COLS_PER_WG: 8, MULTICOL_THREADS_PER_COL: 32 } },
    { name: 'wg64_cols8', colsPerWg: 8, constants: { WORKGROUP_SIZE: 64, MULTICOL_COLS_PER_WG: 8, MULTICOL_THREADS_PER_COL: 8 } },
    { name: 'wg128_cols32', colsPerWg: 32, constants: { WORKGROUP_SIZE: 128, MULTICOL_COLS_PER_WG: 32, MULTICOL_THREADS_PER_COL: 4 } },
  ];

  // 1. K edge cases (including K=0 and K % 4 != 0 tail fix) across all main_multicol layouts & main_vec4.
  const kEdges = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 257, 1536, 1538, 1539];
  for (const K of kEdges) {
    for (const transposeB of [true, false]) {
      for (const layout of multicolLayouts) {
        record(await runDirectCase({
          variant: 'gemv_subgroup_multicol',
          constants: layout.constants,
          colsPerWg: layout.colsPerWg,
          N: 65,
          K,
          transposeB,
          alpha: 0.37,
        }));
      }
      record(await runDirectCase({
        variant: 'gemv_subgroup_vec4',
        constants: { WORKGROUP_SIZE: 256 },
        colsPerWg: 4,
        N: 33,
        K,
        transposeB,
        alpha: 0.37,
      }));
    }
  }

  // 2. N edge cases (including 1..259, checking ALL N outputs) across main_multicol layouts & main_vec4.
  const nEdges = [1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 259];
  for (const N of nEdges) {
    for (const transposeB of [true, false]) {
      for (const layout of multicolLayouts) {
        record(await runDirectCase({
          variant: 'gemv_subgroup_multicol',
          constants: layout.constants,
          colsPerWg: layout.colsPerWg,
          N,
          K: 257,
          transposeB,
          alpha: 0.37,
        }));
      }
      record(await runDirectCase({
        variant: 'gemv_subgroup_vec4',
        constants: { WORKGROUP_SIZE: 256 },
        colsPerWg: 4,
        N,
        K: 257,
        transposeB,
        alpha: 0.37,
      }));
    }
  }

  // 3. Explicit 2D dispatch (wg_id.y > 0 via workgroups_x = 2, wg_y > 1).
  for (const transposeB of [true, false]) {
    for (const layout of multicolLayouts.slice(0, 3)) {
      record(await runDirectCase({
        variant: 'gemv_subgroup_multicol',
        constants: layout.constants,
        colsPerWg: layout.colsPerWg,
        N: 259,
        K: 257,
        transposeB,
        alpha: 0.37,
        force2DWorkgroupsX: 2,
      }));
    }
    record(await runDirectCase({
      variant: 'gemv_subgroup_vec4',
      constants: { WORKGROUP_SIZE: 256 },
      colsPerWg: 4,
      N: 33,
      K: 257,
      transposeB,
      alpha: 0.37,
      force2DWorkgroupsX: 2,
    }));
  }

  // 4. Explicit FORCE_SHARED_REDUCE = true fallback path across all 3 pinned
  //    main_multicol layouts (64x4, 32x8, 8x32) and main_vec4 (plus wg64/wg128),
  //    both transpose_b = 1 and 0, comparing ALL N outputs vs FP64 reference.
  for (const transposeB of [true, false]) {
    for (const [N, K] of [[1, 1], [7, 15], [65, 257], [259, 1539]]) {
      for (const layout of multicolLayouts) {
        record(await runDirectCase({
          variant: 'gemv_subgroup_multicol',
          constants: { ...layout.constants, FORCE_SHARED_REDUCE: true },
          colsPerWg: layout.colsPerWg,
          N,
          K,
          transposeB,
          alpha: 0.37,
        }));
      }
      for (const wgSize of [64, 128, 256]) {
        record(await runDirectCase({
          variant: 'gemv_subgroup_vec4',
          constants: { WORKGROUP_SIZE: wgSize, FORCE_SHARED_REDUCE: true },
          colsPerWg: 4,
          N,
          K,
          transposeB,
          alpha: 0.37,
        }));
      }
    }
  }

  // 5. High-level runMatmul / recordMatmul wrapper integration checks.
  await runWrapperChecks();

  assert.deepEqual(errors, []);
  console.log(JSON.stringify({
    passed: true,
    test: 'matmul-gemv-subgroup-gpu',
    totalDirectCases: totalCases,
    maxAbsError: globalMaxAbs,
    oldManifestCompat: true,
    errors,
  }));
} finally {
  destroyDevice();
}
