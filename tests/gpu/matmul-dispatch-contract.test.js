import assert from 'node:assert/strict';

import {
  calculateMatmulDispatch,
} from '../../src/gpu/kernels/matmul-dispatch.js';

import {
  getMatmulBindingSizes,
  getMatmulConfig,
  validateMatmulDimensions,
  requiresF32Input,
} from '../../src/gpu/kernels/matmul-selection.js';

import { TILE_SIZES } from '../../src/gpu/kernels/constants.js';
import { KERNEL_CONFIGS } from '../../src/config/kernel-registry-contract.js';

// A WideTile column specialization must change both the shader workgroup and
// the dispatch grid, including partial tiles; otherwise output columns vanish.
for (const variant of ['q4_fused_widetile', 'q4_fused_widetile_f16',
  'q4_fused_widetile_f16a', 'q4_fused_widetile_residual', 'q4_fused_rmsnorm_widetile']) {
  const original = getMatmulConfig(variant, null);
  const specialized = getMatmulConfig(variant, { TILE_M: 8, TILE_N: 128 });
  const dispatch = calculateMatmulDispatch(variant, true, false, false, 19, 517, specialized);
  assert.deepEqual(specialized.workgroupSize, [128, 1, 1]);
  assert.deepEqual(dispatch.workgroups, [5, 3, 1]);
  assert.equal(getMatmulConfig(variant, null), original, 'specialization must preserve registry identity');
  assert.equal(original.variantMetadata.colsPerWg, 256, 'specialization must not mutate the shared variant');
}

// Renaming a variant or changing legacy routing flags cannot change geometry.
for (const [variant, config] of Object.entries(KERNEL_CONFIGS.matmul)) {
  const original = calculateMatmulDispatch(variant, false, false, false, 19, 517, config);
  assert.deepEqual(calculateMatmulDispatch('renamed', true, true, true, 19, 517, config, true), original);
  const missing = { ...config, variantMetadata: { ...config.variantMetadata } };
  delete missing.variantMetadata.dispatchGeometry;
  assert.throws(() => calculateMatmulDispatch(variant, false, false, false, 19, 517, missing), /dispatchGeometry/);
}

// Paired reductions cover one output per group, including second-axis overflow.
for (const variant of ['paired_f32', 'paired_f16', 'paired_q4k']) {
  const config = KERNEL_CONFIGS.matmul[variant];
  for (const [M, N] of [[1, 1], [19, 517], [2, 65535], [65535, 65535]]) {
    const width = Math.min(M * N, 65535);
    assert.deepEqual(calculateMatmulDispatch(variant, false, false, false, M, N, config).workgroups,
      [width, Math.ceil(M * N / width), 1]);
  }
  assert.throws(() => calculateMatmulDispatch(variant, false, false, false, 65536, 65536, config), /workgroup limits/);
}

// === validateMatmulDimensions: positive dimensions ===
{
  assert.doesNotThrow(() => validateMatmulDimensions('test', 1, 2048, 1024));
  assert.doesNotThrow(() => validateMatmulDimensions('test', 128, 4096, 512));
}

// === validateMatmulDimensions: rejects non-positive ===
{
  assert.throws(
    () => validateMatmulDimensions('test', 0, 2048, 1024),
    /Dimensions must be positive/
  );
  assert.throws(
    () => validateMatmulDimensions('test', 1, -1, 1024),
    /Dimensions must be positive/
  );
  assert.throws(
    () => validateMatmulDimensions('test', 1, 2048, 0),
    /Dimensions must be positive/
  );
}

// === getMatmulBindingSizes: BF16 weights remain two-byte storage ===
{
  const M = 2;
  const N = 3;
  const K = 4;
  const A = { size: M * K * 4 };
  const B = { size: N * K * 2 };
  assert.deepEqual(
    getMatmulBindingSizes('bf16', A, B, M, N, K, 'f32', 'bf16', true, 0, 0),
    { aBindingSize: M * K * 4, bBindingSize: N * K * 2 }
  );
}

// === validateMatmulDimensions: rejects non-finite ===
{
  assert.throws(
    () => validateMatmulDimensions('test', NaN, 2048, 1024),
    /Invalid dimensions/
  );
  assert.throws(
    () => validateMatmulDimensions('test', 1, Infinity, 1024),
    /Invalid dimensions/
  );
}

// === requiresF32Input: f16 variants accept f16 ===
{
  assert.equal(requiresF32Input('f16'), false);
  assert.equal(requiresF32Input('f16_vec4'), false);
  assert.equal(requiresF32Input('f16_tiled'), false);
  assert.equal(requiresF32Input('gemv_f16a'), false);
  assert.equal(requiresF32Input('q4_fused_f16a'), false);
  assert.equal(requiresF32Input('q4_fused_multicol_f16a'), false);
  assert.equal(requiresF32Input('q4_fused_multicol_f16a_f32acc'), false);
}

// === requiresF32Input: f32 variants require f32 ===
{
  assert.equal(requiresF32Input('f32'), true);
  assert.equal(requiresF32Input('f32_tiled'), true);
  assert.equal(requiresF32Input('gemv'), true);
  assert.equal(requiresF32Input('q4_fused'), true);
  assert.equal(requiresF32Input('gemv_subgroup'), true);
}

// === calculateMatmulDispatch: GEMV variant (M=1 decode) ===
// GEMV dispatches one workgroup per output column.
{
  const M = 1;
  const N = 2048;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column' },
  };

  const result = calculateMatmulDispatch('gemv', false, true, M, N, config);
  assert.deepEqual(result.workgroups, [N, 1, 1]);
}

// === calculateMatmulDispatch: GEMV subgroup variant requires colsPerWg ===
{
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'linear-column-block' },
  };

  assert.throws(
    () => calculateMatmulDispatch('gemv_subgroup', false, true, 1, 2048, config),
    /missing positive variantMetadata.colsPerWg/
  );
}

// === calculateMatmulDispatch: GEMV subgroup with colsPerWg ===
{
  const M = 1;
  const N = 4096;
  const colsPerWg = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'linear-column-block', colsPerWg },
  };

  const result = calculateMatmulDispatch('gemv_subgroup', false, true, M, N, config);
  const expectedX = Math.ceil(N / colsPerWg);
  assert.deepEqual(result.workgroups, [expectedX, 1, 1]);
  assert.equal(result.uniformWorkgroupsX, expectedX);
}

// === calculateMatmulDispatch: GEMV subgroup f16a variant ===
{
  const M = 1;
  const N = 2048;
  const colsPerWg = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'linear-column-block', colsPerWg },
  };

  const result = calculateMatmulDispatch('gemv_subgroup_f16a', false, true, M, N, config);
  const expectedX = Math.ceil(N / colsPerWg);
  assert.deepEqual(result.workgroups, [expectedX, 1, 1]);
}

// === calculateMatmulDispatch: q4_fused variant (1 col per workgroup) ===
{
  const M = 1;
  const N = 1024;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column' },
  };

  const result = calculateMatmulDispatch('q4_fused', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [N, 1, 1]);
}

// === calculateMatmulDispatch: q4_fused_multicol requires colsPerWg ===
{
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-block' },
  };

  assert.throws(
    () => calculateMatmulDispatch('q4_fused_multicol', true, false, 1, 2048, config),
    /missing positive variantMetadata.colsPerWg/
  );
}

// === calculateMatmulDispatch: q4_fused_multicol with colsPerWg ===
{
  const M = 1;
  const N = 4096;
  const colsPerWg = 8;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-block', colsPerWg },
  };

  const result = calculateMatmulDispatch('q4_fused_multicol', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(N / colsPerWg), 1, 1]);
}

// === calculateMatmulDispatch: q4_fused_multicol_f16 with colsPerWg ===
{
  const M = 1;
  const N = 2048;
  const colsPerWg = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-block', colsPerWg },
  };

  const result = calculateMatmulDispatch('q4_fused_multicol_f16', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(N / colsPerWg), 1, 1]);
}

// === calculateMatmulDispatch: q4_fused_multicol_f16a with colsPerWg ===
{
  const M = 1;
  const N = 2048;
  const colsPerWg = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-block', colsPerWg },
  };

  const result = calculateMatmulDispatch('q4_fused_multicol_f16a', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(N / colsPerWg), 1, 1]);
}

// === getMatmulConfig: q4_fused_gemv / q4_fused_multicol(_f16a/_f32acc) constant override validation ===
for (const variant of [
  'q4_fused_gemv',
  'q4_fused_multicol',
  'q4_fused_multicol_f16a',
  'q4_fused_multicol_f16a_f32acc',
]) {
  const valid64x4 = getMatmulConfig(variant, { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 4 });
  assert.deepEqual(valid64x4.workgroupSize, [256, 1, 1]);
  assert.equal(valid64x4.variantMetadata.colsPerWg, 64);

  const valid16x16 = getMatmulConfig(variant, { COLS_PER_WG: 16, THREADS_PER_COL_GEMV: 16 });
  assert.equal(valid16x16.variantMetadata.colsPerWg, 16);

  const valid256x1 = getMatmulConfig(variant, { COLS_PER_WG: 256, THREADS_PER_COL_GEMV: 1 });
  assert.equal(valid256x1.variantMetadata.colsPerWg, 256);

  const validCustomWg = getMatmulConfig(variant, { WORKGROUP_SIZE: 128, COLS_PER_WG: 16, THREADS_PER_COL_GEMV: 8 });
  assert.deepEqual(validCustomWg.workgroupSize, [128, 1, 1]);
  assert.equal(validCustomWg.variantMetadata.colsPerWg, 16);

  // Mismatched product against default WORKGROUP_SIZE=256 or default THREADS_PER_COL_GEMV=8
  assert.throws(
    () => getMatmulConfig(variant, { COLS_PER_WG: 64 }),
    /COLS_PER_WG \* THREADS_PER_COL_GEMV === WORKGROUP_SIZE/
  );
  assert.throws(
    () => getMatmulConfig(variant, { COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 8 }),
    /COLS_PER_WG \* THREADS_PER_COL_GEMV === WORKGROUP_SIZE/
  );
  assert.throws(
    () => getMatmulConfig(variant, { WORKGROUP_SIZE: 512, COLS_PER_WG: 64, THREADS_PER_COL_GEMV: 8 }),
    /WORKGROUP_SIZE <= 256/
  );
  assert.throws(
    () => getMatmulConfig(variant, { COLS_PER_WG: 0, THREADS_PER_COL_GEMV: 8 }),
    /positive integer/
  );
  assert.throws(
    () => getMatmulConfig(variant, { COLS_PER_WG: 32, THREADS_PER_COL_GEMV: 2.5 }),
    /positive integer/
  );
}

// === calculateMatmulDispatch: q4_fused_batched requires tileM ===
{
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-row-tile' },
  };

  assert.throws(
    () => calculateMatmulDispatch('q4_fused_batched', true, false, 8, 2048, config),
    /missing positive variantMetadata.tileM/
  );
}

// === calculateMatmulDispatch: q4_fused_batched with tileM ===
{
  const M = 16;
  const N = 2048;
  const tileM = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-row-tile', tileM },
  };

  const result = calculateMatmulDispatch('q4_fused_batched', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [N, Math.ceil(M / tileM), 1]);
}

// === calculateMatmulDispatch: q4_fused_batched_f16a with tileM ===
{
  const M = 8;
  const N = 1024;
  const tileM = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column-row-tile', tileM },
  };

  const result = calculateMatmulDispatch('q4_fused_batched_f16a', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [N, Math.ceil(M / tileM), 1]);
}

// === calculateMatmulDispatch: q4_fused_batched_multicol_shared uses both tiles ===
{
  const M = 182;
  const N = 6912;
  const tileM = 4;
  const colsPerWg = 8;
  const config = {
    workgroupSize: [32, 4, 1],
    variantMetadata: { dispatchGeometry: 'row-column-tile', tileM, colsPerWg },
  };

  const result = calculateMatmulDispatch('q4_fused_batched_multicol_shared', true, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(N / colsPerWg), Math.ceil(M / tileM), 1]);

  // Valid overrides update dispatch grid and pass validation
  const tileM2 = getMatmulConfig('q4_fused_batched_multicol_shared', { TILE_M: 2 });
  assert.equal(tileM2.variantMetadata.tileM, 2);
  const dispatchTileM2 = calculateMatmulDispatch('q4_fused_batched_multicol_shared', true, false, false, 7, 33, tileM2);
  assert.deepEqual(dispatchTileM2.workgroups, [Math.ceil(33 / 8), Math.ceil(7 / 2), 1]);

  const custom4x1 = getMatmulConfig('q4_fused_batched_multicol_shared', {
    TILE_M: 1,
    COLS_PER_WG: 4,
    THREADS_PER_COL: 1,
    WORKGROUP_X: 4,
  });
  assert.equal(custom4x1.variantMetadata.tileM, 1);
  assert.equal(custom4x1.variantMetadata.colsPerWg, 4);

  const custom2x4x2 = getMatmulConfig('q4_fused_batched_multicol_shared', {
    TILE_M: 2,
    COLS_PER_WG: 4,
    THREADS_PER_COL: 2,
    WORKGROUP_X: 8,
  });
  assert.equal(custom2x4x2.variantMetadata.tileM, 2);
  assert.equal(custom2x4x2.variantMetadata.colsPerWg, 4);

  // Invalid overrides throw before dispatch
  assert.throws(
    () => getMatmulConfig('q4_fused_batched_multicol_shared', { TILE_M: 0 }),
    /TILE_M <= 4/
  );
  assert.throws(
    () => getMatmulConfig('q4_fused_batched_multicol_shared', { TILE_M: 5 }),
    /TILE_M <= 4/
  );
  assert.throws(
    () => getMatmulConfig('q4_fused_batched_multicol_shared', { COLS_PER_WG: 4 }),
    /COLS_PER_WG \* THREADS_PER_COL === WORKGROUP_X/
  );
  assert.throws(
    () => getMatmulConfig('q4_fused_batched_multicol_shared', { WORKGROUP_X: 64, COLS_PER_WG: 8, THREADS_PER_COL: 8 }),
    /WORKGROUP_X <= 32/
  );
  assert.throws(
    () => getMatmulConfig('q4_fused_batched_multicol_shared', { COLS_PER_WG: 9, THREADS_PER_COL: 1, WORKGROUP_X: 9 }),
    /COLS_PER_WG <= 8/
  );
  assert.throws(
    () => getMatmulConfig('q4_fused_batched_multicol_shared', { THREADS_PER_COL: 0 }),
    /THREADS_PER_COL <= 4/
  );
}

// === calculateMatmulDispatch: f16_tiled prefill variant ===
{
  const M = 128;
  const N = 4096;
  const tileM = 64;
  const tileN = 64;
  const config = {
    workgroupSize: [16, 16, 1],
    variantMetadata: { dispatchGeometry: 'matrix-tile', tileM, tileN },
  };

  const result = calculateMatmulDispatch('f16_tiled', false, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(M / tileM), Math.ceil(N / tileN), 1]);
}

// === calculateMatmulDispatch: f16w_f32a_tiled prefill variant ===
{
  const M = 64;
  const N = 2048;
  const tileM = 64;
  const tileN = 64;
  const config = {
    workgroupSize: [16, 16, 1],
    variantMetadata: { dispatchGeometry: 'matrix-tile', tileM, tileN },
  };

  const result = calculateMatmulDispatch('f16w_f32a_tiled', false, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(M / tileM), Math.ceil(N / tileN), 1]);
}

// === calculateMatmulDispatch: f32_tiled prefill variant (non-square matrix-tile X=M, Y=N) ===
{
  const cfg = getMatmulConfig('f32_tiled', null);
  assert.deepEqual(cfg.workgroupSize, [16, 16, 1]);
  assert.equal(cfg.outputDtype, 'f32');
  assert.equal(cfg.weightDtype, 'f32');
  assert.equal(cfg.variantMetadata.tileM, 64);
  assert.equal(cfg.variantMetadata.tileN, 64);
  assert.equal(cfg.variantMetadata.dispatchGeometry, 'matrix-tile');
  const result = calculateMatmulDispatch('f32_tiled', false, false, false, 65, 1985, cfg);
  assert.deepEqual(result.workgroups, [2, 32, 1]);
}

// === calculateMatmulDispatch: standard f32 matmul ===
{
  const M = 4;
  const N = 2048;
  const wgX = 16;
  const wgY = 16;
  const config = {
    workgroupSize: [wgX, wgY, 1],
    variantMetadata: { dispatchGeometry: 'matrix-workgroup', colsPerThread: 1 },
  };

  const result = calculateMatmulDispatch('f32', false, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(M / wgX), Math.ceil(N / wgY), 1]);
}

// === calculateMatmulDispatch: f16 matmul ===
{
  const M = 1;
  const N = 4096;
  const wgX = 16;
  const wgY = 16;
  const config = {
    workgroupSize: [wgX, wgY, 1],
    variantMetadata: { dispatchGeometry: 'matrix-workgroup', colsPerThread: 1 },
  };

  const result = calculateMatmulDispatch('f16', false, false, M, N, config);
  assert.deepEqual(result.workgroups, [Math.ceil(M / wgX), Math.ceil(N / wgY), 1]);
}

// === Output shape contracts: M=1 decode produces [1, N] tensor ===
// This verifies the semantic that GEMV (M=1) always produces a [1, N] shape output.
// The dispatch workgroups for GEMV must cover all N columns.
{
  const M = 1;
  const N = 2048;

  // GEMV variant
  const gemvConfig = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'column' },
  };
  const gemvResult = calculateMatmulDispatch('gemv', false, true, M, N, gemvConfig);
  assert.equal(gemvResult.workgroups[0], N, 'GEMV dispatch X must cover all N columns');
  assert.equal(gemvResult.workgroups[1], 1);
  assert.equal(gemvResult.workgroups[2], 1);
}

// === Output shape contracts: prefill M>1 produces [M, N] tensor ===
// Tiled matmul must dispatch enough workgroups to cover the M x N output.
{
  const M = 64;
  const N = 4096;
  const tileM = 64;
  const tileN = 64;
  const config = {
    workgroupSize: [16, 16, 1],
    variantMetadata: { dispatchGeometry: 'matrix-tile', tileM, tileN },
  };

  const result = calculateMatmulDispatch('f16_tiled', false, false, M, N, config);
  // Every tile must be covered
  assert.ok(result.workgroups[0] * tileM >= M, 'tiled dispatch must cover all M rows');
  assert.ok(result.workgroups[1] * tileN >= N, 'tiled dispatch must cover all N columns');
}

// === GEMV subgroup dispatch: large N wraps to 2D ===
{
  const M = 1;
  const N = 65535 * 4 + 100;
  const colsPerWg = 4;
  const config = {
    workgroupSize: [256, 1, 1],
    variantMetadata: { dispatchGeometry: 'linear-column-block', colsPerWg },
  };

  const result = calculateMatmulDispatch('gemv_subgroup', false, true, M, N, config);
  const totalWg = Math.ceil(N / colsPerWg);
  assert.ok(result.workgroups[0] <= 65535, 'X must not exceed MAX_WORKGROUPS');
  assert.ok(
    result.workgroups[0] * result.workgroups[1] >= totalWg,
    '2D dispatch must cover all workgroups'
  );
}

// === Activation dtype routing: f32a vs f16a variant naming ===
// Variants ending in _f16a support f16 activations; all others require f32.
{
  // f16a variants
  const f16aVariants = [
    'gemv_f16a',
    'gemv_subgroup_f16a',
    'q4_fused_f16a',
    'q4_fused_multicol_f16a',
    'q4_fused_batched_f16a',
  ];
  for (const v of f16aVariants) {
    assert.equal(requiresF32Input(v), false, `${v} should accept f16 input`);
  }

  // f32a variants (no _f16a suffix)
  const f32aVariants = [
    'gemv',
    'gemv_subgroup',
    'q4_fused',
    'q4_fused_multicol',
    'q4_fused_batched',
    'q4_fused_batched_multicol_shared',
    'f32',
  ];
  for (const v of f32aVariants) {
    assert.equal(requiresF32Input(v), true, `${v} should require f32 input`);
  }
}

// === Q4K block size constant consistency ===
{
  assert.equal(TILE_SIZES.Q4K_SUPER_BLOCK_SIZE, 256);
}

console.log('matmul-dispatch-contract.test: ok');

// W8A8 integer stage flattens all output elements in global invocation X.
for (const variant of ['w8a8_portable', 'w8a8_packed']) {
  for (const [M, N] of [[19, 517], [1, 1024], [128, 2048]]) {
    assert.deepEqual(calculateMatmulDispatch(variant, false, false, M, N, KERNEL_CONFIGS.matmul[variant]).workgroups,
      [Math.ceil(M * N / 64), 1, 1]);
  }
}

// Cooperative reduction assigns a complete independent row to each Y group.
{
  const variant = 'w8a8_packed_cooperative', config = KERNEL_CONFIGS.matmul[variant];
  for (const [M, N] of [[3, 17], [1, 1024], [128, 640]]) {
    const { workgroups } = calculateMatmulDispatch(variant, false, false, M, N, config);
    const columns = config.workgroupSize[0] / config.wgslOverrides.LANES_PER_OUTPUT;
    assert.equal(workgroups[1], M);
    assert(workgroups[0] * columns >= N);
    assert((workgroups[0] - 1) * columns < N);
  }
  assert.throws(() => calculateMatmulDispatch(variant, false, false, 65536, 1, config), /limits/);
}

// Wide F16-accumulation vocabulary heads must cover columns beyond X's limit
// without changing the independent row-tile axis.
for (const [M, N] of [[1, 248320], [5, 65539], [7, 17]]) {
  const variant = 'q4_fused_batched_f16acc_f16a', config = getMatmulConfig(variant, null);
  const plan = calculateMatmulDispatch(variant, true, false, false, M, N, config);
  const [x, y, z] = plan.workgroups;
  assert([x, y, z].every(n => n > 0 && n <= 65535));
  assert.equal(y, Math.ceil(M / config.variantMetadata.tileM));
  assert.equal(plan.uniformWorkgroupsX, x);
  const covered = new Set();
  for (let plane = 0; plane < z; plane++) for (let column = 0; column < x; column++) {
    const n = column + plane * plan.uniformWorkgroupsX;
    if (n < N) { assert(!covered.has(n)); covered.add(n); }
  }
  assert.equal(covered.size, N);
  assert(covered.has(N - 1));
}
