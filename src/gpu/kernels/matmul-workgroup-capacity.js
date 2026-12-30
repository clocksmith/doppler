import { getDeviceLimits } from '../device.js';

// Capacity is checked against the current device even for a cached program plan.
/** @type {import('./matmul-workgroup-capacity.js').validateMatmulWorkgroupCapacity} */
export function validateMatmulWorkgroupCapacity(config) {
  if (config.variantMetadata?.workgroupConstants === undefined) return;
  const bytesPerInvocation = config.variantMetadata.workgroupStorageBytesPerInvocation;
  if (typeof bytesPerInvocation !== 'number' || !Number.isSafeInteger(bytesPerInvocation) || bytesPerInvocation < 0
    || typeof config.sharedMemory !== 'number' || !Number.isSafeInteger(config.sharedMemory) || config.sharedMemory < 0) {
    throw new Error(`Matmul kernel "${config.variant}" requires resolved nonnegative static and per-invocation workgroup storage bytes.`);
  }
  const invocations = config.workgroupSize.reduce((product, value) => product * value, 1);
  const storageBytes = config.sharedMemory + invocations * bytesPerInvocation;
  if (!Number.isSafeInteger(storageBytes)) {
    throw new Error(`Matmul kernel "${config.variant}" workgroup storage byte count is not a safe integer.`);
  }
  const limits = getDeviceLimits();
  if (!limits) return;
  /** @type {Array<[keyof import('../device.js').DeviceLimits, number]>} */
  const requirements = [
    ['maxComputeWorkgroupSizeX', config.workgroupSize[0]],
    ['maxComputeWorkgroupSizeY', config.workgroupSize[1]],
    ['maxComputeWorkgroupSizeZ', config.workgroupSize[2]],
    ['maxComputeInvocationsPerWorkgroup', invocations],
    ['maxComputeWorkgroupStorageSize', storageBytes],
  ];
  for (const [name, required] of requirements) {
    const limit = limits[name];
    const minimum = name === 'maxComputeWorkgroupStorageSize' ? 0 : 1;
    if (!Number.isSafeInteger(limit) || limit < minimum) {
      throw new Error(`Matmul kernel "${config.variant}" requires a valid device limit ${name}.`);
    }
    if (required > limit) {
      throw new Error(`Matmul kernel "${config.variant}" requires ${required} ${name}, exceeding device limit ${limit}.`);
    }
  }
}

/** @type {import('./matmul-workgroup-capacity.js').validateQ4KMatmulConstants} */
export function validateQ4KMatmulConstants(config, workgroupSize, variantMetadata, constants) {
  if (config.variant === 'q4_fused_batched_multicol_shared') {
    const effectiveWgX = constants?.WORKGROUP_X !== undefined ? constants.WORKGROUP_X : (workgroupSize[0] ?? 32);
    const effectiveTileM = constants?.TILE_M !== undefined ? constants.TILE_M : (variantMetadata?.tileM ?? 4);
    const effectiveCols = constants?.COLS_PER_WG !== undefined ? constants.COLS_PER_WG : (variantMetadata?.colsPerWg ?? 8);
    const effectiveThreads = constants?.THREADS_PER_COL !== undefined ? constants.THREADS_PER_COL : 4;
    if (
      typeof effectiveWgX !== 'number' || !Number.isSafeInteger(effectiveWgX) || effectiveWgX <= 0 || effectiveWgX > 32
      || typeof effectiveTileM !== 'number' || !Number.isSafeInteger(effectiveTileM) || effectiveTileM <= 0 || effectiveTileM > 4
      || typeof effectiveCols !== 'number' || !Number.isSafeInteger(effectiveCols) || effectiveCols <= 0 || effectiveCols > 8
      || typeof effectiveThreads !== 'number' || !Number.isSafeInteger(effectiveThreads) || effectiveThreads <= 0 || effectiveThreads > 4
      || effectiveCols * effectiveThreads !== effectiveWgX
    ) {
      throw new Error(
        `Matmul kernel "${config.variant}" requires positive integers WORKGROUP_X <= 32, TILE_M <= 4, `
        + `COLS_PER_WG <= 8, and THREADS_PER_COL <= 4 with COLS_PER_WG * THREADS_PER_COL === WORKGROUP_X `
        + `(got WORKGROUP_X=${effectiveWgX}, TILE_M=${effectiveTileM}, COLS_PER_WG=${effectiveCols}, THREADS_PER_COL=${effectiveThreads}).`
      );
    }
    return;
  }
  if (
    config.variant !== 'q4_fused_gemv'
    && config.variant !== 'q4_fused_multicol'
    && config.variant !== 'q4_fused_multicol_f16a'
    && config.variant !== 'q4_fused_multicol_f16a_f32acc'
  ) return;
  const effectiveWg = constants?.WORKGROUP_SIZE !== undefined ? constants.WORKGROUP_SIZE : (workgroupSize[0] ?? 256);
  const effectiveCols = constants?.COLS_PER_WG !== undefined ? constants.COLS_PER_WG : (variantMetadata?.colsPerWg ?? 32);
  const effectiveThreads = constants?.THREADS_PER_COL_GEMV !== undefined ? constants.THREADS_PER_COL_GEMV : 8;
  if (
    typeof effectiveWg !== 'number' || !Number.isSafeInteger(effectiveWg) || effectiveWg <= 0 || effectiveWg > 256
    || typeof effectiveCols !== 'number' || !Number.isSafeInteger(effectiveCols) || effectiveCols <= 0
    || typeof effectiveThreads !== 'number' || !Number.isSafeInteger(effectiveThreads) || effectiveThreads <= 0
    || effectiveCols * effectiveThreads !== effectiveWg
  ) {
    throw new Error(
      `Matmul kernel "${config.variant}" requires positive integer WORKGROUP_SIZE <= 256, `
      + `COLS_PER_WG, and THREADS_PER_COL_GEMV with COLS_PER_WG * THREADS_PER_COL_GEMV === WORKGROUP_SIZE `
      + `(got WORKGROUP_SIZE=${effectiveWg}, COLS_PER_WG=${effectiveCols}, THREADS_PER_COL_GEMV=${effectiveThreads}).`
    );
  }
}
