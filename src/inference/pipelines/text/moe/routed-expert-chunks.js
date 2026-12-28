import { routedPrefillWaits } from '../expert-loading-stats.js';
import { isRoutedExpertTraceActive, readRoutedExpertSelection } from '../../../../loader/experts/routed-expert-trace.js';
import { getRuntimeConfig } from '../../../../config/runtime.js';
import { acquireBuffer, readBufferSlice, releaseBuffer } from '../../../../memory/buffer-pool.js';
import { getDevice } from '../../../../gpu/device.js';
import { createTensor } from '../../../../gpu/tensor.js';
import { runRouteRemap, runRouteScatter } from '../../../../gpu/kernels/moe-route.js';
import { runQwenRouteExperts, recordQwenRouteExperts } from './qwen-route-executor.js';

/** @param {import('../../../../loader/experts/routed-expert-cache.js').RoutedExpertWeights} weights
 * @param {GPUBuffer} indices @param {number} numTokens @param {number} topK
 * @param {number[]} ids @param {boolean} allowPrefill @param {string | undefined} phase
 * @param {import('../../../../gpu/command-recorder.js').CommandRecorder | null} recorder */
async function remapCompactIndices(weights, indices, numTokens, topK, ids, allowPrefill, phase, recorder) {
  if (!weights.sourceExpertToSlot) return null;
  const sourceNumExperts = weights.sourceNumExperts;
  if (!((phase === 'decode' && numTokens === 1) || (allowPrefill && phase === 'prefill'))
    || !Number.isSafeInteger(sourceNumExperts) || !sourceNumExperts
    || ids.some(id => id >= sourceNumExperts)) {
    throw new Error('Compact expert slots require valid source IDs and an admitted decode or tiered-prefill chunk.');
  }
  return runRouteRemap(indices, weights.sourceExpertToSlot, numTokens * topK,
    sourceNumExperts, weights.numExperts, recorder);
}

// Partition a readback window's unique routed experts into ceil(U / capacity)
// disjoint expert waves so every expert is loaded at most once per window.
/** @type {typeof import('./routed-expert-chunks.js').planRoutedExpertWaves} */
export function planRoutedExpertWaves(rawIndices, numTokens, topK, capacity) {
  const numRoutes = numTokens * topK;
  if (capacity === undefined) {
    return [{ ids: [...new Set(rawIndices.subarray(0, numRoutes))], routes: null, experts: null }];
  }
  /** @type {number[]} */
  const unique = [];
  /** @type {Map<number, number>} */
  const waveOf = new Map();
  for (let r = 0; r < numRoutes; r++) {
    const id = rawIndices[r];
    if (!waveOf.has(id)) {
      waveOf.set(id, Math.floor(unique.length / capacity));
      unique.push(id);
    }
  }
  if (unique.length <= capacity) {
    return [{ ids: unique, routes: null, experts: null }];
  }
  const numWaves = Math.ceil(unique.length / capacity);
  /** @type {Array<{ ids: number[], routes: number[], experts: number[] }>} */
  const waves = Array.from({ length: numWaves }, (_, w) => ({
    ids: unique.slice(w * capacity, (w + 1) * capacity),
    routes: [],
    experts: [],
  }));
  for (let r = 0; r < numRoutes; r++) {
    const id = rawIndices[r];
    const wave = waves[/** @type {number} */ (waveOf.get(id))];
    wave.routes.push(r);
    wave.experts.push(id);
  }
  return waves;
}

// Actual GPU selections, not predictions. Read back one full routeChunkTokens
// window per GPU->CPU sync, partition unique routed experts into disjoint waves
// within capacity (loading each expert at most once per window), and overlap
// the next window's readback with execution.
/** @type {typeof import('./routed-expert-chunks.js').executeRoutedExpertChunks} */
export async function executeRoutedExpertChunks(options, loader, policy, signal, recorder = null) {
  if (options.activationDtype !== 'f32') {
    throw new Error('Routed expert loading requires an F32 route executor.');
  }
  if (options.groupedPrefill && (options.phase !== 'prefill' || options.sharedSlot || recorder)) {
    throw new Error('Grouped routed experts require immediate prefill without shared-slot execution.');
  }
  // Shared slots keep their layer-owned shared bank. Only the routed banks and
  // expert IDs are compacted. Multi-token auxiliary gate/residual slicing is
  // deliberately excluded; this path hands over the complete single token.
  if (options.sharedSlot && (options.phase !== 'decode' || options.numTokens !== 1 || options.sharedSlot.residual)) {
    throw new Error('Paged shared slots require single-token decode without an outer residual.');
  }
  if (recorder && (options.phase !== 'decode' || options.numTokens !== 1)) {
    throw new Error('Recorded routed experts require single-token decode.');
  }
  const { numTokens, topK, hiddenSize, indicesBuffer, weightsBuffer, inputTensor, layerIdx } = options;
  if (typeof layerIdx !== 'number' || !Number.isSafeInteger(layerIdx)) throw new Error('Routed expert loading requires an explicit layer.');
  const device = getDevice();
  if (!device) throw new Error('Routed expert loading requires the owning GPU device.');
  const tiered = policy.storageMode === 'tiered-compact';
  signal?.throwIfAborted();
  const resident = tiered ? loader.getResidentRoutedExpertWeights?.(layerIdx) : null;
  if (resident) {
    if (resident.sourceExpertToSlot) throw new Error('Resident routed experts require a complete direct-index bank.');
    if (isRoutedExpertTraceActive(loader)) for (let start = 0; start < numTokens; start += policy.routeChunkTokens) {
      const count = Math.min(policy.routeChunkTokens, numTokens - start);
      await readRoutedExpertSelection(loader, { layer: layerIdx, phase: options.phase ?? 'unspecified',
        tokenOffset: start, numTokens: count, topK, source: 'resident' },
      () => readBufferSlice(indicesBuffer, start * topK * 4, count * topK * 4, recorder), false);
      signal?.throwIfAborted();
    }

    return recorder ? recordQwenRouteExperts(recorder, { ...options, weights: resident })
      : runQwenRouteExperts({ ...options, weights: resident });
  }
  const capacity = tiered || (policy.storageMode === 'compact-decode' && options.phase === 'decode')
    ? loader.getRoutedExpertCapacity?.(layerIdx, options.phase) : undefined;
  if (tiered && capacity === undefined) throw new Error('Tiered routed experts require an explicit admitted capacity.');
  if (capacity !== undefined && (!Number.isSafeInteger(capacity) || capacity < topK)) {
    throw new Error('Routed expert capacity cannot fit one complete top-K selection.');
  }
  const readChunkTokens = policy.routeChunkTokens;
  const profile = getRuntimeConfig().shared.debug.profiler.enabled;
  const waits = profile && options.phase === 'prefill' ? routedPrefillWaits(loader) : null;
  /** @param {number} start */
  const selections = async start => {
    signal?.throwIfAborted();
    const count = Math.min(readChunkTokens, numTokens - start);
    const started = profile ? performance.now() : 0;
    // Append the selection copy to routing's encoder and submit that prefix once.
    // Mapping still settles all earlier bank consumers before cache reuse. The
    // outer owner keeps temporaries until its final submission.
    const data = isRoutedExpertTraceActive(loader) ? await readRoutedExpertSelection(loader, { layer: layerIdx, phase: options.phase ?? 'unspecified',
      tokenOffset: start, numTokens: count, topK, source: 'paging' },
    () => readBufferSlice(indicesBuffer, start * topK * 4, count * topK * 4, recorder), true)
      : await readBufferSlice(indicesBuffer, start * topK * 4, count * topK * 4, recorder);
    if (!data) throw new Error('Routed paging requires selection readback.');
    if (profile) loader.recordRoutedReadback?.(options.phase, performance.now() - started, count * topK * 4);
    signal?.throwIfAborted();
    return { start, count, waves: planRoutedExpertWaves(new Uint32Array(data), count, topK, capacity) };
  };
  let waitStart = waits ? performance.now() : 0;
  /** @type {{ start: number, count: number, waves: ReturnType<typeof planRoutedExpertWaves> } | null} */
  let currentWindow = await selections(0);
  if (waits) waits.selectionAwaitMs += performance.now() - waitStart;
  if (numTokens <= readChunkTokens && currentWindow.waves.length === 1) {
    const ids = currentWindow.waves[0].ids;
    if (waits) waitStart = performance.now();
    const weights = await loader.prepareRoutedExperts(layerIdx, ids, signal, options.phase);
    if (waits) waits.preparationAwaitMs += performance.now() - waitStart;
    signal?.throwIfAborted();
    if (!weights.sourceExpertToSlot) return recorder
      ? recordQwenRouteExperts(recorder, { ...options, weights })
      : runQwenRouteExperts({ ...options, weights });
    const remapped = await remapCompactIndices(weights, indicesBuffer, numTokens, topK, ids, tiered, options.phase, recorder);
    if (!remapped) throw new Error('Compact expert remap was not produced.');
    if (recorder) {
      recorder.trackTemporaryBuffer(remapped);
      return recordQwenRouteExperts(recorder, { ...options, weights, indicesBuffer: remapped });
    }
    let submitted = false;
    try {
      const result = await runQwenRouteExperts({ ...options, weights, indicesBuffer: remapped });
      submitted = true;
      return result;
    } finally {
      try { if (!submitted) await device.queue.onSubmittedWorkDone(); }
      finally { releaseBuffer(remapped); }
    }
  }
  const output = acquireBuffer(numTokens * hiddenSize * 4, undefined, 'routed_prefill_output');
  const rowBytes = hiddenSize * 4;
  let completed = false;
  let failure;
  try {
    for (let readStart = 0; readStart < numTokens; readStart += readChunkTokens) {
      signal?.throwIfAborted();
      const readCount = Math.min(readChunkTokens, numTokens - readStart);
      const next = readStart + readCount < numTokens ? selections(readStart + readCount) : null;
      // A rejection is observed immediately even if weight preparation fails.
      next?.catch(() => undefined);
      const activeWindow = /** @type {NonNullable<typeof currentWindow>} */ (currentWindow);
      try {
        if (activeWindow.waves.length === 1) {
          const selectedIds = activeWindow.waves[0].ids;
          const preparing = loader.prepareRoutedExperts(layerIdx, selectedIds, signal, options.phase);
          preparing.catch(() => undefined);
          /** @type {GPUBuffer | null} */
          let input = null, indices = null, routes = null, remapped = null;
          let chunkOutput = null;
          let chunkComplete = false;
          let chunkFailure;
          try {
            input = acquireBuffer(readCount * rowBytes, undefined, 'routed_chunk_input');
            indices = acquireBuffer(readCount * topK * 4, undefined, 'routed_chunk_indices');
            routes = acquireBuffer(readCount * topK * 4, undefined, 'routed_chunk_weights');
            const copy = device.createCommandEncoder({ label: 'routed_chunk_inputs' });
            copy.copyBufferToBuffer(inputTensor.buffer, readStart * rowBytes, input, 0, readCount * rowBytes);
            copy.copyBufferToBuffer(indicesBuffer, readStart * topK * 4, indices, 0, readCount * topK * 4);
            copy.copyBufferToBuffer(weightsBuffer, readStart * topK * 4, routes, 0, readCount * topK * 4);
            device.queue.submit([copy.finish()]);
            // Measure the caller's outstanding wait, after scheduling the parallel selection and input copies.
            if (waits) waitStart = performance.now();
            const weights = await preparing;
            if (waits) {
              const now = performance.now();
              waits.preparationAwaitMs += now - waitStart;
              waitStart = now;
            }
            currentWindow = next ? await next : null;
            if (waits && next) waits.selectionAwaitMs += performance.now() - waitStart;
            signal?.throwIfAborted();
            remapped = await remapCompactIndices(weights, indices, readCount, topK, selectedIds, tiered, options.phase, null);
            chunkOutput = await runQwenRouteExperts({ ...options, numTokens: readCount, weights,
              inputTensor: createTensor(input, 'f32', [readCount, hiddenSize], 'routed_chunk'),
              indicesBuffer: remapped ?? indices, weightsBuffer: routes });
            const combine = device.createCommandEncoder({ label: 'routed_chunk_output' });
            combine.copyBufferToBuffer(chunkOutput.buffer, 0, output, readStart * rowBytes, readCount * rowBytes);
            device.queue.submit([combine.finish()]);
            chunkComplete = true;
          } catch (error) {
            chunkFailure = error;
            throw error;
          } finally {
            await Promise.allSettled([preparing, next]);
            const cleanup = [];
            if (!chunkComplete) {
              try { await device.queue.onSubmittedWorkDone(); } catch (error) { cleanup.push(error); }
            }
            for (const buffer of [chunkOutput?.buffer, remapped, input, indices, routes]) {
              if (buffer) { try { releaseBuffer(buffer); } catch (error) { cleanup.push(error); } }
            }
            if (cleanup.length) throw new AggregateError([chunkFailure, ...cleanup].filter(Boolean), 'Routed chunk cleanup failed.');
          }
        } else {
          // Expert-grouped wave execution: load each unique expert once per
          // readChunkTokens window, compute only the routes hitting that wave's
          // experts with topK=1 and unit weights, scatter unweighted route
          // outputs into downAll[route], then run the exact scatter_add_routes.
          const waves = activeWindow.waves;
          const directOutput = readStart === 0 && readCount === numTokens;
          const maxWaveRoutes = Math.max(...waves.map(wave => /** @type {number[]} */ (wave.routes).length));
          /** @type {GPUBuffer | null} */
          let downAll = null, onesWeights = null, slicedWeights = null;
          let windowOut = null;
          let windowComplete = false;
          let windowFailure;
          try {
            downAll = acquireBuffer(readCount * topK * rowBytes, undefined, 'routed_wave_down_all');
            onesWeights = acquireBuffer(maxWaveRoutes * 4, undefined, 'routed_wave_unit_weights');
            device.queue.writeBuffer(onesWeights, 0, new Float32Array(maxWaveRoutes).fill(1.0));
            if (!directOutput) {
              slicedWeights = acquireBuffer(readCount * topK * 4, undefined, 'routed_wave_route_weights');
              const copyWeights = device.createCommandEncoder({ label: 'routed_wave_route_weights' });
              copyWeights.copyBufferToBuffer(weightsBuffer, readStart * topK * 4, slicedWeights, 0, readCount * topK * 4);
              device.queue.submit([copyWeights.finish()]);
            }
            for (let waveIndex = 0; waveIndex < waves.length; waveIndex++) {
              signal?.throwIfAborted();
              const wave = waves[waveIndex];
              const waveRoutes = /** @type {number[]} */ (wave.routes);
              const waveExperts = /** @type {number[]} */ (wave.experts);
              const waveCount = waveRoutes.length;
              const isLastWave = waveIndex === waves.length - 1;
              const preparing = loader.prepareRoutedExperts(layerIdx, wave.ids, signal, options.phase);
              preparing.catch(() => undefined);
              /** @type {GPUBuffer | null} */
              let waveInput = null, waveIndices = null, waveRemapped = null;
              let waveOutput = null;
              let waveComplete = false;
              let waveFailure;
              try {
                waveInput = acquireBuffer(waveCount * rowBytes, undefined, 'routed_wave_input');
                waveIndices = acquireBuffer(waveCount * 4, undefined, 'routed_wave_indices');
                device.queue.writeBuffer(waveIndices, 0, new Uint32Array(waveExperts));
                const gather = device.createCommandEncoder({ label: 'routed_wave_gather' });
                for (let r = 0; r < waveCount; r++) {
                  const srcToken = readStart + Math.floor(waveRoutes[r] / topK);
                  gather.copyBufferToBuffer(inputTensor.buffer, srcToken * rowBytes, waveInput, r * rowBytes, rowBytes);
                }
                device.queue.submit([gather.finish()]);
                if (waits) waitStart = performance.now();
                const weights = await preparing;
                if (waits) {
                  const now = performance.now();
                  waits.preparationAwaitMs += now - waitStart;
                  waitStart = now;
                }
                if (isLastWave) {
                  currentWindow = next ? await next : null;
                  if (waits && next) waits.selectionAwaitMs += performance.now() - waitStart;
                }
                signal?.throwIfAborted();
                waveRemapped = await remapCompactIndices(weights, waveIndices, waveCount, 1, wave.ids, tiered, options.phase, null);
                waveOutput = await runQwenRouteExperts({ ...options, numTokens: waveCount, topK: 1, weights,
                  inputTensor: createTensor(waveInput, 'f32', [waveCount, hiddenSize], 'routed_wave_input'),
                  indicesBuffer: waveRemapped ?? waveIndices, weightsBuffer: onesWeights });
                const scatterCopy = device.createCommandEncoder({ label: 'routed_wave_scatter' });
                for (let r = 0; r < waveCount; r++) {
                  scatterCopy.copyBufferToBuffer(waveOutput.buffer, r * rowBytes, downAll, waveRoutes[r] * rowBytes, rowBytes);
                }
                device.queue.submit([scatterCopy.finish()]);
                waveComplete = true;
              } catch (error) {
                waveFailure = error;
                throw error;
              } finally {
                await Promise.allSettled([preparing, isLastWave ? next : null]);
                const cleanup = [];
                if (!waveComplete) {
                  try { await device.queue.onSubmittedWorkDone(); } catch (error) { cleanup.push(error); }
                }
                for (const buffer of [waveOutput?.buffer, waveRemapped, waveInput, waveIndices]) {
                  if (buffer) { try { releaseBuffer(buffer); } catch (error) { cleanup.push(error); } }
                }
                if (cleanup.length) throw new AggregateError([waveFailure, ...cleanup].filter(Boolean), 'Routed wave cleanup failed.');
              }
            }
            windowOut = await runRouteScatter(
              createTensor(downAll, 'f32', [readCount * topK, hiddenSize], 'routed_wave_down'),
              slicedWeights ?? weightsBuffer,
              { numTokens: readCount, hiddenSize, topK, outputBuffer: directOutput ? output : null }
            );
            if (!directOutput) {
              const combine = device.createCommandEncoder({ label: 'routed_wave_window_output' });
              combine.copyBufferToBuffer(windowOut.buffer, 0, output, readStart * rowBytes, readCount * rowBytes);
              device.queue.submit([combine.finish()]);
            }
            windowComplete = true;
          } catch (error) {
            windowFailure = error;
            throw error;
          } finally {
            const cleanup = [];
            if (!windowComplete) {
              try { await device.queue.onSubmittedWorkDone(); } catch (error) { cleanup.push(error); }
            }
            const windowBuffers = [!directOutput ? windowOut?.buffer : null, downAll, onesWeights, slicedWeights];
            for (const buffer of windowBuffers) {
              if (buffer) { try { releaseBuffer(buffer); } catch (error) { cleanup.push(error); } }
            }
            if (cleanup.length) throw new AggregateError([windowFailure, ...cleanup].filter(Boolean), 'Routed wave window cleanup failed.');
          }
        }
      } finally {
        if (next) await Promise.allSettled([next]);
      }
    }
    completed = true;
    return createTensor(output, 'f32', [numTokens, hiddenSize], 'routed_prefill_output');
  } catch (error) {
    failure = error;
    throw error;
  } finally {
    if (!completed) {
      const cleanup = [];
      try { await device.queue.onSubmittedWorkDone(); } catch (error) { cleanup.push(error); }
      try { releaseBuffer(output); } catch (error) { cleanup.push(error); }
      if (cleanup.length) throw new AggregateError([failure, ...cleanup].filter(Boolean), 'Routed output cleanup failed.');
    }
  }
}
