import { validateExpertPreparationConfig } from "../../config/schema/runtime/loading.schema.js";
import { supportsResidentExpertPreparation } from './expert-loader.js';
import { getDevice } from '../../gpu/device.js';

/** @type {import('./expert-preparation.js').createExpertPreparation} */
export function createExpertPreparation(loader, policy) {
  const { mode, interleaveWithLayers } = validateExpertPreparationConfig(policy);
  const format = loader.manifest?.moeConfig?.expertFormat;
  if (mode === 'eager-resident' && !supportsResidentExpertPreparation(format)) {
    throw new Error(`Eager resident expert preparation is unsupported for expertFormat=${String(format)}. `
      + 'Use on-demand loading for per-expert or layer-paged formats.');
  }
  const numExperts = loader.manifest?.moeConfig?.numExperts;
  if (typeof numExperts !== 'number' || !Number.isSafeInteger(numExperts) || numExperts < 1) {
    throw new Error('Expert preparation requires manifest.moeConfig.numExperts to be a positive integer.');
  }
  /** @type {import('./expert-preparation.js').ExpertPreparationReceipt} */
  const receipt = {
    mode,
    status: mode === 'on-demand' ? 'deferred' : 'pending',
    layerCount: null,
    preparedBanks: 0,
    expertsPerBank: numExperts,
  };
  if (!loader.loadTiming) throw new Error('Expert preparation requires an active loader timing receipt.');
  loader.loadTiming.expertPreparation = receipt;

  /** @type {ReturnType<typeof getDevice>} */
  let activeDevice = null;

  /** @param {number} layer
   * @param {Pick<import('../loader-types.js').LoadOptions, 'signal' | 'onProgress'>} options */
  const prepareBank = async (layer, { signal, onProgress }) => {
    signal?.throwIfAborted();
    // Await the materialization owner; cancellation never races cleanup against it.
    const weights = await loader.loadExpert(layer, 0);
    if (weights.numExperts !== numExperts) {
      throw new Error(`Prepared expert bank at layer ${layer} disagrees with manifest.moeConfig.numExperts.`);
    }
    signal?.throwIfAborted();
    loader._assertResidentBudget(`expert bank ${layer}`);
    receipt.preparedBanks++;
    const total = receipt.layerCount ?? 1;
    const progress = interleaveWithLayers
      ? 0.80 + 0.05 * (receipt.preparedBanks - 0.5) / total
      : 0.90 + 0.09 * receipt.preparedBanks / total;
    onProgress?.({
      stage: 'experts',
      progress,
      layer: receipt.preparedBanks,
      total,
      message: `Prepared expert bank for layer ${layer}`,
    });
  };

  /** @param {unknown} error
   * @param {AbortSignal | undefined} signal
   * @param {boolean} [alreadySettled] */
  const settleOnError = async (error, signal, alreadySettled = false) => {
    if (receipt.status !== 'running') return error;
    receipt.status = signal?.aborted ? 'cancelled' : 'failed';
    if (alreadySettled) return error;
    const device = activeDevice ?? getDevice();
    // Submitted uploads remain owned until the queue settles, including aborts.
    try { await device?.queue.onSubmittedWorkDone(); }
    catch (settlement) {
      return new AggregateError([error, settlement], 'Expert preparation and queue settlement failed.', { cause: error });
    }
    return error;
  };

  return {
    interleaveWithLayers,
    begin(layerRange, { signal }) {
      signal?.throwIfAborted();
      receipt.layerCount = layerRange[1] - layerRange[0] + 1;
      if (mode === 'on-demand') return;
      receipt.status = 'running';
      activeDevice = getDevice();
    },
    async prepareLayer(layer, { signal, onProgress }) {
      if (mode === 'on-demand') return;
      try {
        await prepareBank(layer, { signal, onProgress });
      } catch (error) {
        throw await settleOnError(error, signal);
      }
    },
    async finish({ signal }) {
      if (mode === 'on-demand') return;
      let queueSettled = false;
      try {
        const device = activeDevice ?? getDevice();
        await device?.queue.onSubmittedWorkDone();
        queueSettled = true;
        signal?.throwIfAborted();
        receipt.status = 'complete';
      } catch (error) {
        throw await settleOnError(error, signal, queueSettled);
      }
    },
    async abort(error, { signal }) {
      return settleOnError(error, signal);
    },
    async prepareAll(layerRange, { signal, onProgress }) {
      signal?.throwIfAborted();
      receipt.layerCount = layerRange[1] - layerRange[0] + 1;
      if (mode === 'on-demand') return;
      receipt.status = 'running';
      activeDevice = getDevice();
      let queueSettled = false;
      try {
        for (let layer = layerRange[0]; layer <= layerRange[1]; layer++) {
          await prepareBank(layer, { signal, onProgress });
        }
        await activeDevice?.queue.onSubmittedWorkDone();
        queueSettled = true;
        signal?.throwIfAborted();
        receipt.status = 'complete';
      } catch (error) {
        throw await settleOnError(error, signal, queueSettled);
      }
    },
  };
}
