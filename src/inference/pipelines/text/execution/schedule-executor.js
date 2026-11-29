import { getDevice } from '../../../../gpu/device.js';
import { releaseBuffer } from '../../../../memory/buffer-pool.js';
import { compileExecutionSchedule } from '../../../../config/schema/execution/execution-schedule.schema.js';
import {
  processInklingLoopLayer,
  runInklingEmbedNorm,
  runInklingFinalReadout,
  runInklingMessageReadout,
} from '../loop/loop-layer-executor.js';

/** @typedef {import('../../../../gpu/command-recorder.js').CommandRecorder} CommandRecorder */
/** @typedef {import('../config.js').ParsedModelConfig} ParsedModelConfig */

/** @param {CommandRecorder | null | undefined} recorder @param {GPUBuffer | null | undefined} buffer */
function releaseTemp(recorder, buffer) {
  if (!buffer) return;
  if (recorder) {
    recorder.trackTemporaryBuffer(buffer);
  } else {
    releaseBuffer(buffer);
  }
}

/** @type {typeof import('./schedule-executor.js').resolvePipelineExecutionSchedule} */
export function resolvePipelineExecutionSchedule(config) {
  if (config?.executionSchedule) {
    return config.executionSchedule;
  }
  return compileExecutionSchedule(null, {
    numLayers: config.numLayers,
    layerTypes: config.layerTypes ?? null,
    slidingWindow: config.slidingWindow ?? null,
  });
}

// Shared fixed-loop schedule executor used by prefill-execution.js, decode-step.js,
// and decode-mechanics.js. Owns the exact depth-axis scratch lifecycle:
//   embed_norm -> 0..5 (save prelude anchor) -> 6..17 x 3 (with prior-pass messages on
//   passes 2 & 3) -> 18..23 -> final_input readout.
/** @type {typeof import('./schedule-executor.js').executeFixedLoopSchedule} */
export async function executeFixedLoopSchedule(initialHiddenBuffer, numTokens, startPos, context, options = {}) {
  const config = /** @type {ParsedModelConfig} */ (context.config);
  const weights = /** @type {Map<string, unknown>} */ (context.weights);
  const recorder = /** @type {CommandRecorder | null | undefined} */ (context.recorder);
  const schedule = resolvePipelineExecutionSchedule(config);
  if (schedule.kind !== 'fixed-loop') {
    throw new Error(`executeFixedLoopSchedule requires schedule.kind="fixed-loop"; got "${schedule.kind}".`);
  }
  const device = recorder?.device ?? getDevice();
  if (!device) {
    throw new Error('[ScheduleExecutor] Fixed-loop schedule requires a live GPU device.');
  }
  const target = recorder ?? null;
  const hiddenSize = config.hiddenSize;
  const eps = config.rmsNormEps ?? 1e-6;
  const signal = options.signal ?? /** @type {AbortSignal | null | undefined} */ (context.signal) ?? null;

  /** @type {Set<GPUBuffer>} */
  const ownedBuffers = new Set();
  /** @param {GPUBuffer} buf @returns {GPUBuffer} */
  const trackOwned = (buf) => {
    if (buf && buf !== initialHiddenBuffer) {
      ownedBuffers.add(buf);
    }
    return buf;
  };
  /** @param {GPUBuffer | null} keepBuffer */
  const releaseOwnedExcept = (keepBuffer) => {
    for (const buf of ownedBuffers) {
      if (buf !== keepBuffer) {
        releaseTemp(recorder, buf);
      }
    }
    ownedBuffers.clear();
  };

  let hiddenBuffer = initialHiddenBuffer;
  try {
    // 1. Learned embedding norm (Inkling2LoopNormedEmbedding)
    const embedNormWeight = /** @type {GPUBuffer | undefined} */ (weights.get('embed_norm'));
    if (embedNormWeight) {
      hiddenBuffer = trackOwned(await runInklingEmbedNorm(
        target,
        hiddenBuffer,
        embedNormWeight,
        numTokens,
        hiddenSize,
        eps
      ));
    }

    /** @type {GPUBuffer[]} */
    let blockStates = [];
    /** @type {GPUBuffer | null} */
    let preLoopHidden = null;
    /** @type {GPUBuffer[] | null} */
    let preLoopBlockStates = null;
    let numPreLoopBlocks = 0;
    /** @type {GPUBuffer[] | null} */
    let prevBlockStates = null;
    /** @type {GPUBuffer | null} */
    let prevHiddenStates = null;
    const messageInputQuery = /** @type {GPUBuffer | undefined} */ (weights.get('message_input_query'));

    // 2. Walk the compiled 48-step schedule (0..5 -> 6..17 x 3 -> 18..23)
    for (let i = 0; i < schedule.steps.length; i += 1) {
      if (signal?.aborted) {
        const reason = typeof signal.reason === 'string' ? signal.reason : 'Doppler: schedule aborted';
        const err = Object.assign(new Error(reason), {
          name: 'AbortError',
          code: 'ABORT_ERR',
        });
        throw err;
      }

      const step = schedule.steps[i];

      // Restore prelude anchor at the start of passes 2 and 3.
      if (step.anchorAction === 'restore-prelude') {
        if (!preLoopHidden || !preLoopBlockStates) {
          throw new Error(`[ScheduleExecutor] Step ${step.stepId} requested restore-prelude before save-prelude.`);
        }
        // Matches modeling_inkling2_loop.py line 1400:
        // previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        prevBlockStates = blockStates.slice(numPreLoopBlocks + 1);
        prevHiddenStates = hiddenBuffer;
        hiddenBuffer = preLoopHidden;
        blockStates = preLoopBlockStates.slice();
      }

      /** @type {GPUBuffer | null} */
      let messagesBuf = null;
      if (step.readsPriorPass) {
        if (!messageInputQuery) {
          throw new Error('[ScheduleExecutor] Missing message_input_query weight for prior-pass feedback.');
        }
        if (!prevHiddenStates || !prevBlockStates || step.loopLayerIndex === null) {
          throw new Error(`[ScheduleExecutor] Step ${step.stepId} reads prior pass without previous hidden state.`);
        }
        messagesBuf = await runInklingMessageReadout(
          target,
          prevBlockStates,
          prevHiddenStates,
          messageInputQuery,
          step.loopLayerIndex,
          numTokens,
          hiddenSize,
          eps
        );
      }

      const inputHidden = hiddenBuffer;
      let nextHidden;
      try {
        nextHidden = trackOwned(await processInklingLoopLayer(
          step,
          inputHidden,
          blockStates,
          messagesBuf,
          numTokens,
          startPos,
          context
        ));
      } finally {
        if (messagesBuf) {
          releaseTemp(recorder, messagesBuf);
        }
      }

      if (step.isBlockBoundary) {
        blockStates.push(inputHidden);
      }
      hiddenBuffer = nextHidden;

      if (step.anchorAction === 'save-prelude') {
        preLoopHidden = hiddenBuffer;
        preLoopBlockStates = blockStates.slice();
        numPreLoopBlocks = preLoopBlockStates.length;
      }

      if (typeof options.onStepComplete === 'function') {
        await options.onStepComplete(step, hiddenBuffer);
      }
    }

    // 3. Final depth-residual readout (Inkling2LoopTextModel.final_input)
    const finalInputQuery = /** @type {GPUBuffer | undefined} */ (weights.get('final_input_query'));
    let outputHidden = hiddenBuffer;
    if (finalInputQuery) {
      outputHidden = trackOwned(await runInklingFinalReadout(
        target,
        blockStates,
        hiddenBuffer,
        finalInputQuery,
        numTokens,
        hiddenSize,
        eps
      ));
    }

    releaseOwnedExcept(outputHidden);
    return outputHidden;
  } catch (error) {
    releaseOwnedExcept(null);
    throw error;
  }
}

// Shared linear + fixed-loop schedule entrypoint for prefill/decode callers.
/** @template T @type {typeof import('./schedule-executor.js').walkExecutionSchedule<T>} */
export async function walkExecutionSchedule(schedule, options) {
  const {
    onLinearStep,
    runFixedLoop,
  } = options;
  if (schedule.kind === 'fixed-loop') {
    return runFixedLoop(schedule);
  }
  /** @type {T} */
  let result = /** @type {T} */ (undefined);
  for (let i = 0; i < schedule.steps.length; i += 1) {
    result = await onLinearStep(schedule.steps[i]);
  }
  return result;
}
