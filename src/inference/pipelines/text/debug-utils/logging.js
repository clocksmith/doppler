

import { log } from '../../../../debug/index.js';
import {
  isEnabled,
  formatTag,
  getDecodeStep,
  getMaxAbsThreshold,
} from './config.js';

// ============================================================================
// Logging Functions
// ============================================================================


/** @type {typeof import('./logging.js').logLayer} */
export function logLayer(layerIdx, phase, isPrefill, info) {
  if (!isEnabled('layer', layerIdx)) return;

  const tag = formatTag('layer', layerIdx);
  const decodeStep = getDecodeStep();
  const mode = isPrefill ? 'prefill' : `decode:${decodeStep}`;

  let msg = `${tag} ${phase} ${mode}`;
  if (info.numTokens !== undefined) msg += ` n=${info.numTokens}`;
  if (info.maxAbs !== undefined) msg += ` maxAbs=${info.maxAbs.toFixed(2)}`;
  if (info.sample?.length) msg += ` sample=[${info.sample.map(v => v.toFixed(3)).join(',')}]`;

  // Warn on explosion
  const maxAbsThreshold = getMaxAbsThreshold();
  if (info.maxAbs !== undefined && maxAbsThreshold !== undefined && info.maxAbs > maxAbsThreshold) {
    msg += ` △ EXPLOSION`;
  }

  log.debug('Debug', msg);
}


/** @type {typeof import('./logging.js').logAttn} */
export function logAttn(layerIdx, isPrefill, info) {
  if (!isEnabled('attn', layerIdx)) return;

  const tag = formatTag('attn', layerIdx);
  const decodeStep = getDecodeStep();
  const mode = isPrefill ? 'prefill' : `decode:${decodeStep}`;

  let msg = `${tag} ${mode} n=${info.numTokens} kvLen=${info.kvLen}`;
  if (info.startPos !== undefined) msg += ` startPos=${info.startPos}`;
  if (info.maxAbsQ !== undefined) msg += ` Q=${info.maxAbsQ.toFixed(1)}`;
  if (info.maxAbsK !== undefined) msg += ` K=${info.maxAbsK.toFixed(1)}`;
  if (info.maxAbsV !== undefined) msg += ` V=${info.maxAbsV.toFixed(1)}`;
  if (info.maxAbsOut !== undefined) msg += ` out=${info.maxAbsOut.toFixed(1)}`;

  log.debug('Debug', msg);
}


/** @type {typeof import('./logging.js').logFFN} */
export function logFFN(layerIdx, info) {
  if (!isEnabled('ffn', layerIdx)) return;

  const tag = formatTag('ffn', layerIdx);
  let msg = tag;
  if (info.maxAbsGate !== undefined) msg += ` gate=${info.maxAbsGate.toFixed(1)}`;
  if (info.maxAbsUp !== undefined) msg += ` up=${info.maxAbsUp.toFixed(1)}`;
  if (info.maxAbsOut !== undefined) msg += ` out=${info.maxAbsOut.toFixed(1)}`;

  log.debug('Debug', msg);
}

