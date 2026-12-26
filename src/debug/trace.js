import { emitDiagnostic } from './log.js';
import {
  logHistory,
  getLogHistoryLimit,
  isTraceEnabled,
} from './config.js';

function formatTraceMessage(category, message, layerIdx) {
  const timestamp = performance.now().toFixed(1);
  const layerTag = layerIdx !== undefined ? `L${layerIdx}:` : '';
  return `[${timestamp}ms][TRACE:${category}] ${layerTag}${message}`;
}

function storeTrace(category, module, message, data) {
  logHistory.push({
    time: Date.now(),
    perfTime: performance.now(),
    level: `TRACE:${category}`,
    module,
    message,
    data,
  });

  const maxHistory = getLogHistoryLimit();
  if (logHistory.length > maxHistory) {
    logHistory.shift();
  }
}

function emitTrace(category, module, message, data, layerIdx) {
  if (!isTraceEnabled(category, layerIdx)) return;
  const layer = layerIdx === undefined ? {} : { layerIdx };
  if (emitDiagnostic({ level: 'TRACE', category, message, data, ...layer })) return;
  const formatted = formatTraceMessage(category, message, layerIdx);
  storeTrace(category, module, message, data);
  if (data !== undefined) {
    console.log(formatted, data);
  } else {
    console.log(formatted);
  }
}

export const trace = {
  loader: (message, data) => emitTrace('loader', 'Loader', message, data),
  kernels: (message, data) => emitTrace('kernels', 'Kernels', message, data),
  logits: (message, data) => emitTrace('logits', 'Logits', message, data),
  embed: (message, data) => emitTrace('embed', 'Embed', message, data),
  attn: (layerIdx, message, data) => emitTrace('attn', `Attn:L${layerIdx}`, message, data, layerIdx),
  ffn: (layerIdx, message, data) => emitTrace('ffn', `FFN:L${layerIdx}`, message, data, layerIdx),
  kv: (layerIdx, message, data) => emitTrace('kv', `KV:L${layerIdx}`, message, data, layerIdx),
  sample: (message, data) => emitTrace('sample', 'Sample', message, data),
  buffers: (message, data) => emitTrace('buffers', 'Buffers', message, data),
  perf: (message, data) => emitTrace('perf', 'Perf', message, data),
  energy: (message, data) => emitTrace('energy', 'Energy', message, data),
};
