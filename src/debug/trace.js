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

export const trace = {
  loader(message, data) {
    if (!isTraceEnabled('loader')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'loader', message, data })) return;
    const formatted = formatTraceMessage('loader', message);
    storeTrace('loader', 'Loader', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  kernels(message, data) {
    if (!isTraceEnabled('kernels')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'kernels', message, data })) return;
    const formatted = formatTraceMessage('kernels', message);
    storeTrace('kernels', 'Kernels', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  logits(message, data) {
    if (!isTraceEnabled('logits')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'logits', message, data })) return;
    const formatted = formatTraceMessage('logits', message);
    storeTrace('logits', 'Logits', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  embed(message, data) {
    if (!isTraceEnabled('embed')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'embed', message, data })) return;
    const formatted = formatTraceMessage('embed', message);
    storeTrace('embed', 'Embed', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  attn(layerIdx, message, data) {
    if (!isTraceEnabled('attn', layerIdx)) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'attn', message, data, layerIdx })) return;
    const formatted = formatTraceMessage('attn', message, layerIdx);
    storeTrace('attn', `Attn:L${layerIdx}`, message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  ffn(layerIdx, message, data) {
    if (!isTraceEnabled('ffn', layerIdx)) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'ffn', message, data, layerIdx })) return;
    const formatted = formatTraceMessage('ffn', message, layerIdx);
    storeTrace('ffn', `FFN:L${layerIdx}`, message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  kv(layerIdx, message, data) {
    if (!isTraceEnabled('kv', layerIdx)) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'kv', message, data, layerIdx })) return;
    const formatted = formatTraceMessage('kv', message, layerIdx);
    storeTrace('kv', `KV:L${layerIdx}`, message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  sample(message, data) {
    if (!isTraceEnabled('sample')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'sample', message, data })) return;
    const formatted = formatTraceMessage('sample', message);
    storeTrace('sample', 'Sample', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  buffers(message, data) {
    if (!isTraceEnabled('buffers')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'buffers', message, data })) return;
    const formatted = formatTraceMessage('buffers', message);
    storeTrace('buffers', 'Buffers', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  perf(message, data) {
    if (!isTraceEnabled('perf')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'perf', message, data })) return;
    const formatted = formatTraceMessage('perf', message);
    storeTrace('perf', 'Perf', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },

  energy(message, data) {
    if (!isTraceEnabled('energy')) return;
    if (emitDiagnostic({ level: 'TRACE', category: 'energy', message, data })) return;
    const formatted = formatTraceMessage('energy', message);
    storeTrace('energy', 'Energy', message, data);
    if (data !== undefined) {
      console.log(formatted, data);
    } else {
      console.log(formatted);
    }
  },
};

