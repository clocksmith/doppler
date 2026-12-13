// Builds an element. Shared by the views so each does not carry its own copy.
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'on') for (const [event, handler] of Object.entries(value)) node.addEventListener(event, handler);
    else if (key === 'data') Object.assign(node.dataset, value);
    else if (key === 'attrs') for (const [name, text] of Object.entries(value)) node.setAttribute(name, text);
    else if (value !== null && value !== undefined && value !== false) node[key] = value;
  }
  node.append(...children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

export const $ = (id) => document.getElementById(id);
export const percent = (value) => (Number.isFinite(value) ? `${(value * 100).toFixed(value >= 0.1 ? 0 : value >= 0.001 ? 1 : 2)}%` : 'not recorded');
export const ms = (value) => (Number.isFinite(value) ? `${value.toFixed(value < 10 ? 2 : 1)} ms` : 'not measured');
export const seconds = (ms) => (Number.isFinite(ms) ? `${(ms / 1000).toFixed(2)} s` : 'not measured');
export const millis = (ms) => (Number.isFinite(ms) ? `${ms.toFixed(0)} ms` : 'not measured');
export const perSecond = (value) => (Number.isFinite(value) ? `${value.toFixed(1)} tokens/s` : 'not measured');
export const visible = (text) => (text === null ? '(text not recorded)' : text === '' ? '(empty)' : text.replace(/\n/g, '⏎'));
// Fills a <dl> with [term, value] pairs.
export function facts(list, rows) {
  list.replaceChildren(...rows.flatMap(([term, value]) => [h('dt', { textContent: term }), h('dd', { textContent: value })]));
  return list;
}
export const where = (run) => [[run.environment.adapter?.vendor, run.environment.adapter?.architecture].filter(Boolean).join(' '), run.environment.runtimeVersion ? `Doppler ${run.environment.runtimeVersion}${run.environment.runtimeChannel === 'preview' ? ' preview' : ''}` : null].filter(Boolean).join(' · ') || 'not recorded';

// A colour key: two ends and the colours between them, in place of a caption.
export const colourKey = (from, to, kind, title = '') => h('span', { className: `ws-key ws-key--${kind}`, title }, from, h('i', { attrs: { 'aria-hidden': 'true' } }), to);
