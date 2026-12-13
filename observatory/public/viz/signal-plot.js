// Surprise, entropy and perplexity in one plot, on one scale. Surprise and entropy
// are both in nats; perplexity is e^(mean surprise), so the running mean surprise is
// its logarithm and belongs on the same axis. The right edge names the same heights
// as perplexity: one scale with two labels, not two scales.

import { h, percent, visible } from './dom.js';
import { answerSignals, runningPerplexity } from './signals.js';

const SVG = 'http://www.w3.org/2000/svg';
const PERPLEXITY_TICKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];

// What is drawn, in nats: a bar, a mark and a line point per token, and the ticks of both edges.
export function plotData(tokens) {
  const signals = answerSignals(tokens);
  const running = runningPerplexity(tokens);
  const points = signals.map(({ surprise, confusion }, i) => ({ surprise, entropy: confusion, mean: running[i] === null ? null : Math.log(running[i]) }));
  const top = Math.max(1, ...points.flatMap((point) => [point.surprise ?? 0, point.entropy ?? 0, point.mean ?? 0])) * 1.04;
  const step = top > 8 ? 4 : top > 4 ? 2 : 1;
  return {
    points, running, top,
    nats: Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step),
    perplexity: PERPLEXITY_TICKS.filter((value) => Math.log(value) <= top),
    whole: running.findLast((value) => value !== null) ?? null,
  };
}

// picked: the selected token's index or null. onPick and onHover take an index (onHover also null).
export function signalPlot(tokens, { picked = null, onPick = null, onHover = () => {} } = {}) {
  const { points, running, top, nats, perplexity, whole } = plotData(tokens);
  const up = (value) => `${((Math.max(0, value) / top) * 100).toFixed(2)}%`;
  const entropy = points.some((point) => point.entropy !== null);
  const number = (value) => (value === null ? '–' : value.toFixed(2));

  // The key doubles as the readout of the hovered token, else the picked one.
  const values = { surprise: h('b', {}), entropy: h('b', {}), perplexity: h('b', {}) };
  const read = (i) => {
    const at = i === null ? null : points[i];
    values.surprise.textContent = at ? number(at.surprise) : '';
    values.entropy.textContent = at ? number(at.entropy) : '';
    values.perplexity.textContent = [at ? `${number(running[i])} →` : '', number(whole)].filter(Boolean).join(' ');
  };
  read(picked);
  const entry = (id, name) => h('span', { className: `ws-plot-key ws-plot-key--${id}` }, h('i', { attrs: { 'aria-hidden': 'true' } }), name, ' ', values[id]);

  const columns = points.map((point, i) => h('button', {
    type: 'button', className: ['ws-col', i === picked ? 'is-selected' : ''].filter(Boolean).join(' '), disabled: !onPick, data: { index: i },
    attrs: { 'aria-label': `"${visible(tokens[i].text)}" ${percent(tokens[i].probability)}: surprise ${number(point.surprise)}${entropy ? `, entropy ${number(point.entropy)}` : ''}, perplexity ${number(running[i])} up to here` },
    on: { click: () => onPick?.(i), mouseenter: () => { read(i); onHover(i); }, mouseleave: () => { read(picked); onHover(null); }, focus: () => read(i), blur: () => read(picked) },
  },
    h('span', { className: point.surprise === null ? 'ws-col-bar is-missing' : 'ws-col-bar', style: point.surprise === null ? '' : `height: ${up(point.surprise)}` }),
    point.entropy === null ? null : h('span', { className: 'ws-col-mark', style: `bottom: ${up(point.entropy)}` })));

  // Drawn in token and nat units, stretched to the plot; strokes keep their width.
  const line = document.createElementNS(SVG, 'svg');
  for (const [name, value] of Object.entries({ viewBox: `0 0 ${points.length} ${top}`, preserveAspectRatio: 'none', 'aria-hidden': 'true', class: 'ws-plot-line' })) line.setAttribute(name, value);
  const path = points.flatMap((point, i) => (point.mean === null ? [] : [`${i + 0.5},${(top - point.mean).toFixed(4)}`]));
  for (const name of ['ws-plot-ring', 'ws-plot-mean']) {
    const node = document.createElementNS(SVG, 'polyline');
    node.setAttribute('points', path.join(' '));
    node.setAttribute('class', name);
    line.append(node);
  }

  const end = whole === null ? null : Math.log(whole);
  // A tick that would sit on the answer's own number gives way to it.
  const clear = (value) => end === null || Math.abs(Math.log(value) - end) / top > 0.09;
  return h('div', { className: 'ws-plot', attrs: { role: 'group', 'aria-label': 'Surprise, entropy and perplexity of each token' } },
    h('div', { className: 'ws-plot-keys' }, entry('surprise', 'Surprise'), entropy ? entry('entropy', 'Entropy') : null, whole === null ? null : entry('perplexity', 'Perplexity')),
    h('div', { className: 'ws-plot-units', attrs: { 'aria-hidden': 'true' } }, h('span', {}, 'nats'), h('span', {}, 'perplexity')),
    h('div', { className: 'ws-plot-area' },
      ...nats.map((value) => h('span', { className: 'ws-plot-grid', style: `bottom: ${up(value)}`, attrs: { 'aria-hidden': 'true' } }, h('span', {}, String(value)))),
      ...perplexity.filter(clear).map((value) => h('span', { className: 'ws-plot-right', style: `bottom: ${up(Math.log(value))}`, attrs: { 'aria-hidden': 'true' } }, String(value))),
      h('div', { className: 'ws-cols', style: `--ws-columns: ${points.length}` }, ...columns),
      line,
      end === null ? null : h('span', { className: 'ws-plot-right ws-plot-whole', style: `bottom: ${up(end)}`, title: 'The whole answer. Confidence, not accuracy.' }, whole.toFixed(2))));
}
