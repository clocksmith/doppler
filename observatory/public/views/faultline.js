// Divergence Faultline: where two runs of the same question start to differ.
// The first different answer token leads; the first observed numerical
// difference and its layer-by-token grid sit in a closed disclosure. The
// sentences come from describeComparison, so every page says the same thing.
// A difference is a place to look, not a cause.

import { describeComparison } from '../shared-run.js';
import { $, h, where } from '../viz/dom.js';
import { openInspector } from '../viz/inspect.js';
import { provenanceMark } from '../viz/provenance.js';
import { differenceStrength } from '../viz/scale.js';
import { comparableCoverage } from './comparison-model.js';
import { track } from '../viz/track.js';

export function renderFaultline({ run: a, other: b, selection }) {
  $('compare-view').hidden = !a || !b;
  if (!a || !b) return;
  const tolerance = Number($('tolerance').value);
  const view = describeComparison(a, b, { tolerance: Number.isFinite(tolerance) && tolerance >= 0 ? tolerance : 1e-3 });
  $('compare-title').textContent = `Compare run ${a.id.slice(4, 10)} with run ${b.id.slice(4, 10)}`;
  $('compare-blockers').replaceChildren(...view.blockers.map((text) => h('li', {}, text)));
  $('circumstances').hidden = view.circumstances.length === 0;
  $('circumstances').tBodies[0].replaceChildren(...view.circumstances.map((row) => h('tr', {}, h('td', {}, row.field), h('td', {}, row.a), h('td', {}, row.b))));
  $('compare-verdict').textContent = view.verdict;
  $('compare-verdict-row').className = !view.comparable ? 'status-row warn' : view.same ? 'status-row ready' : 'status-row';
  $('compare-layers').hidden = !view.layers;
  $('compare-layers-note').textContent = view.comparable && !view.layers ? view.note : '';
  $('compare-tokens').replaceChildren();
  if (!view.comparable) return;
  $('compare-tokens').replaceChildren(provenanceMark('measured', 'The tokens each run produced.'), ' ', view.tokens, view.sampling ? ` ${view.sampling}` : '');
  if (view.firstTokenPosition !== null) $('compare-tokens').append(' ', h('button', { type: 'button', className: 'btn btn-small', on: { click: () => selection.select({ position: view.firstTokenPosition }) } }, 'Select first different token'));
  if (!view.layers) return;

  const { layers, grid } = view;
  const coverage = comparableCoverage(layers);
  $('compare-first').replaceChildren(provenanceMark('derived', 'Computed from the layer outputs both runs recorded.'), ' ',
    coverage.measured ? view.first : 'No layer output cells were recorded in common; numerical agreement is unknown.');
  if (view.firstLayer) $('compare-first').append(' ', h('button', { type: 'button', className: 'btn btn-small', on: { click: () => selection.select(view.firstLayer) } }, 'Select first numerical difference'));
  $('compare-coverage').textContent = `${view.note} "First observed" is first among what both runs recorded. Coverage: ${coverage.measured}/${coverage.expected} comparable cells recorded. Missing cells cannot establish agreement.`;
  const chosen = selection.get();
  // The layer axis: each layer's largest difference over the compared positions.
  const peak = (layer) => {
    const values = layers.relative.map((row) => row[layer]).filter((value) => value !== null);
    return values.length ? Math.max(...values) : null;
  };
  $('fault-track').replaceChildren(track({
    count: layers.layerCount,
    selected: chosen.layer,
    label: 'Layers, shaded by their largest difference',
    strength: (layer) => { const value = peak(layer); return value === null ? null : differenceStrength(value); },
    title: (layer) => { const value = peak(layer); return `Layer ${layer + 1}: ${value === null ? 'not recorded' : value === 0 ? 'identical' : `largest difference ${value.toExponential(1)} relative`}`; },
    onSelect: (layer) => selection.select({ layer }),
  }));

  const inspect = (cell, row) => {
    selection.select({ position: cell.position, layer: row.layer });
    openInspector({
      title: `${row.label} at ${grid.columns.find((column) => column.position === cell.position).title}`,
      value: cell.value === 0 ? 'identical' : `${cell.value.toExponential(3)} relative difference`,
      provenance: 'derived',
      rows: [['Rule', 'distance between the two runs\' layer outputs, divided by the larger of their sizes']],
      source: `layer outputs recorded by ${a.observation.policyId ?? 'an unrecorded tier'} and ${b.observation.policyId ?? 'an unrecorded tier'}`,
      precision: [a.environment.activationDtype, b.environment.activationDtype].map((dtype) => dtype ?? 'not recorded').join(' and '),
      device: `${where(a)} and ${where(b)}`,
    }, null);
  };
  $('heat').tBodies[0].replaceChildren(
    h('tr', {}, h('th', {}, ''), ...grid.columns.map((column) => h('th', { title: column.title, attrs: column.position === chosen.position ? { 'aria-current': 'true' } : {} }, column.label))),
    ...grid.rows.map((row) => h('tr', { attrs: row.layer === chosen.layer ? { 'aria-current': 'true' } : {} }, h('th', {}, row.label), ...row.cells.map((cell) => {
      if (!cell.recorded) return h('td', { className: 'site-not-recorded', title: cell.title });
      const open = () => inspect(cell, row);
      return h('td', {
        className: cell.first ? 'site-first-difference' : '',
        style: `--site-strength: ${cell.strength.toFixed(2)}`,
        title: `${cell.title}. Select for the exact value.`,
        tabIndex: 0,
        attrs: { role: 'button', 'aria-label': `${cell.title.split(':')[0]}: ${cell.value.toExponential(3)} relative difference`, 'aria-pressed': String(cell.position === chosen.position && row.layer === chosen.layer) },
        on: { click: open, keydown: (event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); } } },
      });
    }))),
  );
}
