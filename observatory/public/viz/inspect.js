// The one place a drawn value is shown exactly: what it is, where it came
// from, at what precision and on which device. Every view opens this, so every
// click on a mark behaves the same.

import { describeProvenance, provenanceMark } from './provenance.js';
import { facts, h } from './dom.js';

// What the inspector shows for an entry. What a run did not record is said so.
export function inspectorRows({ title, value, provenance, source = null, precision = null, device = null, rows = [] }) {
  if (!title) throw new Error('An inspected value needs a title.');
  describeProvenance(provenance);
  if (value === undefined) throw new Error('An inspected value needs a value; pass null for one that was not recorded.');
  const said = (text) => (text === null || text === undefined || text === '' ? 'not recorded' : String(text));
  return [['Value', said(value)], ...rows.map(([term, text]) => [term, said(text)]), ['Source', said(source)], ['Precision', said(precision)], ['Device', said(device)]];
}

let panel = null;
let opener = null;

export function closeInspector() {
  if (!panel) return;
  panel.hidden = true;
  if (opener?.isConnected) opener.focus();
  opener = null;
}

export function openInspector(entry, anchor = null) {
  const rows = inspectorRows(entry);
  if (!panel) {
    panel = document.createElement('aside');
    panel.id = 'site-inspector';
    panel.className = 'panel site-inspector';
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-label', 'Value details');
    panel.addEventListener('keydown', (event) => { if (event.key === 'Escape') closeInspector(); });
    (document.getElementById('app') ?? document.body).append(panel);
  }
  const close = h('button', { type: 'button', className: 'btn btn-small', on: { click: closeInspector } }, 'Close');
  const head = h('div', { className: 'panel-header' }, h('strong', {}, entry.title), provenanceMark(entry.provenance), close);
  const body = h('div', { className: 'panel-body' }, facts(h('dl', { className: 'site-facts' }), rows), h('p', { className: 'demo-note' }, describeProvenance(entry.provenance).what));
  panel.replaceChildren(head, body);
  panel.hidden = false;
  opener = anchor;
  close.focus();
}
