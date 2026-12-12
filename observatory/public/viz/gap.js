// What a run did not record is drawn as a gap that says so. Nothing is filled
// in. Where the runtime can record the missing part, the gap offers to.

import { h } from './dom.js';
import { provenanceMark } from './provenance.js';

// `action` is { label, run, unavailable }: `unavailable` is the reason it cannot run here.
// `kind` is the provenance of the hole: `missing` (the run did not record it) or
// `unrun` (it could be computed and has not been).
export function gap({ what, action = null, kind = 'missing' }) {
  return h('div', { className: 'site-gap' }, provenanceMark(kind), h('span', {}, what), action ? [
    h('button', { type: 'button', className: 'btn btn-small', disabled: Boolean(action.unavailable), title: action.unavailable || null, on: { click: action.run } }, action.label),
    action.unavailable ? h('span', { className: 'demo-note' }, action.unavailable) : null,
  ] : null);
}
