import assert from 'node:assert/strict';
import { APP_SHELL } from '../../demo/generated-shell-manifest.js';
import { readFileSync } from 'node:fs';

// The one page loads its shared styles from the demo folder; each must be kept for offline use.
const html = readFileSync(new URL('../../observatory/public/index.html', import.meta.url), 'utf8');
const demoSheets = [...html.matchAll(/<link rel="stylesheet" href="\/doppler(\/demo\/[^"]+)"/g)].map((match) => match[1]);
assert.ok(demoSheets.length > 0, 'The one page loads the demo folder styles');
for (const sheet of demoSheets) {
  assert.ok(APP_SHELL.includes(sheet), `Stylesheet missing from offline shell: ${sheet}`);
}

// The demo's old address lands on the one page.
const redirect = readFileSync(new URL('../../demo/index.html', import.meta.url), 'utf8');
assert.match(redirect, /location\.replace\('\/observatory\/#model'\)/);

console.log('demo-ui-controls.test: ok');
