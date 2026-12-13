import test from 'node:test';
import assert from 'node:assert/strict';
import { buildPreview } from '../scripts/example-preview.js';
import { decodePreview, EXAMPLE_PREVIEW } from '../public/example-preview.js';

test('the preview drawn before the download is the one this recording gives', async () => {
  assert.deepEqual(EXAMPLE_PREVIEW, await buildPreview(), 'run node scripts/example-preview.js');
});

test('the preview covers every layer, and attention for every token the model read back', () => {
  const { map, attention } = decodePreview(EXAMPLE_PREVIEW);
  assert.ok(map.every((column) => column.length === EXAMPLE_PREVIEW.layers));
  assert.ok(map.slice(1).flat().every((t) => t >= 0 && t <= 1));
  assert.deepEqual(attention.map((row) => row === null), attention.map((_, i) => i === attention.length - 1));
  for (const row of attention.slice(0, -1)) assert.ok(Math.abs(row.reduce((sum, share) => sum + share, 0) - 1) < 0.01);
});
