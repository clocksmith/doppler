import test from 'node:test';
import assert from 'node:assert/strict';
import { plotData } from '../public/viz/signal-plot.js';
import { perplexity } from '../public/viz/signals.js';

const token = (probability, entropy = null) => ({ tokenId: 1, text: 'a', probability, entropy, candidates: null });

test('surprise, entropy and the log of perplexity share one scale in nats', () => {
  const tokens = [token(0.5, 1), token(0.125, 2.5)];
  const { points, top, whole } = plotData(tokens);
  assert.ok(Math.abs(points[0].surprise - Math.LN2) < 1e-12);
  assert.equal(points[1].entropy, 2.5);
  // Mean of ln 2 and 3 ln 2 is 2 ln 2: perplexity 4.
  assert.ok(Math.abs(points[1].mean - 2 * Math.LN2) < 1e-12);
  assert.ok(Math.abs(whole - 4) < 1e-12 && Math.abs(whole - perplexity(tokens).value) < 1e-12);
  assert.ok(points.every((point) => point.surprise <= top && point.entropy <= top && point.mean <= top), 'nothing is cut off');
});

test('what was not recorded is absent, and the axes stay within the plot', () => {
  const { points, top, nats, perplexity: right, whole } = plotData([token(null), token(0.01)]);
  assert.deepEqual(points[0], { surprise: null, entropy: null, mean: null });
  assert.ok(nats.at(-1) <= top && Math.log(right.at(-1)) <= top);
  assert.ok(Math.abs(whole - 100) < 1e-9, 'one token: perplexity is 1 over its probability');
  assert.equal(plotData([token(null)]).whole, null);
});
