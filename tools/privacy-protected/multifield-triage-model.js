// Longer, higher-width (width = 16, 8 output tokens) research target for encrypted speculative drafting.
// Uses the same bounded linear-attention + quadratic-GELU circuit family as triage-model.js,
// adding learned per-field positional biases (posBias[0..7]) so all 8 autoregressive outputs
// are real structured routing fields evaluated against unseen holdout tickets.

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import {
  MULTIFIELD_CONTEXT,
  MULTIFIELD_GENERATED,
  MULTIFIELD_PROMPT_LEN,
  MULTIFIELD_TASK_ID,
  MULTIFIELD_WORDS,
  multifieldCases,
} from './multifield-triage-task.js';
import { ACTIVATION_BOUND, KEY_BOUND, QUADRATIC_TERM } from './triage-model.js';

export const MULTIFIELD_MODEL_SCHEMA = 'doppler.protected-multifield-triage-model/v1';
export const DEFAULT_MULTIFIELD_MODEL = new URL('./multifield-weights.json', import.meta.url);
const sha256 = (value) => 'sha256:' + createHash('sha256').update(value).digest('hex');
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

export function multifieldActivations(model, prefix, approximate) {
  const L = prefix.length;
  const field = Math.min(Math.max(L - MULTIFIELD_PROMPT_LEN, 0), MULTIFIELD_GENERATED - 1);
  const scores = prefix.map((tok) => model.keys[tok]);
  const weights = approximate ? scores.map((s) => (1 + s) / L) : scores.map(Math.exp);
  if (!approximate) {
    const sum = weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < weights.length; i++) weights[i] /= sum;
  }
  const pooled = Array.from({ length: model.width }, (_, j) => prefix.reduce(
    (sum, tok, i) => sum + weights[i] * model.values[tok][j], 0,
  ));
  const pb = model.posBias[field];
  const hidden = model.hidden.weight.map((row, i) => dot(row, pooled) + model.hidden.bias[i] + pb[i]);
  const activated = hidden.map((x) => (approximate
    ? 0.5 * x + QUADRATIC_TERM * x * x
    : 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)))));
  const logits = model.head.weight.map((row, i) => dot(row, activated) + model.head.bias[i]);
  return { field, weights, pooled, hidden, activated, logits };
}

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

export function trainMultifieldModel({ width = 16, epochs = 320, seed = 20261127, rate = 0.035, approxProb = 0.7 } = {}) {
  const random = lcg(seed);
  const vec = (n, scale = 0) => Array.from({ length: n }, () => scale * (2 * random() - 1));
  const mat = (r, c, scale) => Array.from({ length: r }, () => vec(c, scale));
  const n = MULTIFIELD_WORDS.length;
  const model = {
    schema: MULTIFIELD_MODEL_SCHEMA,
    task: MULTIFIELD_TASK_ID,
    context: MULTIFIELD_CONTEXT,
    promptLen: MULTIFIELD_PROMPT_LEN,
    generated: MULTIFIELD_GENERATED,
    width,
    keys: vec(n, 0.08),
    values: mat(n, width, 0.45),
    posBias: mat(MULTIFIELD_GENERATED, width, 0.35),
    hidden: { weight: mat(width, width, 0.35), bias: vec(width, 0.05) },
    head: { weight: mat(n, width, 0.45), bias: vec(n, 0) },
  };
  const trainRows = multifieldCases('train').map((r) => ({ ...r }));
  for (let epoch = 0; epoch < epochs; epoch++) {
    const lr = rate * (0.25 + 0.75 * (1 - epoch / epochs));
    for (let i = trainRows.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [trainRows[i], trainRows[j]] = [trainRows[j], trainRows[i]];
    }
    for (const { tokens, expected } of trainRows) {
      for (let step = 0; step < MULTIFIELD_GENERATED; step++) {
        const prefix = [...tokens, ...expected.slice(0, step)];
        const target = expected[step];
        const approximate = random() < approxProb;
        const { field, weights, pooled, hidden, activated, logits } = multifieldActivations(model, prefix, approximate);
        const mx = Math.max(...logits);
        const shifted = logits.map((x) => Math.exp(x - mx));
        const sum = shifted.reduce((a, b) => a + b, 0);
        const dlogits = shifted.map((x, i) => x / sum - Number(i === target));
        const dAct = vec(width);
        const dPool = vec(width);
        for (let i = 0; i < n; i++) {
          const dl = dlogits[i];
          const row = model.head.weight[i];
          for (let j = 0; j < width; j++) {
            dAct[j] += dl * row[j];
            row[j] -= lr * (dl * activated[j] + 0.0001 * row[j]);
          }
          model.head.bias[i] -= lr * dl;
        }
        const s = Math.sqrt(2 / Math.PI);
        for (let i = 0; i < width; i++) {
          const x = hidden[i];
          const t = Math.tanh(s * (x + 0.044715 * x ** 3));
          const deriv = approximate
            ? 0.5 + 2 * QUADRATIC_TERM * x
            : (1 + t) / 2 + (x * (1 - t * t) * s * (1 + 3 * 0.044715 * x * x)) / 2;
          const pen = 3.0 * Math.sign(x) * Math.max(Math.abs(x) - ACTIVATION_BOUND * 0.78, 0);
          const grad = dAct[i] * deriv + pen;
          const row = model.hidden.weight[i];
          for (let j = 0; j < width; j++) {
            dPool[j] += grad * row[j];
            row[j] -= lr * (grad * pooled[j] + 0.0001 * row[j]);
          }
          model.hidden.bias[i] -= lr * grad;
          model.posBias[field][i] -= lr * grad;
        }
        for (let p = 0; p < prefix.length; p++) {
          const tok = prefix[p];
          const w = weights[p];
          let dScore = 0;
          const vrow = model.values[tok];
          for (let j = 0; j < width; j++) {
            dScore += dPool[j] * (approximate ? vrow[j] / prefix.length : w * (vrow[j] - pooled[j]));
            vrow[j] -= lr * dPool[j] * w;
          }
          model.keys[tok] = Math.min(KEY_BOUND, Math.max(-KEY_BOUND, model.keys[tok] - lr * dScore));
        }
      }
    }
  }
  return model;
}

export function loadMultifieldModel(filename = DEFAULT_MULTIFIELD_MODEL) {
  const bytes = readFileSync(filename);
  const model = JSON.parse(bytes);
  if (model.schema !== MULTIFIELD_MODEL_SCHEMA || model.task !== MULTIFIELD_TASK_ID || model.width !== 16) {
    throw new Error('malformed multifield triage model');
  }
  const id = sha256(bytes);
  const circuit = sha256(JSON.stringify({
    schema: MULTIFIELD_MODEL_SCHEMA,
    model: id,
    words: MULTIFIELD_WORDS,
    width: model.width,
    activationBound: ACTIVATION_BOUND,
    quadratic: QUADRATIC_TERM,
    context: MULTIFIELD_CONTEXT,
    generated: MULTIFIELD_GENERATED,
  }));
  return { model, id, circuit };
}
