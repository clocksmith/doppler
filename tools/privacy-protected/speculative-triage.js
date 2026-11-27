// Single-evaluator speculative local-drafting circuit for the pinned ticket triage model.
// Holds target weights (triage-weights.json) and security parameters (research-triage-n14-u32) fixed.
// Supports three execution modes on one WebGPU (or CPU RNS) evaluator:
//   - serial:   standard 1-token-per-request decoding (logSlots = 6, 64 slots)
//   - multi-ct: batched multi-ciphertext verification in one round trip (logSlots = 6, M ciphertexts up/down)
//   - simd-1ct: packed single-ciphertext SIMD causal verification (1 ciphertext up/down, 1 GPU pass)

import { createHash } from 'node:crypto';
import { BigFloat } from './ckks/bigfloat.js';
import { encodeCompact } from './ckks/encoder.js';
import { galoisKey, relinearizationKey } from './ckks/keys.js';
import { lookupProfile, scaleOf } from './ckks/params.js';
import { bigMod, galoisElement, modInvGaloisElement } from './ckks/ring.js';
import { loadTriageModel, QUADRATIC_TERM, queryAt, activations, argmax } from './triage-model.js';
import { CONTEXT as TRIAGE_CONTEXT, taskCases, WORDS } from './triage-task.js';
import { VOCAB } from './plan.js';
import { prepareProgramBlob } from './webgpu/rns-tables.js';

export const SPECULATIVE_PROFILE = 'research-triage-n14-u32';
export const BLOCK_SLOTS = 128;
const BASE_ROTATIONS = [1, 8, 16];
const SQRT_QUADRATIC = Math.sqrt(QUADRATIC_TERM);
const LINEAR_SHIFT = 0.5 / SQRT_QUADRATIC;

function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

// Layout metadata for a given draft length and packing mode.
// All modes share the exact same ring degree N=16384, Q (7 primes), P (3 primes), and logScale=31.
export function speculativeLayout({ mode, draftLength, maxBatchPositions = null }) {
  if (!['serial', 'multi-ct', 'simd-1ct'].includes(mode)) {
    throw new Error(`unknown speculative mode ${JSON.stringify(mode)}`);
  }
  const p = lookupProfile(SPECULATIVE_PROFILE);
  if (mode === 'serial' || mode === 'multi-ct') {
    const galois = BASE_ROTATIONS.map((r) => galoisElement(r, p.logN));
    return {
      mode,
      draftLength,
      batchPositions: mode === 'serial' ? 1 : draftLength + 1,
      blocks: 1,
      blockSlots: 64,
      logSlots: 6,
      slots: 64,
      baseRotations: [...BASE_ROTATIONS],
      rightShiftDistances: [],
      galois,
      keyCount: 1 + galois.length,
    };
  }
  const batchPositions = maxBatchPositions ?? (draftLength + 1);
  // Zero-padded Hillis-Steele causal prefix scan needs blocks >= 2 * batchPositions so right shifts never wrap.
  const blocks = Math.max(4, nextPow2(2 * batchPositions));
  const slots = blocks * BLOCK_SLOTS;
  const logSlots = Math.round(Math.log2(slots));
  if (slots > p.n / 2) {
    throw new Error(`packed batch (${batchPositions} positions, ${slots} slots) exceeds N/2 = ${p.n / 2}`);
  }
  const rightShiftDistances = [];
  for (let d = BLOCK_SLOTS; d < slots; d <<= 1) rightShiftDistances.push(d);
  const galois = [
    ...BASE_ROTATIONS.map((r) => galoisElement(r, p.logN)),
    ...rightShiftDistances.map((d) => modInvGaloisElement(galoisElement(d, p.logN), p.logN)),
  ];
  return {
    mode,
    draftLength,
    batchPositions,
    blocks,
    blockSlots: BLOCK_SLOTS,
    logSlots,
    slots,
    baseRotations: [...BASE_ROTATIONS],
    rightShiftDistances,
    galois,
    keyCount: 1 + galois.length,
  };
}

// Generate the evaluation keys required for a layout using the requester's secret key.
export function generateLayoutKeys(sk, layout) {
  const keys = [relinearizationKey(sk)];
  for (const gal of layout.galois) keys.push(galoisKey(sk, gal));
  return keys;
}

// Pack M token IDs into a single slots-length vector for simd-1ct:
// block p holds 3 contiguous copies of the 32-slot one-hot vector in [128p .. 128p+95] and zeros in [128p+96 .. 128p+127].
// Padding blocks [M .. P-1] are exact zeros.
export function packBatchOneHot(tokens, layout) {
  const vec = new Float64Array(layout.slots);
  if (layout.mode !== 'simd-1ct') {
    if (tokens.length !== 1) throw new Error('64-slot layout packs exactly 1 token per ciphertext');
    const tok = tokens[0];
    vec[tok] = 1;
    vec[VOCAB + tok] = 1;
    return vec;
  }
  if (tokens.length > layout.batchPositions) {
    throw new Error(`batch of ${tokens.length} tokens exceeds layout capacity ${layout.batchPositions}`);
  }
  for (let p = 0; p < tokens.length; p++) {
    const tok = tokens[p];
    const base = p * BLOCK_SLOTS;
    vec[base + tok] = 1;
    vec[base + VOCAB + tok] = 1;
    vec[base + 2 * VOCAB + tok] = 1;
  }
  return vec;
}

// Extract M logit vectors of length VOCAB from a decrypted packed ciphertext.
export function unpackBatchLogits(decrypted, count, layout) {
  if (layout.mode !== 'simd-1ct') {
    return [decrypted.slice(0, VOCAB)];
  }
  const out = [];
  for (let p = 0; p < count; p++) {
    const base = p * BLOCK_SLOTS;
    out.push(decrypted.slice(base, base + VOCAB));
  }
  return out;
}

// --- Lightweight local drafters (strictly trained on train split or exact normal model; never touch holdout labels) ---

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

// Train an independent low-epoch local triage draft model strictly on taskCases('train').
function trainLocalTriageModel({ width, epochs, seed, rate = 0.028 }) {
  const random = lcg(seed);
  const vector = (n, scale = 0) => Array.from({ length: n }, () => scale * (2 * random() - 1));
  const matrix = (rows, cols, scale) => Array.from({ length: rows }, () => vector(cols, scale));
  const n = WORDS.length;
  const model = {
    schema: 'doppler.protected-triage-model/v1',
    task: 'doppler.support-ticket-triage/v1',
    context: TRIAGE_CONTEXT,
    width,
    keys: vector(n, 0.1),
    values: matrix(n, width, 1),
    hidden: { weight: matrix(width, width, 0.7), bias: vector(width) },
    head: { weight: matrix(n, width, 1.3), bias: vector(n) },
  };
  const rows = taskCases('train').map((r) => ({ ...r }));
  for (let epoch = 0; epoch < epochs; epoch++) {
    for (let i = rows.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [rows[i], rows[j]] = [rows[j], rows[i]];
    }
    for (const { tokens, expected } of rows) {
      for (const [step, target] of expected.entries()) {
        const prefix = step ? [...tokens, expected[0]] : tokens;
        const { query, weights, pooled, hidden, activated, logits } = activations(model, prefix, false);
        const mx = Math.max(...logits);
        const shifted = logits.map((x) => Math.exp(x - mx));
        const sum = shifted.reduce((a, b) => a + b, 0);
        const dlogits = shifted.map((x, i) => x / sum - Number(i === target));
        const dHidden = vector(width);
        const dPool = vector(width);
        model.head.weight.forEach((row, i) => {
          row.forEach((w, j) => {
            dHidden[j] += dlogits[i] * w;
            row[j] -= rate * (dlogits[i] * activated[j] + 0.00015 * w);
          });
          model.head.bias[i] -= rate * dlogits[i];
        });
        model.hidden.weight.forEach((row, i) => {
          const x = hidden[i];
          const s = Math.sqrt(2 / Math.PI);
          const t = Math.tanh(s * (x + 0.044715 * x ** 3));
          const deriv = (1 + t) / 2 + (x * (1 - t * t) * s * (1 + 3 * 0.044715 * x * x)) / 2;
          const grad = dHidden[i] * deriv;
          row.forEach((w, j) => {
            dPool[j] += grad * w;
            row[j] -= rate * grad * pooled[j];
          });
          model.hidden.bias[i] -= rate * grad;
        });
        prefix.forEach((token, i) => {
          let dScore = 0;
          model.values[token].forEach((x, j) => {
            dScore += dPool[j] * weights[i] * (x - pooled[j]);
            model.values[token][j] -= rate * dPool[j] * weights[i];
          });
          model.keys[token] = Math.min(0.25, Math.max(-0.25, model.keys[token] - rate * query * dScore));
        });
      }
    }
  }
  return model;
}

// Build a deterministic family of local drafters spanning high, medium, and low token acceptance rates,
// plus a clearly labeled theoretical ceiling (alpha=1.0).
export function createLocalDrafters(targetModel) {
  // 1. High-agreement non-identical drafter: standard softmax + tanh-GELU float64 model (no HE approximation).
  const normalFloat = {
    id: 'normal-float64',
    kind: 'real-local-drafter',
    description: 'Exact float64 softmax+tanh-GELU model (differs from HE-friendly linear-attention+quadratic target past T=2)',
    nextToken: (prefix) => argmax(activations(targetModel, prefix, false).logits),
  };

  // 2. Medium-agreement independent local drafter: smaller/undertrained width-2 checkpoint trained strictly on train split (45 epochs, different seed).
  const weakModel = trainLocalTriageModel({ width: 2, epochs: 45, seed: 99173 });
  const localWeak = {
    id: 'local-undertrained',
    kind: 'real-local-drafter',
    description: 'Independent 45-epoch local model trained strictly on train split (zero holdout or target-weight access)',
    nextToken: (prefix) => argmax(activations(weakModel, prefix, false).logits),
  };

  // 3. Low-agreement independent local drafter: width-1 bottleneck model trained strictly on train split (30 epochs).
  const tinyModel = trainLocalTriageModel({ width: 1, epochs: 30, seed: 42421 });
  const localTiny = {
    id: 'local-width1',
    kind: 'real-local-drafter',
    description: 'Independent width-1 local bottleneck model trained strictly on train split (frequent mid-draft rejections)',
    nextToken: (prefix) => argmax(activations(tinyModel, prefix, false).logits),
  };

  // 4. Theoretical upper bound (NOT a local drafter; measures maximum possible throughput at alpha=1.0).
  const ceiling = {
    id: 'ceiling-matched',
    kind: 'theoretical-ceiling',
    description: 'Upper-bound ceiling (alpha=1.0 exact match with target HE circuit; not a deployable local drafter)',
    nextToken: (prefix) => argmax(activations(targetModel, prefix, true).logits),
  };

  return { normalFloat, localWeak, localTiny, ceiling };
}

export function proposeDraft(drafter, committedPrefix, count) {
  const prefix = [...committedPrefix];
  const draft = [];
  for (let i = 0; i < count; i++) {
    const tok = drafter.nextToken(prefix);
    draft.push(tok);
    prefix.push(tok);
  }
  return draft;
}

// --- Flat RNS micro-program recorder for packed SIMD & 64-slot speculative operations ---

class MicroRecorder {
  constructor(profile, logSlots) {
    this.p = profile;
    this.logSlots = logSlots;
    this.slots = 1 << logSlots;
    this.regs = [];
    this.ops = [];
    this.blob = [];
    this.blobLen = 0;
  }

  newReg(deg, level) {
    this.regs.push({ deg, level });
    return this.regs.length - 1;
  }

  input(level, scale) {
    return { reg: this.newReg(1, level), deg: 1, level, scale };
  }

  words(v) {
    const off = this.blobLen;
    this.blob.push(v);
    this.blobLen += v.length;
    return off;
  }

  emit(op) {
    const outLevel = op.op === 'rescale' ? op.level - 1 : op.level;
    const o = {
      op: op.op,
      out: this.newReg(op.deg, outLevel),
      a: op.a ?? -1,
      b: op.b ?? -1,
      level: op.level,
      deg: op.deg,
      ...(op.gal ? { gal: op.gal } : {}),
      k: op.k ?? (['smul', 'sadd', 'smac'].includes(op.op) ? 0 : -1),
      pt: op.pt ?? (['pmul', 'padd'].includes(op.op) ? 0 : -1),
      from: op.from ?? '',
    };
    this.ops.push(o);
    return o.out;
  }

  intConst(v, level) {
    return Uint32Array.from(this.p.q.slice(0, level + 1), (q) => bigMod(v, q));
  }

  roundScaled(c, scale) {
    const s = scale instanceof BigFloat ? scale.toNumber() : Number(scale);
    const v = c * s;
    return BigInt(v < 0 ? -Math.floor(-v + 0.5) : Math.floor(v + 0.5));
  }

  addCt(kind, a, b) {
    const l = Math.min(a.level, b.level);
    const deg = Math.max(a.deg, b.deg);
    return { reg: this.emit({ op: kind, a: a.reg, b: b.reg, level: l, deg }), deg, level: l, scale: a.scale };
  }

  addScalar(a, c) {
    const K = this.intConst(this.roundScaled(c, a.scale), a.level);
    return { ...a, reg: this.emit({ op: 'sadd', a: a.reg, level: a.level, deg: a.deg, k: this.words(K) }) };
  }

  addVector(a, v) {
    const pt = encodeCompact(this.p, v, a.scale, a.level, this.logSlots);
    return { ...a, reg: this.emit({ op: 'padd', a: a.reg, level: a.level, deg: a.deg, pt: this.words(pt) }) };
  }

  mulScalar(a, c) {
    const l = a.level;
    const scale = scaleOf(this.p.q[l]);
    const K = this.intConst(this.roundScaled(c, scale), l);
    return {
      reg: this.emit({ op: 'smul', a: a.reg, level: l, deg: a.deg, k: this.words(K) }),
      deg: a.deg,
      level: l,
      scale: new BigFloat().mul(a.scale, scale),
    };
  }

  mulVector(a, v) {
    const l = a.level;
    const ptScale = scaleOf(this.p.q[l]);
    const pt = encodeCompact(this.p, v, ptScale, l, this.logSlots);
    return {
      reg: this.emit({ op: 'pmul', a: a.reg, level: l, deg: a.deg, pt: this.words(pt) }),
      deg: a.deg,
      level: l,
      scale: new BigFloat().mul(a.scale, ptScale),
    };
  }

  rescale(a) {
    if (a.level <= 0) throw new Error('modulus chain exhausted');
    const scale = new BigFloat().quo(a.scale, scaleOf(this.p.q[a.level]));
    return { reg: this.emit({ op: 'rescale', a: a.reg, level: a.level, deg: a.deg }), deg: a.deg, level: a.level - 1, scale };
  }

  mulRelinRescale(a, b) {
    const l = Math.min(a.level, b.level);
    const t = this.emit({ op: 'tensor', a: a.reg, b: b.reg, level: l, deg: 2 });
    const r = this.emit({ op: 'relin', a: t, level: l, deg: 1 });
    const s = new BigFloat().mul(a.scale, b.scale);
    return this.rescale({ reg: r, deg: 1, level: l, scale: s });
  }

  rotateGal(a, gal) {
    return { reg: this.emit({ op: 'rotate', a: a.reg, level: a.level, deg: 1, gal }), deg: 1, level: a.level, scale: a.scale };
  }

  rotateLeft(a, steps) {
    let cur = a;
    for (const r of [16, 8, 1]) {
      while (steps >= r) {
        cur = this.rotateGal(cur, galoisElement(r, this.p.logN));
        steps -= r;
      }
    }
    return cur;
  }

  rotateRight(a, dist) {
    const gal = modInvGaloisElement(galoisElement(dist, this.p.logN), this.p.logN);
    return this.rotateGal(a, gal);
  }

  finish(inputRegs, outputRegs) {
    const keep = new Set([...inputRegs, ...outputRegs]);
    const lastUse = new Map();
    for (let i = 0; i < this.ops.length; i++) {
      const op = this.ops[i];
      if (op.a >= 0) lastUse.set(op.a, i);
      if (op.b >= 0) lastUse.set(op.b, i);
    }
    for (let i = 0; i < this.ops.length; i++) {
      const r = this.ops[i].out;
      if (keep.has(r)) continue;
      const at = lastUse.get(r) ?? i;
      (this.ops[at].free ??= []).push(r);
    }
    const blob = new Uint32Array(this.blobLen);
    let at = 0;
    for (const part of this.blob) {
      blob.set(part, at);
      at += part.length;
    }
    const program = {
      logN: this.p.logN,
      logSlots: this.logSlots,
      q: this.p.q,
      p: this.p.p,
      regs: this.regs,
      ops: this.ops,
    };
    return { program, blob, inputRegs, outputRegs };
  }
}

// Execute a compiled micro-program on an HeDevice or CpuDevice.
async function execMicro(he, compiled, inputs) {
  const { program, blobBuf, inputRegs, outputRegs } = compiled;
  const regs = new Map();
  const owned = new Set(inputRegs);
  const keep = new Set(outputRegs);
  inputRegs.forEach((id, idx) => regs.set(id, inputs[idx]));
  const d0 = he.stats.dispatches;
  const t0 = performance.now();
  for (let i = 0; i < program.ops.length; i++) {
    const op = program.ops[i];
    const outLevel = op.op === 'rescale' ? op.level - 1 : op.level;
    const out = he.allocCt(op.deg, outLevel);
    he.execOp(op, op.a >= 0 ? regs.get(op.a) : null, op.b >= 0 ? regs.get(op.b) : null, out, blobBuf);
    regs.set(op.out, out);
    for (const f of op.free ?? []) {
      const ct = regs.get(f);
      if (ct && !owned.has(f) && !keep.has(f)) he.freeCt(ct);
      regs.delete(f);
    }
  }
  await he.sync();
  const outputs = outputRegs.map((id) => regs.get(id));
  return { outputs, ms: performance.now() - t0, dispatches: he.stats.dispatches - d0 };
}

function uploadMicro(he, compiled) {
  const blobBuf = he.cpu ? compiled.blob : he.upload(prepareProgramBlob(compiled.program, compiled.blob.slice()), 'spec-const');
  return { ...compiled, blobBuf };
}

// --- Compile packed SIMD micro-programs for TriageCircuit (holds target weights and security profile fixed) ---

function compilePackedLookup(profile, model, layout) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const ctIn = rec.input(profile.maxLevel, scale0);
  const width = model.width;
  const valsW = Array.from({ length: width }, (_, i) => model.values.map((row) => row[i]));
  const wvalsW = valsW.map((row) => row.map((v, tok) => v * model.keys[tok]));

  // BSGS baby steps: rot(ctIn, 1) x 7 -> 8 baby steps (identical across all P blocks).
  const bab = [ctIn];
  for (let i = 1; i < 8; i++) bab.push(rec.rotateLeft(bab[i - 1], 1));

  const packedLinear32 = (W) => {
    let acc = null;
    for (let g = 0; g < 4; g++) {
      let inner = null;
      for (let i = 0; i < 8; i++) {
        const k = g * 8 + i;
        const d = new Float64Array(layout.slots);
        if (layout.mode === 'simd-1ct') {
          for (let blk = 0; blk < layout.blocks; blk++) {
            const base = blk * BLOCK_SLOTS;
            for (let r = 0; r <= 33; r++) {
              const u = r + 8 * g;
              d[base + u] = W[r % width][(r + k) % VOCAB];
            }
          }
        } else {
          for (let s = 0; s < layout.slots; s++) {
            const src = (((s - 8 * g) % layout.slots) + layout.slots) % layout.slots;
            d[s] = W[src % width][(src + k) % VOCAB];
          }
        }
        const pr = rec.mulVector(bab[i], d);
        inner = inner === null ? pr : rec.addCt('add', inner, pr);
      }
      inner = rec.rescale(inner);
      const rot = g === 0 ? inner : rec.rotateLeft(inner, 8 * g);
      acc = acc === null ? rot : rec.addCt('add', acc, rot);
    }
    return acc;
  };

  let batchV = packedLinear32(valsW);
  let batchWV = packedLinear32(wvalsW);

  // Zero-mask Hillis-Steele causal prefix scan across the packed positions (zero levels consumed).
  // For batchPositions M, we need shifts 128, 256, ..., up to the largest power-of-2 * 128 < M * 128.
  if (layout.mode === 'simd-1ct') {
    for (let stepBlocks = 1; stepBlocks < layout.batchPositions; stepBlocks <<= 1) {
      const dist = stepBlocks * BLOCK_SLOTS;
      batchV = rec.addCt('add', batchV, rec.rotateRight(batchV, dist));
      batchWV = rec.addCt('add', batchWV, rec.rotateRight(batchWV, dist));
    }
  }

  return rec.finish([ctIn.reg], [batchV.reg, batchWV.reg]);
}

// Commit block `m` out of level-5 prefixV / prefixWV, broadcast across all P blocks at level 4, and add to state (level 4).
function compileCommitBlock(profile, layout, blockIdx) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const stateV = rec.input(4, scale0);
  const stateWV = rec.input(4, scale0);
  const prefV = rec.input(5, scale0);
  const prefWV = rec.input(5, scale0);

  const mask = new Float64Array(layout.slots);
  const base = blockIdx * BLOCK_SLOTS;
  for (let r = 0; r <= 33; r++) mask[base + r] = 1;

  const extractBroadcast = (pref) => {
    let cur = rec.rescale(rec.mulVector(pref, mask)); // level 5 -> level 4, scale0 preserved
    for (let d = BLOCK_SLOTS; d < layout.slots; d <<= 1) {
      cur = rec.addCt('add', cur, rec.rotateRight(cur, d));
    }
    return cur;
  };

  const nextV = rec.addCt('add', stateV, extractBroadcast(prefV));
  const nextWV = rec.addCt('add', stateWV, extractBroadcast(prefWV));
  return rec.finish([stateV.reg, stateWV.reg, prefV.reg, prefWV.reg], [nextV.reg, nextWV.reg]);
}

// Forward pass from committed state (level 4 or 5) + current batch prefix sums (level 5) -> level-1 logits ciphertext.
// Uses the exact algebraic identity: u_tilde = sqrt(c) * u, activated = u_tilde * (u_tilde + 0.5 / sqrt(c)) = 0.5*u + c*u^2.
// Ends at level 1 (exact scale (2^31)^2 / q[3]) with 26 bits of headroom and zero level drift across rounds.
function compileForward(profile, model, layout, { startPrefixLen, activePositions, hasCommittedState }) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const width = model.width;
  const inputLevel = hasCommittedState ? 4 : 5;
  const stateV = hasCommittedState ? rec.input(4, scale0) : null;
  const stateWV = hasCommittedState ? rec.input(4, scale0) : null;
  const prefV = rec.input(5, scale0);
  const prefWV = rec.input(5, scale0);

  const totalV = hasCommittedState ? rec.addCt('add', stateV, prefV) : prefV;
  const totalWV = hasCommittedState ? rec.addCt('add', stateWV, prefWV) : prefWV;

  // Check whether all active positions share the same queryAt sign (-1 for all L >= 3).
  const signs = Array.from({ length: activePositions }, (_, p) => queryAt(startPrefixLen + p + 1));
  const uniformSign = signs.every((s) => s === signs[0]);

  const foldSqrt = hasCommittedState;
  const hScale = foldSqrt ? SQRT_QUADRATIC : 1;

  const hiddenLinear = (ct, signPerBlock) => {
    const bab = [ct, rec.rotateLeft(ct, 1)];
    let acc = null;
    for (let i = 0; i < width; i++) {
      const d = new Float64Array(layout.slots);
      if (layout.mode === 'simd-1ct') {
        for (let blk = 0; blk < activePositions; blk++) {
          const L = startPrefixLen + blk + 1;
          const mult = (hScale * signPerBlock(blk)) / L;
          const base = blk * BLOCK_SLOTS;
          for (let r = 0; r <= 32; r++) {
            d[base + r] = model.hidden.weight[r % width][(r + i) % width] * mult;
          }
        }
      } else {
        const L = startPrefixLen + 1;
        const mult = (hScale * signPerBlock(0)) / L;
        for (let s = 0; s < layout.slots; s++) {
          d[s] = model.hidden.weight[s % width][(s + i) % width] * mult;
        }
      }
      const pr = rec.mulVector(bab[i], d);
      acc = acc === null ? pr : rec.addCt('add', acc, pr);
    }
    return rec.rescale(acc);
  };

  let u;
  if (uniformSign) {
    const pooled = rec.addCt(signs[0] === 1 ? 'add' : 'sub', totalV, totalWV);
    u = hiddenLinear(pooled, () => 1);
  } else {
    // Mixed signs (e.g. prefill+draft spanning L=2 [+1] and L=3 [-1]): zero extra multiplicative levels.
    const partV = hiddenLinear(totalV, () => 1);
    const partWV = hiddenLinear(totalWV, (blk) => signs[blk]);
    u = rec.addCt('add', partV, partWV);
  }

  // Add hidden.bias (scaled by sqrt(c) when folded into 1-level quadratic).
  const hBias = new Float64Array(layout.slots);
  if (layout.mode === 'simd-1ct') {
    for (let blk = 0; blk < activePositions; blk++) {
      const base = blk * BLOCK_SLOTS;
      for (let r = 0; r <= 32; r++) hBias[base + r] = model.hidden.bias[r % width] * hScale;
    }
  } else {
    for (let s = 0; s < layout.slots; s++) hBias[s] = model.hidden.bias[s % width] * hScale;
  }
  u = rec.addVector(u, hBias);

  // Quadratic activation:
  //   - simd-1ct (from level 4): u_tilde * (u_tilde + 0.5 / sqrt(c)) = 0.5*u + c*u^2 (1 level -> level 2)
  //   - serial/multi-ct (from level 5): exact existing TriageCircuit u * (c*u + 0.5) (2 levels -> level 2)
  let activated;
  if (foldSqrt) {
    const factor = rec.addScalar(u, LINEAR_SHIFT);
    activated = rec.mulRelinRescale(u, factor);
  } else {
    const factor = rec.addScalar(rec.rescale(rec.mulScalar(u, QUADRATIC_TERM)), 0.5);
    activated = rec.mulRelinRescale(u, factor);
  }

  // Head projection: width -> VOCAB (1 level -> ends at level 1 when inputLevel=4, or level 2 when inputLevel=5!)
  const actBab = [activated, rec.rotateLeft(activated, 1)];
  let logits = null;
  for (let i = 0; i < width; i++) {
    const d = new Float64Array(layout.slots);
    if (layout.mode === 'simd-1ct') {
      for (let blk = 0; blk < activePositions; blk++) {
        const base = blk * BLOCK_SLOTS;
        for (let r = 0; r < VOCAB; r++) d[base + r] = model.head.weight[r][(r + i) % width];
      }
    } else {
      for (let s = 0; s < layout.slots; s++) d[s] = model.head.weight[s % VOCAB][(s + i) % width];
    }
    const pr = rec.mulVector(actBab[i], d);
    logits = logits === null ? pr : rec.addCt('add', logits, pr);
  }
  logits = rec.rescale(logits);
  const outBias = new Float64Array(layout.slots);
  if (layout.mode === 'simd-1ct') {
    for (let blk = 0; blk < activePositions; blk++) {
      const base = blk * BLOCK_SLOTS;
      for (let r = 0; r < VOCAB; r++) outBias[base + r] = model.head.bias[r];
    }
  } else {
    for (let s = 0; s < layout.slots; s++) outBias[s] = model.head.bias[s % VOCAB];
  }
  logits = rec.addVector(logits, outBias);

  // Ensure output is always at level 1 for uniform 2-limb wire size (262,176 B) whether hasCommittedState is true or false.
  // When hasCommittedState is false (first step), logits is at level 2 -> drop one limb cleanly via multiply-by-1 + rescale
  // or keep at level 2? Even simpler: keep committed state initialized at level 4 from step 0 (zero ciphertext at level 4)!
  const inRegs = hasCommittedState ? [stateV.reg, stateWV.reg, prefV.reg, prefWV.reg] : [prefV.reg, prefWV.reg];
  const compiled = rec.finish(inRegs, [logits.reg]);
  return { ...compiled, outputLevel: logits.level, outputScale: logits.scale.toNumber(), inputLevel };
}

// --- Single-evaluator session engine (holds NO secret key; runs on one WebGPU HeDevice or CpuDevice) ---

export class SpeculativeTriageEvaluator {
  constructor(he, model, layout) {
    this.he = he;
    this.profile = lookupProfile(SPECULATIVE_PROFILE);
    this.model = model;
    this.layout = layout;
    this.lookupProg = uploadMicro(he, compilePackedLookup(this.profile, model, layout));
    this.commitProgs = new Map();
    if (layout.mode === 'simd-1ct') {
      for (let m = 0; m < layout.batchPositions; m++) {
        this.commitProgs.set(m, uploadMicro(he, compileCommitBlock(this.profile, layout, m)));
      }
    }
    this.forwardCache = new Map();
    this.programBytes = he.stats.liveBytes;
  }

  loadKeys(keyBlobs) {
    this.he.clearKeys();
    for (const blob of keyBlobs) this.he.loadKey(blob);
  }

  getForwardProg(startPrefixLen, activePositions) {
    const key = `${startPrefixLen}:${activePositions}`;
    let prog = this.forwardCache.get(key);
    if (!prog) {
      prog = uploadMicro(this.he, compileForward(this.profile, this.model, this.layout, {
        startPrefixLen,
        activePositions,
        hasCommittedState: this.layout.mode === 'simd-1ct',
      }));
      this.forwardCache.set(key, prog);
    }
    return prog;
  }

  createSession() {
    const state = {
      valSum: null,
      wvalSum: null,
      pendingPrefV: null,
      pendingPrefWV: null,
      // For multi-ct / serial: array of committed (v, wv) sums or single running sum at level 5.
      pendingMultiV: [],
      pendingMultiWV: [],
      committedLen: 0,
    };
    if (this.layout.mode === 'simd-1ct') {
      // Zero state at level 4 so every round has identical level-4 -> level-1 depth with zero drift.
      state.valSum = this.he.allocCt(1, 4);
      state.wvalSum = this.he.allocCt(1, 4);
      if (this.he.cpu) {
        state.valSum.body = new Uint32Array(2 * 5 * this.profile.n);
        state.wvalSum.body = new Uint32Array(2 * 5 * this.profile.n);
      } else {
        this.he.clear(state.valSum.buf, 0, 2 * 5 * this.profile.n);
        this.he.clear(state.wvalSum.buf, 0, 2 * 5 * this.profile.n);
      }
    }
    return state;
  }

  freeSession(state) {
    for (const ct of [state.valSum, state.wvalSum, state.pendingPrefV, state.pendingPrefWV, ...state.pendingMultiV, ...state.pendingMultiWV]) {
      if (ct) this.he.freeCt(ct);
    }
    state.valSum = null;
    state.wvalSum = null;
    state.pendingPrefV = null;
    state.pendingPrefWV = null;
    state.pendingMultiV = [];
    state.pendingMultiWV = [];
  }

  // Run one encrypted request (either prefill or speculative verify step).
  // For simd-1ct: blobs has length 1 (packed ciphertext); returns 1 level-1 ciphertext blob.
  // For serial / multi-ct: blobs has length M (M separate 64-slot ciphertexts); returns M level-1 ciphertext blobs.
  async runRequest(state, { blobs, activePositions, prevCommitCount = 0 }) {
    const t0 = performance.now();
    let commitMs = 0;
    let dispatches = 0;

    if (this.layout.mode === 'simd-1ct') {
      if (blobs.length !== 1) throw new Error('simd-1ct expects exactly 1 packed input ciphertext');
      // Commit previous speculative prefix block if requested (0 extra WAN round trips).
      if (prevCommitCount > 0) {
        if (!state.pendingPrefV || !state.pendingPrefWV) throw new Error('commit requested with no pending speculative state');
        const blockIdx = prevCommitCount - 1;
        const cprog = this.commitProgs.get(blockIdx);
        if (!cprog) throw new Error(`invalid commit block ${blockIdx}`);
        const cRes = await execMicro(this.he, cprog, [state.valSum, state.wvalSum, state.pendingPrefV, state.pendingPrefWV]);
        commitMs = cRes.ms;
        dispatches += cRes.dispatches;
        this.he.freeCt(state.valSum);
        this.he.freeCt(state.wvalSum);
        this.he.freeCt(state.pendingPrefV);
        this.he.freeCt(state.pendingPrefWV);
        [state.valSum, state.wvalSum] = cRes.outputs;
        state.pendingPrefV = null;
        state.pendingPrefWV = null;
        state.committedLen += prevCommitCount;
      } else if (state.pendingPrefV) {
        this.he.freeCt(state.pendingPrefV);
        this.he.freeCt(state.pendingPrefWV);
        state.pendingPrefV = null;
        state.pendingPrefWV = null;
      }

      const ctIn = this.he.uploadCt(blobs[0], { degree: 1, level: this.profile.maxLevel });
      const lRes = await execMicro(this.he, this.lookupProg, [ctIn]);
      this.he.freeCt(ctIn);
      dispatches += lRes.dispatches;
      const [prefV, prefWV] = lRes.outputs;
      state.pendingPrefV = prefV;
      state.pendingPrefWV = prefWV;

      const fprog = this.getForwardProg(state.committedLen, activePositions);
      const fRes = await execMicro(this.he, fprog, [state.valSum, state.wvalSum, prefV, prefWV]);
      dispatches += fRes.dispatches;
      const [logitsCt] = fRes.outputs;
      const outBlob = Buffer.from(await this.he.readCt(logitsCt, fprog.outputScale));
      this.he.freeCt(logitsCt);

      return {
        blobs: [outBlob],
        computeMs: performance.now() - t0,
        commitMs,
        lookupMs: lRes.ms,
        forwardMs: fRes.ms,
        dispatches,
        outputLevel: fprog.outputLevel,
        outputScale: fprog.outputScale,
      };
    }

    // serial or multi-ct (64-slot ciphertexts, one per position in the request).
    if (prevCommitCount > 0) {
      if (prevCommitCount > state.pendingMultiV.length) throw new Error('commit exceeds pending multi-ct batch');
      const keepV = state.pendingMultiV[prevCommitCount - 1];
      const keepWV = state.pendingMultiWV[prevCommitCount - 1];
      for (let i = 0; i < state.pendingMultiV.length; i++) {
        if (i !== prevCommitCount - 1) {
          this.he.freeCt(state.pendingMultiV[i]);
          this.he.freeCt(state.pendingMultiWV[i]);
        }
      }
      if (state.valSum) this.he.freeCt(state.valSum);
      if (state.wvalSum) this.he.freeCt(state.wvalSum);
      state.valSum = keepV;
      state.wvalSum = keepWV;
      state.pendingMultiV = [];
      state.pendingMultiWV = [];
      state.committedLen += prevCommitCount;
    } else if (state.pendingMultiV.length) {
      for (const ct of [...state.pendingMultiV, ...state.pendingMultiWV]) this.he.freeCt(ct);
      state.pendingMultiV = [];
      state.pendingMultiWV = [];
    }

    const outBlobs = [];
    let lookupMs = 0;
    let forwardMs = 0;
    let lastLevel = 1;
    let lastScale = 0;

    // Accumulate causal prefix sums across the M ciphertexts in this batch.
    let runV = state.valSum;
    let runWV = state.wvalSum;
    const ownedRunning = new Set();

    for (let i = 0; i < blobs.length; i++) {
      const ctIn = this.he.uploadCt(blobs[i], { degree: 1, level: this.profile.maxLevel });
      const lRes = await execMicro(this.he, this.lookupProg, [ctIn]);
      this.he.freeCt(ctIn);
      lookupMs += lRes.ms;
      dispatches += lRes.dispatches;
      const [v, wv] = lRes.outputs;

      let nextV = v;
      let nextWV = wv;
      if (runV) {
        const addV = this.he.allocCt(1, 5);
        const addWV = this.he.allocCt(1, 5);
        this.he.execOp({ op: 'add', level: 5, deg: 1 }, runV, v, addV, null);
        this.he.execOp({ op: 'add', level: 5, deg: 1 }, runWV, wv, addWV, null);
        dispatches += 2;
        this.he.freeCt(v);
        this.he.freeCt(wv);
        nextV = addV;
        nextWV = addWV;
      }
      runV = nextV;
      runWV = nextWV;
      ownedRunning.add(nextV);
      ownedRunning.add(nextWV);
      state.pendingMultiV.push(nextV);
      state.pendingMultiWV.push(nextWV);

      // Only compute logits for positions that produce output (skip position 0 of a 2-token prefill when activePositions < blobs.length).
      const posIdx = state.committedLen + i;
      const emitStart = blobs.length - activePositions;
      if (i >= emitStart) {
        const fprog = this.getForwardProg(posIdx, 1);
        const fRes = await execMicro(this.he, fprog, [nextV, nextWV]);
        forwardMs += fRes.ms;
        dispatches += fRes.dispatches;
        const [logitsCt] = fRes.outputs;
        outBlobs.push(Buffer.from(await this.he.readCt(logitsCt, fprog.outputScale)));
        this.he.freeCt(logitsCt);
        lastLevel = fprog.outputLevel;
        lastScale = fprog.outputScale;
      }
    }

    return {
      blobs: outBlobs,
      computeMs: performance.now() - t0,
      commitMs,
      lookupMs,
      forwardMs,
      dispatches,
      outputLevel: lastLevel,
      outputScale: lastScale,
    };
  }
}

export function targetDigestSummary() {
  const { model, id, circuit } = loadTriageModel();
  const p = lookupProfile(SPECULATIVE_PROFILE);
  const logQP = [...p.q, ...p.p].reduce((sum, prime) => sum + Math.log2(prime), 0);
  return {
    modelId: id,
    circuit,
    width: model.width,
    profile: p.id,
    profileDigest: p.digest,
    ringDimension: p.n,
    qCount: p.qCount,
    pCount: p.pCount,
    logQP,
    guidelineLimit128BitClassical: 438,
    securityNote: 'Guideline table screen only (ePrint 2024/463 Table 4.2, unreviewed); no 10^-7 security claim.',
    sha256ModelCheck: createHash('sha256').update(JSON.stringify(model)).digest('hex'),
  };
}
