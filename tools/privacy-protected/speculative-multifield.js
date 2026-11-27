// Single-evaluator encrypted speculative drafting and control suite for the 8-field (width = 16)
// support ticket routing model (multifield-weights.json, research-triage-n14-u32).
//
// Implements five execution modes on one WebGPU (or CPU RNS) evaluator:
//   - serial-opt:         optimized 1-token serial decode (4 cold keys, level-5 inputs, 1-ct multi-hot
//                         prefill, 1-level folded quadratic activation, level-1 outputs)
//   - fixed-batch-simd:   equally packed fixed-schedule control packing B independent tickets in parallel
//                         into 1 ciphertext (4 cold keys, level-5 inputs, 0 rejections, 0 rollback,
//                         0 acceptance-length side channel)
//   - simd-1ct-spec:      packed single-ticket causal speculative verification (1 ct up/down, explicit
//                         commit/rollback GPU pass, leaks prevCommitBlockIdx & committedLen to evaluator)
//   - simd-1ct-oblivious: oblivious acceptance-length hiding (level-6 multi-hot ct_commit + level-5
//                         ct_invL + level-3 ct_posBias -> evaluator never sees prevCommitCount,
//                         committedLen, field index, or activePositions; supports variable or fixed rounds)

import { createHash } from 'node:crypto';
import { BigFloat } from './ckks/bigfloat.js';
import { encodeCompact } from './ckks/encoder.js';
import { encrypt, galoisKey, relinearizationKey } from './ckks/keys.js';
import { lookupProfile, scaleOf } from './ckks/params.js';
import { bigMod, galoisElement, modInvGaloisElement } from './ckks/ring.js';
import {
  MULTIFIELD_CONTEXT,
  MULTIFIELD_GENERATED,
  MULTIFIELD_PROMPT_LEN,
  MULTIFIELD_TASK_ID,
  MULTIFIELD_WORDS,
  multifieldCases,
  multifieldTaskDigest,
} from './multifield-triage-task.js';
import {
  loadMultifieldModel,
  multifieldActivations,
  trainMultifieldModel,
} from './multifield-triage-model.js';
import { QUADRATIC_TERM, argmax } from './triage-model.js';
import { prepareProgramBlob } from './webgpu/rns-tables.js';

export const MULTIFIELD_PROFILE = 'research-triage-n14-u32';
export const BLOCK_SLOTS = 128;
const VOCAB = MULTIFIELD_WORDS.length; // 32
const BASE_ROTATIONS = [1, 8, 16];
const SQRT_QUADRATIC = Math.sqrt(QUADRATIC_TERM);
const LINEAR_SHIFT = 0.5 / SQRT_QUADRATIC;

// Valid slot spans inside each 128-slot block for width = 16, VOCAB = 32, BSGS b = 8:
//   head (g in 0..1, i in 0..7) reads act[0..46] -> 47 slots
//   hidden (g in 0..1, i in 0..7) reads pooled[0..61] -> 62 slots
//   lookup (g in 0..3, i in 0..7) reads ctIn[0..92] < 96 (3 copies of 32-slot one-hot, [96..127] = 0)
const HEAD_OUT_SLOTS = VOCAB; // 32 (0..31)
const HIDDEN_OUT_SLOTS = 47; // 0..46
const LOOKUP_OUT_SLOTS = 62; // 0..61

function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

export function multifieldLayout({ mode, draftLength = 0, batchTickets = 1 }) {
  const valid = ['serial-opt', 'fixed-batch-simd', 'simd-1ct-spec', 'simd-1ct-oblivious'];
  if (!valid.includes(mode)) throw new Error(`unknown multifield mode ${JSON.stringify(mode)}`);
  const p = lookupProfile(MULTIFIELD_PROFILE);

  if (mode === 'serial-opt') {
    const galois = BASE_ROTATIONS.map((r) => galoisElement(r, p.logN));
    return {
      mode,
      draftLength: 0,
      batchTickets: 1,
      batchPositions: 1,
      blocks: 1,
      blockSlots: 64,
      logSlots: 6,
      slots: 64,
      inputLevel: 5,
      baseRotations: [...BASE_ROTATIONS],
      rightShiftDistances: [],
      galois,
      keyCount: 1 + galois.length,
    };
  }

  if (mode === 'fixed-batch-simd') {
    if (!Number.isInteger(batchTickets) || batchTickets < 1 || (batchTickets & (batchTickets - 1)) !== 0) {
      throw new Error(`fixed-batch-simd batchTickets must be a power of 2, got ${batchTickets}`);
    }
    const blocks = batchTickets;
    const slots = blocks * BLOCK_SLOTS;
    const logSlots = Math.round(Math.log2(slots));
    if (slots > p.n / 2) throw new Error(`batchTickets=${batchTickets} exceeds N/2=${p.n / 2}`);
    // Zero cross-block communication: only base rotations [1, 8, 16] are needed.
    const galois = BASE_ROTATIONS.map((r) => galoisElement(r, p.logN));
    return {
      mode,
      draftLength: 0,
      batchTickets,
      batchPositions: batchTickets,
      blocks,
      blockSlots: BLOCK_SLOTS,
      logSlots,
      slots,
      inputLevel: 5,
      baseRotations: [...BASE_ROTATIONS],
      rightShiftDistances: [],
      galois,
      keyCount: 1 + galois.length,
    };
  }

  // simd-1ct-spec or simd-1ct-oblivious: causal prefix scan over batchPositions = draftLength + 1.
  const batchPositions = draftLength + 1;
  // Zero-padded Hillis-Steele causal scan needs blocks >= 2 * batchPositions so right shifts never wrap.
  const blocks = Math.max(4, nextPow2(2 * batchPositions));
  const slots = blocks * BLOCK_SLOTS;
  const logSlots = Math.round(Math.log2(slots));
  if (slots > p.n / 2) {
    throw new Error(`packed batch (${batchPositions} positions, ${slots} slots) exceeds N/2=${p.n / 2}`);
  }
  const rightShiftDistances = [];
  if (mode === 'simd-1ct-spec') {
    // Commit broadcast uses all power-of-2 right shifts up to slots/2.
    for (let d = BLOCK_SLOTS; d < slots; d <<= 1) rightShiftDistances.push(d);
  } else {
    // Oblivious mode broadcasts ct_commit via multi-block packing (0 commit rotations!);
    // only causal Hillis-Steele scan shifts stepBlocks < batchPositions are needed!
    for (let stepBlocks = 1; stepBlocks < batchPositions; stepBlocks <<= 1) {
      rightShiftDistances.push(stepBlocks * BLOCK_SLOTS);
    }
  }
  const galois = [
    ...BASE_ROTATIONS.map((r) => galoisElement(r, p.logN)),
    ...rightShiftDistances.map((d) => modInvGaloisElement(galoisElement(d, p.logN), p.logN)),
  ];
  return {
    mode,
    draftLength,
    batchTickets: 1,
    batchPositions,
    blocks,
    blockSlots: BLOCK_SLOTS,
    logSlots,
    slots,
    inputLevel: 6,
    baseRotations: [...BASE_ROTATIONS],
    rightShiftDistances,
    galois,
    keyCount: 1 + galois.length,
  };
}

export function generateMultifieldKeys(sk, layout) {
  const keys = [relinearizationKey(sk)];
  for (const gal of layout.galois) keys.push(galoisKey(sk, gal));
  return keys;
}

// --- Slot packing & unpacking helpers ---

function addMultiHotToBlock(vec, base, tokens, copies) {
  for (const tok of tokens) {
    for (let c = 0; c < copies; c++) vec[base + c * VOCAB + tok] += 1;
  }
}

// Pack a single token or multi-hot token list for serial-opt (64 slots, 2 copies of 32-slot histogram).
export function packSerialMultiHot(tokens) {
  const vec = new Float64Array(64);
  addMultiHotToBlock(vec, 0, tokens, 2);
  return vec;
}

// Pack B independent token lists (each list is either [p0..p3] for prefill or [tok] for decode) for fixed-batch-simd.
export function packFixedBatchMultiHot(tokenLists, layout) {
  if (tokenLists.length > layout.batchTickets) {
    throw new Error(`ticket batch ${tokenLists.length} exceeds layout batchTickets ${layout.batchTickets}`);
  }
  const vec = new Float64Array(layout.slots);
  for (let b = 0; b < tokenLists.length; b++) {
    addMultiHotToBlock(vec, b * BLOCK_SLOTS, tokenLists[b], 3);
  }
  return vec;
}

// Pack causal positions for simd-1ct-spec / simd-1ct-oblivious:
// Each element of positionTokenLists is an array of token IDs (e.g., [p0, p1, p2, p3] in block 0 for prefill,
// or [tok] in each block for speculative decode). Trailing blocks [len .. blocks-1] are exact zeros.
export function packCausalPositions(positionTokenLists, layout) {
  if (positionTokenLists.length > layout.batchPositions) {
    throw new Error(`causal batch ${positionTokenLists.length} exceeds capacity ${layout.batchPositions}`);
  }
  const vec = new Float64Array(layout.slots);
  for (let p = 0; p < positionTokenLists.length; p++) {
    addMultiHotToBlock(vec, p * BLOCK_SLOTS, positionTokenLists[p], 3);
  }
  return vec;
}

// Pack oblivious ct_commit: multi-hot sum of newly committed tokens repeated across ALL blocks of layout
// so lookupNoScan(ct_commit) produces the committed embedding delta already broadcast across every block at level 5.
export function packObliviousCommit(committedTokens, layout) {
  const vec = new Float64Array(layout.slots);
  if (committedTokens.length === 0) return vec;
  for (let blk = 0; blk < layout.blocks; blk++) {
    addMultiHotToBlock(vec, blk * BLOCK_SLOTS, committedTokens, 3);
  }
  return vec;
}

// Pack oblivious ct_invL (level 5, scale = q[5]): in block p in [0..batchPositions-1], slots [0..61] hold 1 / L_p.
export function packObliviousInvL(committedLenAfterCommit, batchPositions, layout) {
  const vec = new Float64Array(layout.slots);
  for (let p = 0; p < batchPositions; p++) {
    const L = Math.max(1, committedLenAfterCommit + p + 1);
    const inv = 1 / L;
    const base = p * BLOCK_SLOTS;
    for (let r = 0; r < LOOKUP_OUT_SLOTS; r++) vec[base + r] = inv;
  }
  return vec;
}

// Pack oblivious ct_posBias (level 3, scale = 2^31): in block p in [0..batchPositions-1],
// slots [0..46] hold SQRT_QUADRATIC * model.posBias[field_p][r % width].
export function packObliviousPosBias(model, committedLenAfterCommit, batchPositions, layout) {
  const vec = new Float64Array(layout.slots);
  const width = model.width;
  for (let p = 0; p < batchPositions; p++) {
    const L = committedLenAfterCommit + p + 1;
    const field = Math.min(Math.max(L - MULTIFIELD_PROMPT_LEN, 0), MULTIFIELD_GENERATED - 1);
    const pb = model.posBias[field];
    const base = p * BLOCK_SLOTS;
    for (let r = 0; r < HIDDEN_OUT_SLOTS; r++) vec[base + r] = SQRT_QUADRATIC * pb[r % width];
  }
  return vec;
}

export function sealAtScale(sk, values, level, scaleNum, logSlots) {
  const compact = encodeCompact(sk.p, values, scaleOf(scaleNum), level, logSlots);
  return encrypt(sk, compact, level, scaleNum, undefined, logSlots);
}

export function unpackMultifieldLogits(decrypted, count, layout) {
  if (layout.mode === 'serial-opt') return [decrypted.slice(0, VOCAB)];
  const out = [];
  for (let p = 0; p < count; p++) {
    const base = p * BLOCK_SLOTS;
    out.push(decrypted.slice(base, base + VOCAB));
  }
  return out;
}

// --- Independent train-only local drafters (zero holdout access) ---

export function createMultifieldDrafters(targetModel) {
  // 1. High-agreement non-identical drafter: exact float64 softmax + tanh-GELU on target weights.
  const normalFloat = {
    id: 'normal-float64',
    kind: 'real-local-drafter',
    description: 'Exact float64 softmax+tanh-GELU model (non-HE activation & attention)',
    nextToken: (prefix) => argmax(multifieldActivations(targetModel, prefix, false).logits),
  };

  // 2. Strong independent local model: width=8 trained strictly on train split (380 cases).
  const strongModel = trainMultifieldModel({ width: 8, epochs: 130, seed: 314159, rate: 0.04, approxProb: 0.0 });
  const localStrong = {
    id: 'local-w8-strong',
    kind: 'real-local-drafter',
    description: 'Independent width-8 local model trained strictly on train split (zero holdout or target-weight access)',
    nextToken: (prefix) => argmax(multifieldActivations(strongModel, prefix, false).logits),
  };

  // 3. Medium independent local model: width=4 trained strictly on train split.
  const midModel = trainMultifieldModel({ width: 4, epochs: 95, seed: 271828, rate: 0.04, approxProb: 0.0 });
  const localMid = {
    id: 'local-w4-mid',
    kind: 'real-local-drafter',
    description: 'Independent width-4 local model trained strictly on train split (regular mid-draft rejections)',
    nextToken: (prefix) => argmax(multifieldActivations(midModel, prefix, false).logits),
  };

  // 4. Weak independent local model: width=2 bottleneck trained strictly on train split.
  const weakModel = trainMultifieldModel({ width: 2, epochs: 70, seed: 161803, rate: 0.035, approxProb: 0.0 });
  const localWeak = {
    id: 'local-w2-weak',
    kind: 'real-local-drafter',
    description: 'Independent width-2 local bottleneck trained strictly on train split (heavy mid-draft rejections)',
    nextToken: (prefix) => argmax(multifieldActivations(weakModel, prefix, false).logits),
  };

  // 5. Theoretical upper-bound ceiling (NOT a deployable local drafter; alpha = 1.0 reference only).
  const ceiling = {
    id: 'ceiling-matched',
    kind: 'theoretical-ceiling',
    description: 'Upper-bound ceiling (alpha=1.0 exact match with HE target; not a deployable local drafter)',
    nextToken: (prefix) => argmax(multifieldActivations(targetModel, prefix, true).logits),
  };

  return { normalFloat, localStrong, localMid, localWeak, ceiling };
}

export function proposeMultifieldDraft(drafter, committedPrefix, count) {
  const prefix = [...committedPrefix];
  const draft = [];
  for (let i = 0; i < count; i++) {
    const tok = drafter.nextToken(prefix);
    draft.push(tok);
    prefix.push(tok);
  }
  return draft;
}

// --- Flat RNS micro-program recorder ---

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
  const blobBuf = he.cpu ? compiled.blob : he.upload(prepareProgramBlob(compiled.program, compiled.blob.slice()), 'mf-const');
  return { ...compiled, blobBuf };
}

// --- BSGS linear layer helpers for width = 16, VOCAB = 32 ---

function foldedEmbeddingMatrix(model) {
  // E[j][tok] = (1 + keys[tok]) * values[tok][j]  (shape: width x VOCAB)
  return Array.from({ length: model.width }, (_, j) => (
    model.values.map((row, tok) => (1 + model.keys[tok]) * row[j])
  ));
}

// Lookup: VOCAB (32) -> width (16) using BSGS b = 8, g in 0..3 (7 baby + 3 giant rotations).
function emitLookup(rec, ctIn, E, layout, { causalScan = false }) {
  const width = E.length;
  const bab = [ctIn];
  for (let i = 1; i < 8; i++) bab.push(rec.rotateLeft(bab[i - 1], 1));

  let acc = null;
  for (let g = 0; g < 4; g++) {
    let inner = null;
    for (let i = 0; i < 8; i++) {
      const k = g * 8 + i;
      const d = new Float64Array(layout.slots);
      if (layout.mode === 'serial-opt') {
        for (let s = 0; s < layout.slots; s++) {
          const src = (((s - 8 * g) % layout.slots) + layout.slots) % layout.slots;
          d[s] = E[src % width][(src + k) % VOCAB];
        }
      } else {
        for (let blk = 0; blk < layout.blocks; blk++) {
          const base = blk * BLOCK_SLOTS;
          for (let r = 0; r < LOOKUP_OUT_SLOTS; r++) {
            d[base + r + 8 * g] = E[r % width][(r + k) % VOCAB];
          }
        }
      }
      const pr = rec.mulVector(bab[i], d);
      inner = inner === null ? pr : rec.addCt('add', inner, pr);
    }
    inner = rec.rescale(inner);
    const rot = g === 0 ? inner : rec.rotateLeft(inner, 8 * g);
    acc = acc === null ? rot : rec.addCt('add', acc, rot);
  }

  if (causalScan) {
    for (let stepBlocks = 1; stepBlocks < layout.batchPositions; stepBlocks <<= 1) {
      acc = rec.addCt('add', acc, rec.rotateRight(acc, stepBlocks * BLOCK_SLOTS));
    }
  }
  return acc;
}

// Hidden: width (16) -> width (16) using BSGS b = 8, g in 0..1 (7 baby + 1 giant rotation).
function emitHidden(rec, ctPool, model, layout, { activeBlocks, blockScaleFn, blockBiasFn }) {
  const width = model.width;
  const bab = [ctPool];
  for (let i = 1; i < 8; i++) bab.push(rec.rotateLeft(bab[i - 1], 1));

  let acc = null;
  for (let g = 0; g < 2; g++) {
    let inner = null;
    for (let i = 0; i < 8; i++) {
      const k = g * 8 + i;
      const d = new Float64Array(layout.slots);
      if (layout.mode === 'serial-opt') {
        const mult = blockScaleFn(0);
        for (let s = 0; s < layout.slots; s++) {
          const src = (((s - 8 * g) % layout.slots) + layout.slots) % layout.slots;
          d[s] = model.hidden.weight[src % width][(src + k) % width] * mult;
        }
      } else {
        for (let blk = 0; blk < activeBlocks; blk++) {
          const mult = blockScaleFn(blk);
          const base = blk * BLOCK_SLOTS;
          for (let r = 0; r < HIDDEN_OUT_SLOTS; r++) {
            d[base + r + 8 * g] = model.hidden.weight[r % width][(r + k) % width] * mult;
          }
        }
      }
      const pr = rec.mulVector(bab[i], d);
      inner = inner === null ? pr : rec.addCt('add', inner, pr);
    }
    inner = rec.rescale(inner);
    const rot = g === 0 ? inner : rec.rotateLeft(inner, 8 * g);
    acc = acc === null ? rot : rec.addCt('add', acc, rot);
  }

  const bias = new Float64Array(layout.slots);
  if (layout.mode === 'serial-opt') {
    for (let s = 0; s < layout.slots; s++) bias[s] = blockBiasFn(0, s % width);
  } else {
    for (let blk = 0; blk < activeBlocks; blk++) {
      const base = blk * BLOCK_SLOTS;
      for (let r = 0; r < HIDDEN_OUT_SLOTS; r++) bias[base + r] = blockBiasFn(blk, r % width);
    }
  }
  return rec.addVector(acc, bias);
}

// Head: width (16) -> VOCAB (32) using BSGS b = 8, g in 0..1 (7 baby + 1 giant rotation).
function emitHead(rec, ctAct, model, layout, activeBlocks) {
  const width = model.width;
  const bab = [ctAct];
  for (let i = 1; i < 8; i++) bab.push(rec.rotateLeft(bab[i - 1], 1));

  let acc = null;
  for (let g = 0; g < 2; g++) {
    let inner = null;
    for (let i = 0; i < 8; i++) {
      const k = g * 8 + i;
      const d = new Float64Array(layout.slots);
      if (layout.mode === 'serial-opt') {
        for (let s = 0; s < layout.slots; s++) {
          const src = (((s - 8 * g) % layout.slots) + layout.slots) % layout.slots;
          d[s] = model.head.weight[src % VOCAB][(src + k) % width];
        }
      } else {
        for (let blk = 0; blk < activeBlocks; blk++) {
          const base = blk * BLOCK_SLOTS;
          for (let r = 0; r < HEAD_OUT_SLOTS; r++) {
            d[base + r + 8 * g] = model.head.weight[r][(r + k) % width];
          }
        }
      }
      const pr = rec.mulVector(bab[i], d);
      inner = inner === null ? pr : rec.addCt('add', inner, pr);
    }
    inner = rec.rescale(inner);
    const rot = g === 0 ? inner : rec.rotateLeft(inner, 8 * g);
    acc = acc === null ? rot : rec.addCt('add', acc, rot);
  }

  const bias = new Float64Array(layout.slots);
  if (layout.mode === 'serial-opt') {
    for (let s = 0; s < layout.slots; s++) bias[s] = model.head.bias[s % VOCAB];
  } else {
    for (let blk = 0; blk < activeBlocks; blk++) {
      const base = blk * BLOCK_SLOTS;
      for (let r = 0; r < HEAD_OUT_SLOTS; r++) bias[base + r] = model.head.bias[r];
    }
  }
  return rec.addVector(acc, bias);
}

// --- Program compilers for all 4 modes ---

function compileLookupProg(profile, model, layout, { causalScan }) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const ctIn = rec.input(layout.inputLevel, scale0);
  const E = foldedEmbeddingMatrix(model);
  const out = emitLookup(rec, ctIn, E, layout, { causalScan });
  return rec.finish([ctIn.reg], [out.reg]);
}

// Non-oblivious commit/rollback for simd-1ct-spec: extracts block `blockIdx` from level-5 prefE,
// masks (level 5 -> level 4), broadcasts across all blocks, and adds to level-4 state.eSum.
function compileSpecCommitBlock(profile, layout, blockIdx) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const stateE = rec.input(4, scale0);
  const prefE = rec.input(5, scale0);

  const mask = new Float64Array(layout.slots);
  const base = blockIdx * BLOCK_SLOTS;
  for (let r = 0; r < LOOKUP_OUT_SLOTS; r++) mask[base + r] = 1;

  let cur = rec.rescale(rec.mulVector(prefE, mask)); // level 5 -> level 4
  for (let d = BLOCK_SLOTS; d < layout.slots; d <<= 1) {
    cur = rec.addCt('add', cur, rec.rotateRight(cur, d));
  }
  const nextState = rec.addCt('add', stateE, cur);
  return rec.finish([stateE.reg, prefE.reg], [nextState.reg]);
}

// Forward pass for serial-opt, fixed-batch-simd, and simd-1ct-spec:
//   stateE (level 4) + curE (level 4 or 5) -> totalE (level 4)
//   -> hidden (4 -> 3, with SQRT_QUADRATIC / L and posBias folded)
//   -> folded quadratic (3 -> 2)
//   -> head (2 -> 1, exact 2-limb output!)
function compileKnownScheduleForward(profile, model, layout, { curLevel, blockLens, blockFields, updateState }) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const stateE = rec.input(4, scale0);
  const curE = rec.input(curLevel, scale0);
  const totalE = rec.addCt('add', stateE, curE); // level 4

  const activeBlocks = blockLens.length;
  const uTilde = emitHidden(rec, totalE, model, layout, {
    activeBlocks,
    blockScaleFn: (blk) => SQRT_QUADRATIC / blockLens[blk],
    blockBiasFn: (blk, j) => SQRT_QUADRATIC * (model.hidden.bias[j] + model.posBias[blockFields[blk]][j]),
  }); // level 3

  const factor = rec.addScalar(uTilde, LINEAR_SHIFT);
  const act = rec.mulRelinRescale(uTilde, factor); // level 2
  const logits = emitHead(rec, act, model, layout, activeBlocks); // level 1

  const outputs = updateState ? [totalE.reg, logits.reg] : [logits.reg];
  const compiled = rec.finish([stateE.reg, curE.reg], outputs);
  return { ...compiled, outputLevel: logits.level, outputScale: logits.scale.toNumber() };
}

// Oblivious Round 0 (prefill + optional draft): L_p = 4 + p, field_p = p are public task constants.
// Takes level-5 prefE -> hidden (5 -> 4, unscaled) -> 2-level quadratic (4 -> 2) -> head (2 -> 1)!
// Zero extra ciphertexts needed on Round 0!
function compileObliviousPrefillForward(profile, model, layout) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const prefE = rec.input(5, scale0);
  const activeBlocks = layout.batchPositions;

  const u = emitHidden(rec, prefE, model, layout, {
    activeBlocks,
    blockScaleFn: (blk) => 1 / (MULTIFIELD_PROMPT_LEN + blk),
    blockBiasFn: (blk, j) => {
      const f = Math.min(blk, MULTIFIELD_GENERATED - 1);
      return model.hidden.bias[j] + model.posBias[f][j];
    },
  }); // level 4

  const factor = rec.addScalar(rec.rescale(rec.mulScalar(u, QUADRATIC_TERM)), 0.5); // level 3
  const act = rec.mulRelinRescale(u, factor); // level 2
  const logits = emitHead(rec, act, model, layout, activeBlocks); // level 1
  const compiled = rec.finish([prefE.reg], [logits.reg]);
  return { ...compiled, outputLevel: logits.level, outputScale: logits.scale.toNumber() };
}

// Oblivious Decode Round (r >= 1): Evaluator NEVER observes prevCommitCount, committedLen, field, or activePositions!
// Inputs:
//   stateE (level 5, scale 2^31)
//   ctCommitDelta (level 5, scale 2^31) = lookupNoScan(ct_commit)
//   prefE (level 5, scale 2^31)         = lookupScan(ct_batch)
//   ctInvL (level 5, scale q[5])        = requester-encrypted 1 / L_p in slots [0..61] of each block
//   ctPosBias (level 3, scale 2^31)     = requester-encrypted SQRT_QUADRATIC * posBias[field_p] in slots [0..46]
// Outputs:
//   nextStateE (level 5, scale 2^31)    = stateE + ctCommitDelta (zero level drift!)
//   logits (level 1, scale (2^31)^2 / q[3])
function compileObliviousDecodeForward(profile, model, layout) {
  const rec = new MicroRecorder(profile, layout.logSlots);
  const scale0 = scaleOf(2 ** profile.logScale);
  const stateE = rec.input(5, scale0);
  const commitDelta = rec.input(5, scale0);
  const prefE = rec.input(5, scale0);
  const ctInvL = rec.input(5, scaleOf(profile.q[5]));
  const ctPosBias = rec.input(3, scale0);

  const nextStateE = rec.addCt('add', stateE, commitDelta); // level 5
  const totalE = rec.addCt('add', nextStateE, prefE); // level 5
  const scaledPool = rec.mulRelinRescale(totalE, ctInvL); // level 4, scale = scale0 * q[5] / q[5] = scale0

  const activeBlocks = layout.batchPositions;
  const h = emitHidden(rec, scaledPool, model, layout, {
    activeBlocks,
    blockScaleFn: () => SQRT_QUADRATIC,
    blockBiasFn: (_, j) => SQRT_QUADRATIC * model.hidden.bias[j],
  }); // level 3, scale0

  const uTilde = rec.addCt('add', h, ctPosBias); // level 3, scale0
  const factor = rec.addScalar(uTilde, LINEAR_SHIFT); // level 3, scale0
  const act = rec.mulRelinRescale(uTilde, factor); // level 2, scale = scale0^2 / q[3]
  const logits = emitHead(rec, act, model, layout, activeBlocks); // level 1

  const compiled = rec.finish(
    [stateE.reg, commitDelta.reg, prefE.reg, ctInvL.reg, ctPosBias.reg],
    [nextStateE.reg, logits.reg],
  );
  return { ...compiled, outputLevel: logits.level, outputScale: logits.scale.toNumber() };
}

// --- Single-evaluator engine (zero secret keys) ---

export class MultifieldEvaluator {
  constructor(he, model, layout) {
    this.he = he;
    this.profile = lookupProfile(MULTIFIELD_PROFILE);
    this.model = model;
    this.layout = layout;
    this.forwardCache = new Map();
    this.commitProgs = new Map();

    const causal = layout.mode === 'simd-1ct-spec' || layout.mode === 'simd-1ct-oblivious';
    this.lookupProg = uploadMicro(he, compileLookupProg(this.profile, model, layout, { causalScan: causal }));

    if (layout.mode === 'simd-1ct-spec') {
      for (let m = 0; m < layout.batchPositions; m++) {
        this.commitProgs.set(m, uploadMicro(he, compileSpecCommitBlock(this.profile, layout, m)));
      }
    }
    if (layout.mode === 'simd-1ct-oblivious') {
      this.commitLookupProg = uploadMicro(he, compileLookupProg(this.profile, model, layout, { causalScan: false }));
      this.obliviousPrefillProg = uploadMicro(he, compileObliviousPrefillForward(this.profile, model, layout));
      this.obliviousDecodeProg = uploadMicro(he, compileObliviousDecodeForward(this.profile, model, layout));
    }

    this.programBytes = he.stats.liveBytes;
  }

  loadKeys(keyBlobs) {
    this.he.clearKeys();
    for (const blob of keyBlobs) this.he.loadKey(blob);
  }

  getKnownForwardProg({ curLevel, blockLens, blockFields, updateState }) {
    const key = `${curLevel}|${blockLens.join(',')}|${blockFields.join(',')}|${updateState ? 1 : 0}`;
    let prog = this.forwardCache.get(key);
    if (!prog) {
      prog = uploadMicro(this.he, compileKnownScheduleForward(this.profile, this.model, this.layout, {
        curLevel,
        blockLens,
        blockFields,
        updateState,
      }));
      this.forwardCache.set(key, prog);
    }
    return prog;
  }

  createSession() {
    const stateLevel = this.layout.mode === 'simd-1ct-oblivious' ? 5 : 4;
    const eSum = this.he.allocCt(1, stateLevel);
    const words = 2 * (stateLevel + 1) * this.profile.n;
    if (this.he.cpu) eSum.body = new Uint32Array(words);
    else this.he.clear(eSum.buf, 0, words);
    return {
      eSum,
      pendingPrefE: null,
      committedLen: 0,
      roundIdx: 0,
    };
  }

  freeSession(state) {
    for (const ct of [state.eSum, state.pendingPrefE]) {
      if (ct) this.he.freeCt(ct);
    }
    state.eSum = null;
    state.pendingPrefE = null;
  }

  async runRequest(state, { blobs, fields = {} }) {
    const t0 = performance.now();
    let commitMs = 0;
    let lookupMs = 0;
    let forwardMs = 0;
    let dispatches = 0;

    if (this.layout.mode === 'serial-opt' || this.layout.mode === 'fixed-batch-simd') {
      if (blobs.length !== 1) throw new Error(`${this.layout.mode} expects 1 input ciphertext`);
      const stepTokens = fields.stepTokens ?? 1;
      const activeBlocks = this.layout.mode === 'serial-opt' ? 1 : this.layout.batchTickets;
      const nextLen = state.committedLen + stepTokens;
      const fieldIdx = Math.min(Math.max(nextLen - MULTIFIELD_PROMPT_LEN, 0), MULTIFIELD_GENERATED - 1);

      const ctIn = this.he.uploadCt(blobs[0], { degree: 1, level: 5 });
      const lRes = await execMicro(this.he, this.lookupProg, [ctIn]);
      this.he.freeCt(ctIn);
      lookupMs = lRes.ms;
      dispatches += lRes.dispatches;
      const [curE] = lRes.outputs; // level 4

      const fprog = this.getKnownForwardProg({
        curLevel: 4,
        blockLens: Array(activeBlocks).fill(nextLen),
        blockFields: Array(activeBlocks).fill(fieldIdx),
        updateState: true,
      });
      const fRes = await execMicro(this.he, fprog, [state.eSum, curE]);
      this.he.freeCt(state.eSum);
      this.he.freeCt(curE);
      forwardMs = fRes.ms;
      dispatches += fRes.dispatches;
      const [nextStateE, logitsCt] = fRes.outputs;
      state.eSum = nextStateE;
      state.committedLen = nextLen;
      state.roundIdx++;

      const outBlob = Buffer.from(await this.he.readCt(logitsCt, fprog.outputScale));
      this.he.freeCt(logitsCt);
      return {
        blobs: [outBlob],
        computeMs: performance.now() - t0,
        commitMs: 0,
        lookupMs,
        forwardMs,
        dispatches,
        outputLevel: fprog.outputLevel,
        outputScale: fprog.outputScale,
      };
    }

    if (this.layout.mode === 'simd-1ct-spec') {
      if (blobs.length !== 1) throw new Error('simd-1ct-spec expects 1 packed input ciphertext');
      const { activePositions, prevCommitBlockIdx = -1, prevCommitTokens = 0, block0Tokens = 1 } = fields;

      // Explicit rollback/commit of previous round's accepted prefix block.
      if (prevCommitBlockIdx >= 0) {
        if (!state.pendingPrefE) throw new Error('commit requested without pending speculative state');
        const cprog = this.commitProgs.get(prevCommitBlockIdx);
        if (!cprog) throw new Error(`invalid commit block index ${prevCommitBlockIdx}`);
        const cRes = await execMicro(this.he, cprog, [state.eSum, state.pendingPrefE]);
        commitMs = cRes.ms;
        dispatches += cRes.dispatches;
        this.he.freeCt(state.eSum);
        this.he.freeCt(state.pendingPrefE);
        [state.eSum] = cRes.outputs;
        state.pendingPrefE = null;
        state.committedLen += prevCommitTokens;
      } else if (state.pendingPrefE) {
        this.he.freeCt(state.pendingPrefE);
        state.pendingPrefE = null;
      }

      const ctIn = this.he.uploadCt(blobs[0], { degree: 1, level: 6 });
      const lRes = await execMicro(this.he, this.lookupProg, [ctIn]);
      this.he.freeCt(ctIn);
      lookupMs = lRes.ms;
      dispatches += lRes.dispatches;
      const [prefE] = lRes.outputs; // level 5
      state.pendingPrefE = prefE;

      const blockLens = Array.from({ length: activePositions }, (_, p) => state.committedLen + block0Tokens + p);
      const blockFields = blockLens.map((L) => Math.min(Math.max(L - MULTIFIELD_PROMPT_LEN, 0), MULTIFIELD_GENERATED - 1));
      const fprog = this.getKnownForwardProg({
        curLevel: 5,
        blockLens,
        blockFields,
        updateState: false,
      });
      const fRes = await execMicro(this.he, fprog, [state.eSum, prefE]);
      forwardMs = fRes.ms;
      dispatches += fRes.dispatches;
      const [logitsCt] = fRes.outputs;
      state.roundIdx++;

      const outBlob = Buffer.from(await this.he.readCt(logitsCt, fprog.outputScale));
      this.he.freeCt(logitsCt);
      return {
        blobs: [outBlob],
        computeMs: performance.now() - t0,
        commitMs,
        lookupMs,
        forwardMs,
        dispatches,
        outputLevel: fprog.outputLevel,
        outputScale: fprog.outputScale,
      };
    }

    // simd-1ct-oblivious: ZERO secret-dependent metadata in fields!
    if (state.roundIdx === 0) {
      if (blobs.length !== 1) throw new Error('simd-1ct-oblivious round 0 expects 1 packed prefill+draft ciphertext');
      const ctIn = this.he.uploadCt(blobs[0], { degree: 1, level: 6 });
      const lRes = await execMicro(this.he, this.lookupProg, [ctIn]);
      this.he.freeCt(ctIn);
      lookupMs = lRes.ms;
      dispatches += lRes.dispatches;
      const [prefE] = lRes.outputs; // level 5

      const fRes = await execMicro(this.he, this.obliviousPrefillProg, [prefE]);
      this.he.freeCt(prefE);
      forwardMs = fRes.ms;
      dispatches += fRes.dispatches;
      const [logitsCt] = fRes.outputs;
      state.roundIdx++;

      const outBlob = Buffer.from(await this.he.readCt(logitsCt, this.obliviousPrefillProg.outputScale));
      this.he.freeCt(logitsCt);
      return {
        blobs: [outBlob],
        computeMs: performance.now() - t0,
        commitMs: 0,
        lookupMs,
        forwardMs,
        dispatches,
        outputLevel: this.obliviousPrefillProg.outputLevel,
        outputScale: this.obliviousPrefillProg.outputScale,
      };
    }

    // Oblivious decode round (r >= 1): blobs = [ct_commit (L6), ct_batch (L6), ct_invL (L5), ct_posBias (L3)].
    if (blobs.length !== 4) {
      throw new Error(`simd-1ct-oblivious decode expects 4 ciphertexts [commit, batch, invL, posBias], got ${blobs.length}`);
    }
    const ctCommit = this.he.uploadCt(blobs[0], { degree: 1, level: 6 });
    const cRes = await execMicro(this.he, this.commitLookupProg, [ctCommit]);
    this.he.freeCt(ctCommit);
    commitMs = cRes.ms;
    dispatches += cRes.dispatches;
    const [commitDelta] = cRes.outputs; // level 5

    const ctBatch = this.he.uploadCt(blobs[1], { degree: 1, level: 6 });
    const lRes = await execMicro(this.he, this.lookupProg, [ctBatch]);
    this.he.freeCt(ctBatch);
    lookupMs = lRes.ms;
    dispatches += lRes.dispatches;
    const [prefE] = lRes.outputs; // level 5

    const ctInvL = this.he.uploadCt(blobs[2], { degree: 1, level: 5 });
    const ctPosBias = this.he.uploadCt(blobs[3], { degree: 1, level: 3 });
    const fRes = await execMicro(this.he, this.obliviousDecodeProg, [state.eSum, commitDelta, prefE, ctInvL, ctPosBias]);
    this.he.freeCt(state.eSum);
    this.he.freeCt(commitDelta);
    this.he.freeCt(prefE);
    this.he.freeCt(ctInvL);
    this.he.freeCt(ctPosBias);
    forwardMs = fRes.ms;
    dispatches += fRes.dispatches;
    const [nextStateE, logitsCt] = fRes.outputs;
    state.eSum = nextStateE;
    state.roundIdx++;

    const outBlob = Buffer.from(await this.he.readCt(logitsCt, this.obliviousDecodeProg.outputScale));
    this.he.freeCt(logitsCt);
    return {
      blobs: [outBlob],
      computeMs: performance.now() - t0,
      commitMs,
      lookupMs,
      forwardMs,
      dispatches,
      outputLevel: this.obliviousDecodeProg.outputLevel,
      outputScale: this.obliviousDecodeProg.outputScale,
    };
  }
}

export function multifieldTargetSummary() {
  const { id, circuit, model } = loadMultifieldModel();
  const profile = lookupProfile(MULTIFIELD_PROFILE);
  const paramCount = model.keys.length
    + model.values.length * model.width
    + model.posBias.length * model.width
    + model.hidden.weight.length * model.width + model.hidden.bias.length
    + model.head.weight.length * model.width + model.head.bias.length;
  return {
    task: MULTIFIELD_TASK_ID,
    taskDigest: multifieldTaskDigest(),
    promptLen: MULTIFIELD_PROMPT_LEN,
    generatedTokens: MULTIFIELD_GENERATED,
    context: MULTIFIELD_CONTEXT,
    vocab: VOCAB,
    width: model.width,
    parameters: paramCount,
    splits: {
      train: multifieldCases('train').length,
      validation: multifieldCases('validation').length,
      holdout: multifieldCases('holdout').length,
    },
    modelDigest: id,
    circuitDigest: circuit,
    profile: profile.id,
    profileDigest: profile.digest,
    profileNote: 'Unreviewed research parameter screen (N=16384, Q=7, P=3, logScale=31); NOT a cryptographic security review.',
    ringN: profile.n,
    qCount: profile.qCount,
    pCount: profile.pCount,
    logScale: profile.logScale,
  };
}

export function sha256Hex(buf) {
  return createHash('sha256').update(buf).digest('hex');
}
