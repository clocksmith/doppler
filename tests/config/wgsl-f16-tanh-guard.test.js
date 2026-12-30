import assert from 'node:assert/strict';
import fs from 'node:fs';

const stripComments = (src) => src.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, '');

export function assertGeluF16TanhGuarded(source) {
  const code = stripComments(source);
  assert.ok(!/\bclamp\s*\(/.test(code), 'gelu_f16.wgsl must not use clamp() around tanh (masks NaN)');
  const bareTanh = [...code.matchAll(/(?<![A-Za-z0-9_])tanh\s*\(/g)];
  assert.equal(bareTanh.length, 1, `expected exactly one bare tanh( call, found ${bareTanh.length}`);

  const safeFn = /fn\s+safe_tanh\s*\(\s*x\s*:\s*f16\s*\)\s*->\s*f16\s*\{([\s\S]*?)\n\}/.exec(code);
  assert.ok(safeFn, 'gelu_f16.wgsl must define fn safe_tanh(x: f16) -> f16');
  const fnStart = safeFn.index;
  const fnEnd = fnStart + safeFn[0].length;
  assert.ok(bareTanh[0].index > fnStart && bareTanh[0].index < fnEnd, 'bare tanh( must live inside safe_tanh');

  const beforeTanh = safeFn[1].slice(0, safeFn[1].search(/(?<![A-Za-z0-9_])tanh\s*\(/));
  const hi = /if\s*\(\s*x\s*>=\s*f16\(\s*([+-]?[\d.]+)\s*\)\s*\)\s*\{\s*return\s+f16\(\s*1(?:\.0)?\s*\)\s*;\s*\}/.exec(beforeTanh);
  const lo = /if\s*\(\s*x\s*<=\s*f16\(\s*([+-]?[\d.]+)\s*\)\s*\)\s*\{\s*return\s+f16\(\s*-1(?:\.0)?\s*\)\s*;\s*\}/.exec(beforeTanh);
  assert.ok(hi && Number(hi[1]) === 10, 'safe_tanh must early-return f16(1.0) at x >= f16(10.0) before tanh(');
  assert.ok(lo && Number(lo[1]) === -10, 'safe_tanh must early-return f16(-1.0) at x <= f16(-10.0) before tanh(');

  const geluFn = /fn\s+gelu\s*\(\s*x\s*:\s*f16\s*\)\s*->\s*f16\s*\{([\s\S]*?)\n\}/.exec(code);
  assert.ok(geluFn && /\bsafe_tanh\s*\(\s*inner\s*\)/.test(geluFn[1]), 'gelu() must call safe_tanh(inner)');
}

const geluF16 = fs.readFileSync(new URL('../../src/gpu/kernels/gelu_f16.wgsl', import.meta.url), 'utf8');
assertGeluF16TanhGuarded(geluF16);

assert.throws(() => assertGeluF16TanhGuarded(
  'enable f16;\nfn gelu(x: f16) -> f16 {\n  let inner = x;\n  let inner_clamped = clamp(inner, f16(-15.0), f16(15.0));\n  return f16(0.5) * x * (f16(1.0) + tanh(inner_clamped));\n}'
), /clamp|safe_tanh/);
assert.throws(() => assertGeluF16TanhGuarded(geluF16.replace('f16(10.0)', 'f16(12.0)')), /10\.0/);
assert.throws(() => assertGeluF16TanhGuarded(geluF16.replace(/if\s*\(x <= f16\(-10\.0\)\)[\s\S]*?\}/, '')), /-10\.0/);
assert.throws(() => assertGeluF16TanhGuarded(geluF16.replace('safe_tanh(inner)', 'tanh(inner)')), /bare tanh|safe_tanh/);
assert.throws(() => assertGeluF16TanhGuarded(geluF16.replace('safe_tanh(inner)', 'f16(0.0)')), /safe_tanh/);

console.log('wgsl-f16-tanh-guard.test: ok (gelu_f16 safe_tanh guard verified)');
