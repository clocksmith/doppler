import assert from 'node:assert/strict';
import { checkWgslSource, RULE_IDS } from '../../tools/check-wgsl-style.js';

const check = (source, path = 'fixture.wgsl') => checkWgslSource(source, path);
assert.deepEqual(check(`enable f16; override TILE_SIZE: u32 = 8u;
@binding(0) @group(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f16>;
fn apply_gain() { let value = u.gain; }
// fn badName() {} u._pad
/* nested /* override bad: u32; */ f16 */`), []);
const cases = [
  ['override tileSize: u32;', 'wgsl-override-name'],
  ['fn badName() {}', 'wgsl-function-name'],
  ['fn main() { let flag = u._pad0; }', 'wgsl-padding-access'],
  ['var<private> value: f16;', 'wgsl-f16-enable'],
  ['var<private> value: vec2h;', 'wgsl-f16-enable'],
  ['/* missing end', 'wgsl-comments'],
  ['@group(0) @binding(1) var<storage> a: f32; @binding(1u) @group(0u) var<storage> b: f32;', 'wgsl-binding-unique'],
  ['struct U { flag: u32, pad: vec3<u32>, }\n@group(0) @binding(0) var<uniform> u: U;', 'wgsl-buffer-vec3'],
  ['struct A { v: vec3f, }\nstruct B { a: array<A, 2>, }\n@group(0) @binding(0) var<storage, read> b: B;', 'wgsl-buffer-vec3'],
  ['fn main() { for (var i = 0u; i < 4u; i++) { var v: f32; v += 1.0; } }', 'wgsl-loop-variable-value'],
  ['fn main() { while (busy()) { if (ready()) { var v: array<f32, 8>; v[0] += 1.0; } } }', 'wgsl-loop-variable-value'],
  ['fn main() { loop { var<function> v: f32; v += 1.0; if (v > 1.0) { break; } } }', 'wgsl-loop-variable-value'],
  ['fn main() { loop { var v: array<f32, select(4u, max(8u, 2u), N == 2u)>; v[0] += 1.0; } }', 'wgsl-loop-variable-value'],
  ['fn main() { for (var i = 0u; i < 4u; i++) { for (var j: u32; j < 4u; j++) {} } }', 'wgsl-loop-variable-value'],
];
assert.deepEqual([...new Set(cases.map(([, id]) => id))].sort(), [...RULE_IDS].sort());
assert.equal(check('// 😀\nfn badName() {}')[0].line, 2);
for (const [source, ruleId] of cases) {
  assert.deepEqual(check(source).map(item => item.ruleId), [ruleId], source);
}
assert.deepEqual(check('var<private> value: f16;', 'helper.wgslinc'), []);
assert.deepEqual(check('var<private> value: f16;', 'helper.wgsl.inc'), []);
assert.deepEqual(check('struct L { v: vec3<f32>, }\nvar<workgroup> l: L;\nfn main(@builtin(workgroup_id) id: vec3<u32>) {}'), []);
assert.deepEqual(check('// /* ignored\nfn main() {}'), []);
assert.equal(check('// first line\nfn badName() {}')[0].line, 2);
assert.deepEqual(check('@group(0) @binding(1) var<storage> a: f32; @group(1) @binding(1) var<storage> b: f32;'), []);
assert.deepEqual(check(`fn main() {
  var before: f32;
  for (var i: u32; i < 4u; i++) { var v = array<f32, 8>(); var w: f32 = 0.0; var x: array<f32, (N)> = array<f32, (N)>(); v[i] += w; }
  { var after: f32; } // var in_comment: f32;
}`), []);
assert.equal(check('fn main() {\n  loop {\n    var v: f32;\n  }\n}')[0].line, 3);
console.log('wgsl-style-check: positive, negative, nested-comment, include and line-location fixtures pass');
