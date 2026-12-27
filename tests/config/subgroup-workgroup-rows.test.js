// WGSL does not say how a workgroup is cut into subgroups. In a workgroup of more than one row a subgroup
// may cover several rows, so a per-row subgroup sum can mix them. No compute entry point may use subgroup
// operations, ids or sizes there, whether directly, through a helper or through an input struct.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SUBGROUP_USE = /\b(?:subgroup[A-Z]\w*|quad[A-Z]\w*|subgroup_invocation_id|subgroup_size|subgroup_id|num_subgroups)\b/g;
const ATTRIBUTES = /((?:@\w+(?:\s*\((?:[^()]|\([^()]*\))*\))?\s*)*)\bfn\s+(\w+)\s*\(/g;
const stripComments = (source) => source.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '');

function functionEnd(code, start) {
  let depth = 0;
  for (let i = code.indexOf('{', start); i < code.length; i += 1) {
    if (code[i] === '{') depth += 1;
    else if (code[i] === '}' && --depth === 0) return i + 1;
  }
  throw new Error('A WGSL function body does not end.');
}

// A second or third dimension that is not a literal 1 counts as more than one row, even if a constant makes it 1.
function scanEntryPoints(source) {
  const code = stripComments(source);
  const functions = new Map([...code.matchAll(ATTRIBUTES)].map((match) => [match[2],
    { attributes: match[1], text: code.slice(match.index + match[1].length, functionEnd(code, match.index + match[0].length)) }]));
  const structs = new Map([...code.matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)].map((match) => [match[1], match[2]]));
  const subgroupUses = (name, visited) => {
    if (visited.has(name)) return [];
    visited.add(name);
    const { text } = functions.get(name);
    const helpers = [...text.matchAll(/\b(\w+)\s*\(/g)].map((match) => match[1]).filter((helper) => functions.has(helper));
    const inputs = [...text.slice(0, text.indexOf('{')).matchAll(/\w+/g)].map((match) => structs.get(match[0]) ?? '');
    return [text, ...inputs].flatMap((part) => part.match(SUBGROUP_USE) ?? []).concat(helpers.flatMap((helper) => subgroupUses(helper, visited)));
  };
  const entries = [...functions].filter(([, { attributes }]) => /@compute\b/.test(attributes)).map(([name, { attributes }]) => {
    const size = /@workgroup_size\s*\(((?:[^()]|\([^()]*\))*)\)/.exec(attributes)?.[1].split(',').map((part) => part.trim()).filter(Boolean);
    assert(size, `${name}: no workgroup size found`);
    return { name, multiRow: size.slice(1).some((part) => !/^1[ui]?$/.test(part)), uses: [...new Set(subgroupUses(name, new Set()))].sort() };
  });
  assert.equal(entries.length, (code.match(/@compute\b/g) ?? []).length, 'every compute entry point must be read');
  return entries;
}
const violations = (source) => scanEntryPoints(source).filter((entry) => entry.multiRow && entry.uses.length > 0);

// The scan must be able to fail.
const entry = (size, body) => `@compute @workgroup_size(${size}) fn main(@builtin(local_invocation_id) lid: vec3<u32>) { ${body} }`;
const helper = 'fn total(x: f32) -> f32 { return subgroupAdd(x); }\n';
assert.equal(violations(entry('64, 4, 1', 'let s = subgroupAdd(1.0);')).length, 1);
assert.equal(violations(entry('THREADS, TILE_M', 'let s = subgroupAdd(1.0);')).length, 1);
assert.equal(violations(entry('64, 1, 2', 'let s = subgroupAdd(1.0);')).length, 1);
assert.deepEqual(violations(helper + entry('64, 2', 'let s = total(1.0);')).map((found) => found.uses), [['subgroupAdd']]);
assert.equal(violations('@compute @workgroup_size(8, 8) fn main(@builtin(subgroup_size) size: u32) { let s = size; }').length, 1);
const input = 'struct In { @builtin(subgroup_size) size: u32, @builtin(local_invocation_id) lid: vec3<u32> }\n';
assert.equal(violations(input + '@compute @workgroup_size(64, 4) fn main(in: In) { let s = in.size; }').length, 1);
assert.equal(violations(input + '@compute @workgroup_size(64) fn main(in: In) { let s = in.size; }').length, 0);
assert.equal(violations(input + entry('64, 4', 'let s = 1.0;')).length, 0, 'an unused struct is not a use');
assert.equal(violations(entry('256', 'let s = subgroupAdd(1.0);')).length, 0);
assert.equal(violations(entry('256, 1, 1u', 'let s = subgroupAdd(1.0);')).length, 0);
assert.equal(violations(entry('64, 4, 1', 'let s = 1.0; // subgroupAdd(s) /* \n')).length, 0);

const root = fileURLToPath(new URL('../../src', import.meta.url));
const files = readdirSync(root, { recursive: true }).filter((file) => file.endsWith('.wgsl'));
const found = files.flatMap((file) => violations(readFileSync(path.join(root, file), 'utf8'))
  .map(({ name, uses }) => `${file} ${name}: ${uses.join(', ')}`));
assert(files.length > 0, 'no WGSL file was read');
assert.deepEqual(found, [], 'subgroup use in a workgroup of more than one row; see docs/style/wgsl-style-guide.md, "Subgroups and rows"');
console.log(`subgroup-workgroup-rows: ${files.length} WGSL files checked`);
