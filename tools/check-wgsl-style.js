// Lexical WGSL style checks, not a shader compiler or a semantic proof.
// Inventory, exceptions, and CLI reporting belong to the shared style contract.

export const RULE_IDS = Object.freeze([
  'wgsl-comments',
  'wgsl-override-name',
  'wgsl-function-name',
  'wgsl-padding-access',
  'wgsl-f16-enable',
  'wgsl-binding-unique',
  'wgsl-buffer-vec3',
  'wgsl-loop-variable-value',
]);

function maskComments(source) {
  let depth = 0;
  let lineComment = false;
  const chars = source.split('');
  for (let index = 0; index < chars.length; index++) {
    if (lineComment && chars[index] === '\n') lineComment = false;
    if (!lineComment && source.startsWith('/*', index)) {
      depth++;
      chars[index++] = ' ';
      chars[index] = ' ';
    } else if (depth > 0 && source.startsWith('*/', index)) {
      depth--;
      chars[index++] = ' ';
      chars[index] = ' ';
    } else if (!depth && source.startsWith('//', index)) {
      lineComment = true;
      chars[index] = ' ';
    } else if ((depth || lineComment) && chars[index] !== '\n') {
      chars[index] = ' ';
    }
  }
  return { code: chars.join(''), depth };
}

// Variables declared without a value inside a loop, at any depth, as { name, index }.
function unsetLoopVariables(code) {
  const found = [];
  const scopes = [];
  // An "=" inside parentheses belongs to a type, as in array<f32, select(4u, 8u, N == 2u)>.
  const hasValue = (declaration) => {
    let rest = declaration;
    while (/\([^()]*\)/.test(rest)) rest = rest.replace(/\([^()]*\)/g, '');
    return rest.includes('=');
  };
  let parens = 0;
  let start = 0;
  for (let index = 0; index < code.length; index++) {
    const char = code[index];
    if (char === '(') parens++;
    else if (char === ')') parens--;
    else if (char === '{') {
      const head = code.slice(start, index);
      const counter = /^\s*for\s*\(\s*var\s+(\w+)\s*:[^=;]*;/.exec(head);
      if (counter && scopes.includes(true)) found.push({ name: counter[1], index: start + head.search(/\S/) });
      scopes.push(/^\s*(?:@\w+\s*(?:\([^)]*\)\s*)?)*(?:for|while|loop)\b/.test(head));
      start = index + 1;
    } else if (char === '}') {
      scopes.pop();
      start = index + 1;
    } else if (char === ';' && !parens) {
      const statement = code.slice(start, index);
      const variable = /^\s*var(?:\s*<\s*function\s*>)?\s+(\w+)\s*:/.exec(statement);
      if (variable && scopes.includes(true) && !hasValue(statement)) found.push({ name: variable[1], index: start + statement.search(/\S/) });
      start = index + 1;
    }
  }
  return found;
}

export function checkWgslSource(source, path) {
  const { code, depth } = maskComments(source);
  const diagnostics = [];
  function report(ruleId, message, index) {
    diagnostics.push({ ruleId, message, line: code.slice(0, index).split('\n').length });
  }
  if (depth) report('wgsl-comments', 'Unterminated block comment.', code.length);
  for (const match of code.matchAll(/\b(override|fn)\s+([A-Za-z_][A-Za-z_0-9]*)/g)) {
    const [, kind, name] = match;
    const valid = kind === 'override' ? /^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$/ : /^_?[a-z][a-z0-9]*(?:_[a-z0-9]+)*$/;
    if (!valid.test(name)) report(`wgsl-${kind === 'fn' ? 'function' : 'override'}-name`, `${kind} ${name} must use ${kind === 'fn' ? 'snake_case' : 'UPPER_SNAKE_CASE'}.`, match.index);
  }
  for (const match of code.matchAll(/\.\s*(_pad\w*)\b/g)) {
    report('wgsl-padding-access', `${match[1]} is padding, not runtime state; declare an explicit uniform field.`, match.index);
  }
  // Include fragments inherit enable directives from the assembled module.
  if (!/\.wgsl\.?inc$/.test(path) && /\bf16\b|\b(?:vec[234]|mat[234]x[234])h\b/.test(code)
    && !/\benable\s+[^;]*\bf16\b[^;]*;/.test(code)) {
    report('wgsl-f16-enable', 'f16 use requires an explicit enable f16 directive.', 0);
  }
  const bindings = new Set();
  for (const match of code.matchAll(/((?:@\w+\s*\([^)]*\)\s*)+)var\s*</g)) {
    const group = /@group\s*\(\s*(\d+)u?\s*\)/.exec(match[1]);
    const binding = /@binding\s*\(\s*(\d+)u?\s*\)/.exec(match[1]);
    if (!group || !binding) continue; // Symbolic attributes remain compiler-checked.
    const key = `${Number(group[1])}:${Number(binding[1])}`;
    if (bindings.has(key)) report('wgsl-binding-unique', `Duplicate numeric group:binding ${key}.`, match.index);
    bindings.add(key);
  }
  const structs = new Map([...code.matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)].map((match) => [match[1], match[2]]));
  const holdsVec3 = (type, seen = new Set()) => /\bvec3[<fhiu]/.test(type)
    || [...type.matchAll(/\b\w+\b/g)].some(([name]) => {
      if (!structs.has(name) || seen.has(name)) return false;
      return holdsVec3(structs.get(name), seen.add(name));
    });
  for (const match of code.matchAll(/\bvar\s*<\s*(?:storage|uniform)\b[^>]*>\s*(\w+)\s*:\s*([^;]+);/g)) {
    if (holdsVec3(match[2])) {
      report('wgsl-buffer-vec3', `Buffer ${match[1]} holds a vec3, which takes 12 bytes but aligns to 16; use scalars or a vec4.`, match.index);
    }
  }
  for (const { name, index } of unsetLoopVariables(code)) {
    report('wgsl-loop-variable-value', `Loop variable ${name} has no value; give it one where it is declared, because some WebGPU releases on Vulkan keep the last iteration's value.`, index);
  }
  return diagnostics;
}
