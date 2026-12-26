import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'node:url';
import { readUncheckedImplementations } from '../../../tools/lib/source-type-debt.js';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const uncheckedImplementations = readUncheckedImplementations(repoRoot);

const filePath = process.argv[2];
if (!filePath) {
    console.error('Usage: node lint-kernel.js <file-path>');
    process.exit(1);
}

const content = fs.readFileSync(filePath, 'utf8');
const ext = path.extname(filePath);
const filename = path.basename(filePath);

const errors = [];
const warnings = [];

// === JavaScript Checks ===
if (ext === '.js') {
    // Only a type-checked module may annotate its implementation, as in the source-style check.
    const relative = path.relative(repoRoot, path.resolve(filePath)).split(path.sep).join('/');
    if (content.includes('/**') && (relative.startsWith('..') || uncheckedImplementations.has(relative))) {
        errors.push('Implementation JSDoc requires a type-checked module, not one in tools/policies/source-type-debt.json; public types belong in .d.ts.');
    }

    // Check for hardcoded workgroup sizes (heuristic)
    if (/const\s+WORKGROUP_SIZE\s+=\s+\d+/.test(content)) {
        warnings.push('Found hardcoded WORKGROUP_SIZE. Should usually come from constants/config.');
    }

    // Check for inline ternary kernel selection
    if (/(['"]\w+['"]\s*\?\s*['"]\w+['"]\s*:\s*['"]\w+['"])/.test(content)) {
        warnings.push('Possible inline ternary for string selection. Use rule registry for kernel variants.');
    }
}

// === WGSL Checks ===
if (ext === '.wgsl') {
    // Check for hardcoded workgroup size in attribute
    if (/@workgroup_size\(\s*(?!1u?\s*[,)])\d/.test(content)) {
        errors.push('Found hardcoded @workgroup_size. Use override constant.');
    }
}

// === Report ===
console.log(`Linting ${filename}...`);
if (errors.length > 0) {
    console.error('\nERRORS:');
    errors.forEach(e => console.error(`[x] ${e}`));
}
if (warnings.length > 0) {
    console.log('\nWARNINGS:');
    warnings.forEach(w => console.log(`[!] ${w}`));
}

if (errors.length === 0 && warnings.length === 0) {
    console.log('No obvious violations found.');
}

if (errors.length > 0) process.exit(1);
