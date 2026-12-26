#!/usr/bin/env node
// Strict type check of every src/ and demo/ module that the debt list does not
// name. --write takes files that pass off the list; nothing here adds one.
import fs from 'node:fs';
import path from 'node:path';
import ts from 'typescript';
import { readJsonAtGitRef, resolvePolicyBaseRef } from './lib/policy-base.js';
import { TYPE_DEBT_PATH, readTypeDebt, typeDebtGrowth } from './lib/source-type-debt.js';

const root = process.cwd();
const write = process.argv.includes('--write');
const config = ts.readConfigFile(path.join(root, 'tsconfig.source-strict.json'), ts.sys.readFile);
const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, root);
if (!parsed.options.noImplicitAny || !parsed.options.strictNullChecks || !parsed.options.checkJs) {
  throw new Error('Strict source checks require checkJs, noImplicitAny and strictNullChecks.');
}
const relative = (file) => path.relative(root, file).split(path.sep).join('/');
const sourceFiles = (extension) => ts.sys.readDirectory(root, [extension], ['node_modules', 'dist', 'tmp'],
  [`src/**/*${extension}`, `demo/**/*${extension}`]).map(relative).sort();

function diagnose(files) {
  const names = [...parsed.fileNames, ...files.map((file) => path.join(root, file))];
  const program = ts.createProgram(names, parsed.options);
  for (const name of names.filter((file) => file.endsWith('.js'))) {
    if (!program.getSourceFile(name) || program.getSourceFile(name).isDeclarationFile) {
      throw new Error(`Implementation check was shadowed by a declaration: ${name}`);
    }
  }
  return [...parsed.errors, ...ts.getPreEmitDiagnostics(program)];
}

function countDeclaredAny() {
  const counts = {};
  for (const file of sourceFiles('.d.ts')) {
    let count = 0;
    (function visit(node) {
      if (node.kind === ts.SyntaxKind.AnyKeyword) count += 1;
      ts.forEachChild(node, visit);
    })(ts.createSourceFile(file, fs.readFileSync(path.join(root, file), 'utf8'), ts.ScriptTarget.Latest, true));
    if (count) counts[file] = count;
  }
  return counts;
}

const implementations = sourceFiles('.js');
const recorded = readTypeDebt(root);
const listed = new Set(recorded.uncheckedImplementations);
let unchecked = implementations.filter((file) => listed.has(file));
if (write) {
  const failing = new Set(diagnose(implementations).map((item) => item.file && relative(item.file.fileName)));
  unchecked = unchecked.filter((file) => failing.has(file));
}
const strict = implementations.filter((file) => !unchecked.includes(file));
const current = { schemaVersion: 1, uncheckedImplementations: unchecked, declarationAnyCounts: countDeclaredAny() };
const diagnostics = diagnose(strict);
const failures = typeDebtGrowth(current, readJsonAtGitRef(root, resolvePolicyBaseRef(process.argv), TYPE_DEBT_PATH));
if (diagnostics.length) console.error(ts.formatDiagnosticsWithColorAndContext(diagnostics, {
  getCanonicalFileName: (name) => name, getCurrentDirectory: () => root, getNewLine: () => '\n',
}));
if (failures.length) console.error(failures.join('\n'));
if (diagnostics.length || failures.length) process.exitCode = 1;
else if (write) fs.writeFileSync(path.join(root, TYPE_DEBT_PATH), `${JSON.stringify(current, null, 2)}\n`);
else if (JSON.stringify(recorded) !== JSON.stringify(current)) {
  throw new Error('Source type debt inventory is stale; run npm run typecheck:source:sync.');
}
if (!process.exitCode) console.log(`[source-types] ${strict.length} strictly checked modules; ${unchecked.length} listed as unchecked; no debt growth`);
