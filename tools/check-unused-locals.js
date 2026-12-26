#!/usr/bin/env node

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const configPath = path.join(root, 'tsconfig.source-unused.json');
const config = ts.readConfigFile(configPath, ts.sys.readFile);
const formatHost = {
  getCanonicalFileName: name => name,
  getCurrentDirectory: () => root,
  getNewLine: () => '\n',
};
if (config.error) {
  throw new Error(ts.formatDiagnostics([config.error], formatHost));
}
const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, root);
if (!parsed.options.checkJs || !parsed.options.noUnusedLocals || !parsed.options.noEmit) {
  throw new Error('Unused-local checks require checkJs, noUnusedLocals and noEmit.');
}
if (parsed.errors.length || parsed.fileNames.length === 0) {
  throw new Error(ts.formatDiagnostics(parsed.errors, formatHost) || 'No unused-local roots configured.');
}
const program = ts.createProgram(parsed.fileNames, parsed.options);
// This gradual gate checks unused declarations, not general type correctness.
// The strict source/declaration checks remain separate and unchanged.
const unusedCodes = new Set([6133, 6192, 6196, 6198, 6199]);
// A name that is defined nowhere throws when the line runs, so shipped code may not have one.
// Tools and tests also hold functions that run inside a page, where other names exist.
const undefinedCodes = new Set([2304, 2552, 18004]);
const shippedRoots = ['src', 'demo'].map(folder => path.join(root, folder) + path.sep);
const browserExtensionName = /'chrome'/;
const diagnostics = [...program.getOptionsDiagnostics()];
for (const file of parsed.fileNames) {
  const source = program.getSourceFile(file);
  if (!source || source.isDeclarationFile || !file.endsWith('.js')) {
    throw new Error(`Unused-local root must resolve to its JavaScript implementation: ${file}`);
  }
  diagnostics.push(...program.getSyntacticDiagnostics(source));
  const shipped = shippedRoots.some(folder => path.resolve(file).startsWith(folder));
  diagnostics.push(...program.getSemanticDiagnostics(source).filter(d => unusedCodes.has(d.code)
    || (shipped && undefinedCodes.has(d.code)
      && !browserExtensionName.test(ts.flattenDiagnosticMessageText(d.messageText, '\n')))));
}
if (diagnostics.length) {
  console.error(ts.formatDiagnosticsWithColorAndContext(diagnostics, formatHost));
  process.exitCode = 1;
} else {
  console.log(`[unused-locals] ${parsed.fileNames.length} JavaScript roots; no unused declarations or undefined names`);
}
