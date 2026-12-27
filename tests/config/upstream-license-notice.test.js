// Every upstream tokenizer or checkpoint file in the repository needs its license: a LICENSE beside it, or its
// folder in NOTICE. Links are skipped; the file they point to is checked.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../', import.meta.url));
const UPSTREAM = /(?:^|\/)(?:tokenizer(?:_config)?\.json|tokenizer\.model|chat_template\.jinja|generation_config\.json|special_tokens_map\.json|vocab\.json|merges\.txt)$/;

export function foldersWithoutLicense(files, notice) {
  const known = new Set(files);
  const listed = [...notice.matchAll(/^- (\S+\/)$/gm)].map((match) => match[1]);
  const folders = new Set(files.filter((file) => UPSTREAM.test(file)).map((file) => `${path.posix.dirname(file)}/`));
  return [...folders].filter((folder) => !known.has(`${folder}LICENSE`) && !listed.includes(folder)).sort();
}

assert.deepEqual(foldersWithoutLicense(['a/tokenizer.json', 'b/tokenizer.json', 'b/LICENSE', 'c/tokenizer.model', 'd/manifest.json'],
  'Apache:\n- c/\n'), ['a/']);

const notice = fs.readFileSync(path.join(root, 'NOTICE'), 'utf8');
const tracked = execFileSync('git', ['ls-files', '-s', '-z'], { cwd: root, encoding: 'utf8', maxBuffer: 1 << 28 })
  .split('\0').filter((line) => line && !line.startsWith('120000')).map((line) => line.slice(line.indexOf('\t') + 1));
assert.deepEqual(foldersWithoutLicense(tracked, notice), [], 'add a LICENSE beside these files, or list their folder in NOTICE');

for (const [, folder] of notice.matchAll(/^- (\S+\/)$/gm)) assert.ok(fs.existsSync(path.join(root, folder)), `NOTICE names a missing folder: ${folder}`);
for (const [file] of notice.matchAll(/models\/licenses\/[\w.-]+\.(?:txt|md)/g)) assert.ok(tracked.includes(file), `NOTICE names a text that Git does not track: ${file}`);

// The npm package ships NOTICE and no model file. A model file that enters the package needs its license there too.
const packaged = JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8')).files.filter((entry) => !entry.startsWith('!'));
const inPackage = (file) => packaged.some((entry) => file === entry || file.startsWith(`${entry.replace(/\/$/, '')}/`));
assert.deepEqual(tracked.filter((file) => UPSTREAM.test(file) && inPackage(file)), [], 'an upstream model file is in the npm package');
assert.deepEqual([...notice.matchAll(/^- (\S+\/)$/gm)].map((match) => match[1]).filter(inPackage), [], 'a folder that NOTICE lists is in the npm package');
assert.match(notice, /The npm package\s+holds none of these model files/);
console.log('upstream-license-notice.test: ok');
