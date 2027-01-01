// Resolve legacy document names without maintaining a second editable copy.
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { decode, encode } from './documents.js';

const root = fileURLToPath(new URL('../', import.meta.url));

export function documentPath(file) {
  if (!file.endsWith('.md') || existsSync(file)) return file;
  const records = file.slice(0, -3) + '.doc.jsonl';
  return existsSync(records) ? records : file;
}

export function publishedText(file, source) {
  return file.endsWith('.doc.jsonl') ? encode(Buffer.from(source)) : source;
}

export function readDocument(file) {
  const source = documentPath(file);
  const text = readFileSync(source, 'utf8');
  return source.endsWith('.doc.jsonl') ? decode(text).toString('utf8') : text;
}

/** Write a fresh, external view for tools that require original document bytes. */
export function materialize(target, skillsOnly = false) {
  const output = resolve(target);
  if ((output + sep).startsWith(root)) throw Error('Choose a fresh directory outside this checkout');
  const list = execFileSync('git', ['ls-files', '-z', '--', '*.doc.jsonl', 'skills/'], {cwd: root, encoding: 'utf8'});
  const files = list.split('\0').filter(name => name && (!skillsOnly || name.startsWith('skills/')));
  if (!files.length) throw Error('No tracked documents found');
  mkdirSync(output);
  for (const name of files) {
    const relative = skillsOnly ? name.slice('skills/'.length) : name;
    const dest = join(output, relative.replace(/\.doc\.jsonl$/, '.md'));
    mkdirSync(dirname(dest), {recursive: true});
    const source = join(root, name);
    const bytes = name.endsWith('.doc.jsonl') ? decode(readFileSync(source, 'utf8')) : readFileSync(source);
    writeFileSync(dest, bytes, {flag: 'wx'});
  }
  return files.length;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const [mode, destination] = process.argv.slice(2);
  if (!['restore', 'skills'].includes(mode) || !destination) throw Error('Expected restore|skills and a fresh directory');
  console.log('Files rendered:', materialize(destination, mode === 'skills'));
}
