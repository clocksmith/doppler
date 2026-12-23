import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import * as fs from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { openRegularFile } from '../../src/storage/node-file-access.js';

const { O_NOFOLLOW, O_NONBLOCK, ...withoutFlags } = fs.constants;
/** The file system as Windows shows it: no refusal flags. `during` runs between the first look and the open. */
function windowsFs({ during = () => {}, after = () => {}, change = stat => stat } = {}) {
  const open = new Set();
  return { open, api: { ...fs, constants: withoutFlags,
    openSync(name, flags) { during(); const handle = fs.openSync(name, flags); open.add(handle); after(); return handle; },
    closeSync(handle) { open.delete(handle); fs.closeSync(handle); },
    lstatSync: (name, options) => change(fs.lstatSync(name, options)),
    fstatSync: (handle, options) => change(fs.fstatSync(handle, options)) } };
}
function inFolder(run) {
  const folder = fs.mkdtempSync(join(tmpdir(), 'regular-open-'));
  const file = join(folder, 'approved'), other = join(folder, 'other');
  fs.writeFileSync(file, 'approved'); fs.writeFileSync(other, 'other');
  try { return run({ file, other, folder }); } finally { fs.rmSync(folder, { recursive: true, force: true }); }
}
const refusal = /must be a regular file, not a link/;

test('a regular file opens and reads on this system and by comparison alone', () => inFolder(({ file }) => {
  for (const [api, platform] of [[fs], [windowsFs().api, 'win32']]) {
    const handle = openRegularFile(api, file, platform);
    try { assert.equal(fs.readFileSync(handle, 'utf8'), 'approved'); } finally { fs.closeSync(handle); }
  }
}));

test('a link at the name is refused, and by comparison it is never opened', () => inFolder(({ file, other }) => {
  fs.unlinkSync(file); fs.symlinkSync(other, file, 'file');
  assert.throws(() => openRegularFile(fs, file));
  const windows = windowsFs({ during: () => assert.fail('A link must be refused before it is opened') });
  assert.throws(() => openRegularFile(windows.api, file, 'win32'), refusal);
}));

test('a folder is refused by comparison', () => inFolder(({ folder }) => {
  assert.throws(() => openRegularFile(windowsFs().api, folder, 'win32'), refusal);
}));

test('a pipe is refused by comparison before an open that would wait', { skip: process.platform === 'win32' }, () => inFolder(({ file }) => {
  fs.unlinkSync(file); execFileSync('mkfifo', [file]);
  const windows = windowsFs({ during: () => assert.fail('A pipe must be refused before it is opened') });
  assert.throws(() => openRegularFile(windows.api, file, 'win32'), refusal);
}));

test('a name changed while it is opened is refused and its handle closed', () => {
  const link = ({ file, other }) => { fs.unlinkSync(file); fs.symlinkSync(other, file, 'file'); };
  const moveAway = ({ file, folder }) => { fs.renameSync(file, join(folder, 'kept')); };
  const replace = at => { moveAway(at); fs.renameSync(at.other, at.file); };
  const putBack = ({ file, folder }) => { fs.unlinkSync(file); fs.renameSync(join(folder, 'kept'), file); };
  const cases = {
    'a link put there before the open': { during: link },
    'another file put there before the open': { during: replace },
    'a link put there after the open': { after: link },
    'another file put there after the open': { after: replace },
    'a link there only during the open': { during: at => { moveAway(at); fs.symlinkSync(at.other, at.file, 'file'); }, after: putBack },
  };
  for (const [name, { during, after }] of Object.entries(cases)) inFolder(at => {
    const windows = windowsFs({ during: during && (() => during(at)), after: after && (() => after(at)) });
    assert.throws(() => openRegularFile(windows.api, at.file, 'win32'), refusal, name);
    assert.equal(windows.open.size, 0, `${name}: the refused handle is closed`);
  });
});

test('a handle that holds something other than a file is refused even under the same number', () => inFolder(({ file }) => {
  const windows = windowsFs();
  windows.api.fstatSync = (handle, options) => Object.assign(fs.fstatSync(handle, options), { isFile: () => false });
  assert.throws(() => openRegularFile(windows.api, file, 'win32'), refusal);
  assert.equal(windows.open.size, 0);
}));

test('a link that shows the number of its own target is refused', () => inFolder(({ file }) => {
  const windows = windowsFs();
  let looks = 0;
  windows.api.lstatSync = (name, options) => {
    const stat = fs.lstatSync(name, options);
    return ++looks === 1 ? stat : Object.assign(stat, { isFile: () => false });
  };
  assert.throws(() => openRegularFile(windows.api, file, 'win32'), refusal);
  assert.equal(windows.open.size, 0);
}));

test('a file system without file numbers is refused', () => inFolder(({ file }) => {
  const windows = windowsFs({ change: stat => { stat.ino = 0n; return stat; } });
  assert.throws(() => openRegularFile(windows.api, file, 'win32'), refusal);
  assert.equal(windows.open.size, 0);
}));

test('another system without the open flags is refused outright', () => inFolder(({ file }) => {
  const { api } = windowsFs({ during: () => assert.fail('Nothing may be opened') });
  assert.throws(() => openRegularFile(api, file, 'linux'), /O_NOFOLLOW and O_NONBLOCK/);
}));
