// Reads ranges of stored files on a worker thread, where the browser allows direct file access.
// Handles are opened read-only. They close when reads pause, so a stored model can still be replaced or removed,
// unless the page holds them: a held file cannot be written, so what was verified is what is read.

const IDLE_CLOSE_MS = 1500;
/** @type {FileSystemDirectoryHandle | null} */
let root = null;
/** @type {ReturnType<typeof setTimeout> | undefined} */
let idle;
/** @type {Map<string, Promise<import('./opfs-range-worker.js').OpfsReadHandle>>} */
const handles = new Map();
/** @type {Set<string>} */
const held = new Set();
/** Accepted reads and hashes, which finish before the files close. @type {Set<Promise<void>>} */
const answering = new Set();
/** @type {Map<string, Promise<FileSystemDirectoryHandle>>} */
const directories = new Map();

/** @param {boolean} all */
async function closeHandles(all) {
  clearTimeout(idle);
  if (all) held.clear();
  const open = [];
  for (const [path, opened] of handles) {
    if (held.has(path)) continue;
    open.push(opened);
    handles.delete(path);
  }
  await Promise.all(open.map((opened) => opened.then((handle) => handle.close(), () => {})));
}

/** @param {string} path @returns {Promise<FileSystemDirectoryHandle>} */
function directoryOf(path) {
  if (path === '') return Promise.resolve(/** @type {FileSystemDirectoryHandle} */ (root));
  const known = directories.get(path);
  if (known) return known;
  const cut = path.lastIndexOf('/');
  const opened = directoryOf(cut < 0 ? '' : path.slice(0, cut)).then((parent) => parent.getDirectoryHandle(path.slice(cut + 1)));
  directories.set(path, opened);
  opened.catch(() => directories.delete(path));
  return opened;
}

/** @param {string} path @returns {Promise<import('./opfs-range-worker.js').OpfsReadHandle>} */
async function open(path) {
  const cut = path.lastIndexOf('/');
  const directory = await directoryOf(cut < 0 ? '' : path.slice(0, cut));
  const file = /** @type {import('./opfs-range-worker.js').OpfsReadableFile} */ (/** @type {unknown} */ (await directory.getFileHandle(path.slice(cut + 1))));
  const handle = await file.createSyncAccessHandle({ mode: 'read-only' });
  if (handle.mode !== 'read-only') {
    // Without shared read-only access an open handle would lock other tabs out of the model.
    handle.close();
    throw Object.assign(new Error('Read-only file access is unavailable.'), { name: 'NotSupportedError' });
  }
  return handle;
}

/** @param {string} path */
function handleFor(path) {
  const known = handles.get(path);
  if (known) return known;
  const opened = open(path);
  handles.set(path, opened);
  opened.catch(() => handles.delete(path));
  return opened;
}

/** @param {number} id @param {any} error */
function refuse(id, error) {
  self.postMessage({ id, error: { name: error?.name ?? 'Error', message: String(error?.message ?? error) } });
}

/** @param {import('./opfs-range-worker.js').OpfsReadHandle} handle @param {number} start @param {number | null} length */
function readRange(handle, start, length) {
  const end = length === null ? handle.getSize() : Math.min(handle.getSize(), start + length);
  const bytes = new Uint8Array(Math.max(0, end - start));
  let done = 0;
  while (done < bytes.byteLength) {
    const read = handle.read(done === 0 ? bytes : bytes.subarray(done), { at: start + done });
    if (read <= 0) throw new Error('Stored file ended before the requested range.');
    done += read;
  }
  return bytes;
}

/** @param {import('./opfs-range-worker.js').OpfsRangeWorkerRead} request */
async function answer({ id, path, start, length, digest }) {
  clearTimeout(idle);
  try {
    const bytes = readRange(await handleFor(path), start, length);
    if (digest) {
      const hash = new Uint8Array(await crypto.subtle.digest(digest, bytes));
      self.postMessage({ id, digest: Array.from(hash, (byte) => byte.toString(16).padStart(2, '0')).join('') });
    } else self.postMessage({ id, bytes: bytes.buffer }, [bytes.buffer]);
  } catch (error) {
    refuse(id, error);
  }
  clearTimeout(idle);
  idle = setTimeout(closeHandles, IDLE_CLOSE_MS, false);
}

self.onmessage = async ({ data }) => {
  if (data.root) { root = data.root; return; }
  if (data.release) {
    await Promise.all(answering);
    await closeHandles(true);
    self.postMessage({ id: data.id });
    if (data.release === 'exit') self.close();
    return;
  }
  if (data.hold) {
    for (const path of data.hold) held.add(path);
    try { await Promise.all(data.hold.map(handleFor)); self.postMessage({ id: data.id }); } catch (error) { refuse(data.id, error); }
    return;
  }
  const answered = answer(data);
  answering.add(answered);
  await answered;
  answering.delete(answered);
};
