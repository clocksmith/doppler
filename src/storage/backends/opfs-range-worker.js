// Reads ranges of stored files on a worker thread, where the browser allows direct file access.
// Handles are opened read-only. They close when reads pause, so a stored model can still be replaced or removed,
// unless the page holds them: a held file cannot be written, so what was verified is what is read.

const IDLE_CLOSE_MS = 1500;
let root = null;
let idle = null;
const handles = new Map();
const held = new Set();
const directories = new Map();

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

function directoryOf(path) {
  if (path === '') return Promise.resolve(root);
  const known = directories.get(path);
  if (known) return known;
  const cut = path.lastIndexOf('/');
  const opened = directoryOf(cut < 0 ? '' : path.slice(0, cut)).then((parent) => parent.getDirectoryHandle(path.slice(cut + 1)));
  directories.set(path, opened);
  opened.catch(() => directories.delete(path));
  return opened;
}

async function open(path) {
  const cut = path.lastIndexOf('/');
  const directory = await directoryOf(cut < 0 ? '' : path.slice(0, cut));
  const handle = await (await directory.getFileHandle(path.slice(cut + 1))).createSyncAccessHandle({ mode: 'read-only' });
  if (handle.mode !== 'read-only') {
    // Without shared read-only access an open handle would lock other tabs out of the model.
    handle.close();
    throw Object.assign(new Error('Read-only file access is unavailable.'), { name: 'NotSupportedError' });
  }
  return handle;
}

function handleFor(path) {
  const known = handles.get(path);
  if (known) return known;
  const opened = open(path);
  handles.set(path, opened);
  opened.catch(() => handles.delete(path));
  return opened;
}

function refuse(id, error) {
  self.postMessage({ id, error: { name: error?.name ?? 'Error', message: String(error?.message ?? error) } });
}

self.onmessage = async ({ data }) => {
  if (data.root) { root = data.root; return; }
  if (data.release) {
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
  clearTimeout(idle);
  try {
    const handle = await handleFor(data.path);
    const end = data.length === null ? handle.getSize() : Math.min(handle.getSize(), data.start + data.length);
    const bytes = new Uint8Array(Math.max(0, end - data.start));
    let done = 0;
    while (done < bytes.byteLength) {
      const read = handle.read(done === 0 ? bytes : bytes.subarray(done), { at: data.start + done });
      if (read <= 0) throw new Error('Stored file ended before the requested range.');
      done += read;
    }
    self.postMessage({ id: data.id, bytes: bytes.buffer }, [bytes.buffer]);
  } catch (error) {
    refuse(data.id, error);
  }
  clearTimeout(idle);
  idle = setTimeout(closeHandles, IDLE_CLOSE_MS, false);
};
