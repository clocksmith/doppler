// Runs the browser's storage worker on a Node thread, over real files. `root` arrives as { path, mode } because
// a directory handle cannot be posted from Node.
import { parentPort } from 'node:worker_threads';
import fs from 'node:fs';
import path from 'node:path';

const missing = name => Object.assign(new Error(`${name} was not found`), { name: 'NotFoundError' });
let open = 0;
const opened = {};
function directory(folder, mode) {
  return {
    async getDirectoryHandle(name) {
      const next = path.join(folder, name);
      if (!fs.existsSync(next)) throw missing(name);
      return directory(next, mode);
    },
    async getFileHandle(name) {
      const file = path.join(folder, name);
      if (!fs.existsSync(file)) throw missing(name);
      return {
        async createSyncAccessHandle(options) {
          const fd = fs.openSync(file, 'r');
          open += 1;
          opened[name] = (opened[name] ?? 0) + 1;
          return {
            mode: mode ?? options.mode,
            getSize: () => fs.fstatSync(fd).size,
            // At most 1,000 bytes a call, as a browser may return fewer than asked for.
            read: (view, { at }) => fs.readSync(fd, view, 0, Math.min(view.byteLength, 1000), at),
            close() { open -= 1; fs.closeSync(fd); },
          };
        },
      };
    },
  };
}
globalThis.self = { postMessage: (message, transfer) => parentPort.postMessage({ ...message, open, opened }, transfer), close: () => parentPort.close() };
await import('../../src/storage/backends/opfs-range-worker.js');
parentPort.on('message', message => self.onmessage({ data: message.root ? { root: directory(message.root.path, message.root.mode) } : message }));
