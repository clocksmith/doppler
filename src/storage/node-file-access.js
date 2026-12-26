import { importNodeModule } from './runtime-env.js';

// Node stops the whole process, instead of throwing, when one read asks for more than this.
const MAX_SINGLE_READ_BYTES = 0x7fff_ffff;

// A storage context owns one reusable reader per file and closes every opened handle.
/** @param {string | URL} fileRef */
function getNodeFileCacheKey(fileRef) {
  if (typeof fileRef === 'string') {
    return fileRef;
  }
  if (fileRef instanceof URL) {
    return fileRef.href;
  }
  return String(fileRef);
}

/** @type {import('./node-file-access.js').createNodeFileAccess} */
export function createNodeFileAccess() {
  /** @type {Map<string, import('./node-file-access.js').NodeFileReader>} */
  const readers = new Map();

  /** @param {string | URL} fileRef */
  const getReader = (fileRef) => {
    const cacheKey = getNodeFileCacheKey(fileRef);
    let reader = readers.get(cacheKey);
    if (reader) {
      return reader;
    }
    /** @type {Promise<import('node:fs/promises').FileHandle> | null} */
    let handlePromise = null;
    /** @type {Promise<number> | null} */
    let sizePromise = null;
    let closed = false;
    const ensureHandle = async () => {
      if (closed) {
        throw new Error(`artifact storage context: file reader already closed for "${cacheKey}".`);
      }
      if (!handlePromise) {
        handlePromise = importNodeModule('node:fs/promises')
          .then((fs) => fs.open(fileRef, 'r'))
          .catch((error) => {
            handlePromise = null;
            throw error;
          });
      }
      return handlePromise;
    };
    const getSize = async () => {
      if (!sizePromise) {
        sizePromise = (async () => {
          const handle = await ensureHandle();
          const stats = await handle.stat();
          return Number(stats.size);
        })().catch((error) => {
          sizePromise = null;
          throw error;
        });
      }
      return sizePromise;
    };
    reader = {
      async readRange(offset = 0, length = null) {
        const start = Math.max(0, Math.floor(Number(offset) || 0));
        const fileSize = await getSize();
        const end = length == null
          ? fileSize
          : Math.min(fileSize, start + Math.max(0, Math.floor(Number(length) || 0)));
        if (end <= start) {
          return new ArrayBuffer(0);
        }
        const handle = await ensureHandle();
        const out = Buffer.allocUnsafe(end - start);
        let position = 0;
        while (position < out.length) {
          const { bytesRead } = await handle.read(out, position,
            Math.min(out.length - position, MAX_SINGLE_READ_BYTES), start + position);
          if (bytesRead === 0) {
            break;
          }
          position += bytesRead;
        }
        // Large Buffer allocations own their exact backing store. Transfer that
        // ownership to the caller instead of copying every expert range again.
        // Small pooled buffers and short reads must still return compact bytes.
        if (out.byteOffset === 0 && position === out.buffer.byteLength) return out.buffer;
        return out.buffer.slice(out.byteOffset, out.byteOffset + position);
      },
      async getSize() {
        return getSize();
      },
      async close() {
        closed = true;
        const handle = await handlePromise;
        handlePromise = null;
        if (handle) {
          await handle.close();
        }
      },
    };
    readers.set(cacheKey, reader);
    return reader;
  };

  return {
    async readRange(fileRef, offset = 0, length = null) {
      return getReader(fileRef).readRange(offset, length);
    },
    async getSize(fileRef) {
      return getReader(fileRef).getSize();
    },
    async close() {
      const pending = Array.from(readers.values(), (reader) => reader.close());
      readers.clear();
      await Promise.all(pending);
    },
  };
}

/*
 * Opens an approved local file for reading: never a link at its name, never a pipe that would hold the
 * open. POSIX has open flags that refuse both. Windows has neither, so there the name must be the very
 * file the handle holds, before the open and after it. As with the flags, only the last part of the path
 * is covered.
 */
/** @type {typeof import('./node-file-access.js').openRegularFile} */
export function openRegularFile(fs, filename, platform = process.platform) {
  const { O_RDONLY, O_NOFOLLOW, O_NONBLOCK } = fs.constants;
  if (Number.isInteger(O_NOFOLLOW) && Number.isInteger(O_NONBLOCK)) {
    return fs.openSync(filename, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
  }
  if (platform !== 'win32') throw new Error('Approved file reads require O_NOFOLLOW and O_NONBLOCK support.');
  const refused = 'Approved file must be a regular file, not a link or a file replaced while opening.';
  const before = fs.lstatSync(filename, { bigint: true });
  if (!before.isFile()) throw new Error(refused);
  const handle = fs.openSync(filename, O_RDONLY);
  try {
    const opened = fs.fstatSync(handle, { bigint: true });
    // A file system without file numbers reports zero for every file, which proves nothing.
    if (!opened.isFile() || opened.ino === 0n || [before, fs.lstatSync(filename, { bigint: true })]
      .some(name => !name.isFile() || name.dev !== opened.dev || name.ino !== opened.ino)) throw new Error(refused);
    return handle;
  } catch (error) {
    try { fs.closeSync(handle); }
    catch (cleanup) { throw new AggregateError([error, cleanup], 'Approved file check and cleanup failed.'); }
    throw error;
  }
}
