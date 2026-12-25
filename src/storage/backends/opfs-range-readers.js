// A page thread reads stored files through Blob streams, which reach a fraction of the disk's speed when a
// model asks for thousands of ranges. Workers read the same files directly. Each file belongs to one worker.

const WORKER_COUNT = 4;

/** @type {typeof import('./opfs-range-readers.js').createOpfsRangeReaders} */
export function createOpfsRangeReaders(root, options = {}) {
  const spawn = options.spawn ?? (() => new Worker(new URL('./opfs-range-worker.js', import.meta.url), { type: 'module' }));
  /** @type {Map<number, { resolve: (bytes?: any) => void, reject: (reason: Error) => void }>} */
  const waiting = new Map();
  /** @type {Worker[]} */
  const team = [];
  let next = 0;
  /** @type {Error | null} */
  let failure = null;

  /** @param {Error} error */
  function fail(error) {
    const reason = failure ??= error;
    for (const { reject } of waiting.values()) reject(reason);
    waiting.clear();
    for (const worker of team) worker.terminate();
    team.length = 0;
  }
  function start() {
    for (let index = 0; index < WORKER_COUNT; index += 1) {
      const worker = spawn();
      worker.onmessage = ({ data }) => {
        const request = waiting.get(data.id);
        if (!request) return;
        waiting.delete(data.id);
        if (data.error) request.reject(Object.assign(new Error(data.error.message), { name: data.error.name }));
        else request.resolve(data.bytes ?? data.digest);
      };
      worker.onerror = (event) => { event.preventDefault?.(); fail(unavailable(event.message || 'The storage reader could not start.')); };
      worker.postMessage({ root });
      team.push(worker);
    }
  }
  /** @param {string} path */
  function ownerOf(path) {
    let hash = 0;
    for (let index = 0; index < path.length; index += 1) hash = (hash * 31 + path.charCodeAt(index)) >>> 0;
    return team[hash % team.length];
  }

  /** @param {Worker} worker @param {import('./opfs-range-readers.js').OpfsRangeReaderMessage} message */
  function request(worker, message) {
    const id = next;
    next += 1;
    return new Promise((resolve, reject) => {
      waiting.set(id, { resolve, reject });
      worker.postMessage({ ...message, id });
    });
  }

  function ensureStarted() {
    if (failure) throw failure;
    try { if (team.length === 0) start(); } catch (error) { fail(unavailable(error?.message)); throw failure; }
  }

  return {
    async hold(paths) {
      ensureStarted();
      const shares = new Map();
      for (const path of paths) {
        const owner = ownerOf(path);
        shares.set(owner, [...shares.get(owner) ?? [], path]);
      }
      await Promise.all([...shares].map(([worker, hold]) => request(worker, { hold })));
    },
    async read(path, startAt, length) {
      ensureStarted();
      return request(ownerOf(path), { path, start: startAt, length });
    },
    // The browser hashes one buffer at a time for each thread, so the workers check a model several files at once.
    async sha256(path) {
      ensureStarted();
      return request(ownerOf(path), { path, start: 0, length: null, digest: 'SHA-256' });
    },
    async release() {
      await Promise.allSettled(team.map((worker) => request(worker, { release: 'handles' })));
    },
    async close() {
      const leaving = team.splice(0);
      await Promise.allSettled(leaving.map((worker) => request(worker, { release: 'exit' })));
    },
  };
}

/** @param {string} [message] */
function unavailable(message) {
  return Object.assign(new Error(message || 'Storage readers are unavailable.'), { name: 'NotSupportedError' });
}
