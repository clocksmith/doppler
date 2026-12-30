import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

import { AddressTable, ADDRESS_TABLE_CONSTANTS } from '../../src/memory/address-table.js';
import { getMemoryCapabilities } from '../../src/memory/capability.js';
import { HeapManager } from '../../src/memory/heap-manager.js';

// ============================================================================
// AddressTable constants
// ============================================================================

{
  assert.equal(ADDRESS_TABLE_CONSTANTS.SEGMENT_BITS, 8);
  assert.equal(ADDRESS_TABLE_CONSTANTS.OFFSET_BITS, 45);
  assert.equal(ADDRESS_TABLE_CONSTANTS.MAX_SEGMENTS, 256);
  assert.equal(ADDRESS_TABLE_CONSTANTS.MAX_OFFSET, 2 ** 45 - 1);
}

// ============================================================================
// AddressTable: encode/decode round-trip
// ============================================================================

{
  const segmentSize = 1024 * 1024 * 1024; // 1GB
  const at = new AddressTable(segmentSize);

  // Segment 0, offset 0
  const addr0 = at.encode(0, 0);
  const dec0 = at.decode(addr0);
  assert.equal(dec0.segmentIndex, 0);
  assert.equal(dec0.offset, 0);

  // Segment 0, offset 100
  const addr1 = at.encode(0, 100);
  const dec1 = at.decode(addr1);
  assert.equal(dec1.segmentIndex, 0);
  assert.equal(dec1.offset, 100);

  // Segment 1, offset 50
  const addr2 = at.encode(1, 50);
  const dec2 = at.decode(addr2);
  assert.equal(dec2.segmentIndex, 1);
  assert.equal(dec2.offset, 50);

  // High segment index
  const addr3 = at.encode(255, 0);
  const dec3 = at.decode(addr3);
  assert.equal(dec3.segmentIndex, 255);
  assert.equal(dec3.offset, 0);

  // High offset
  const maxOffset = segmentSize - 1;
  const addr4 = at.encode(0, maxOffset);
  const dec4 = at.decode(addr4);
  assert.equal(dec4.segmentIndex, 0);
  assert.equal(dec4.offset, maxOffset);

  // Segment 255 with large offset
  const addr5 = at.encode(255, maxOffset);
  const dec5 = at.decode(addr5);
  assert.equal(dec5.segmentIndex, 255);
  assert.equal(dec5.offset, maxOffset);
}

// ============================================================================
// AddressTable: getSegmentIndex / getOffset helpers
// ============================================================================

{
  const at = new AddressTable(4096);

  const addr = at.encode(3, 500);
  assert.equal(at.getSegmentIndex(addr), 3);
  assert.equal(at.getOffset(addr), 500);
}

// ============================================================================
// AddressTable: spansSegments
// ============================================================================
// spansSegments operates on virtual address arithmetic where each segment
// occupies 2^45 bytes. Small lengths within a single segment's virtual address
// range never span.

{
  const segmentSize = 1024;
  const at = new AddressTable(segmentSize);

  // Fits within one segment — never spans for small lengths
  const addr1 = at.encode(0, 0);
  assert.equal(at.spansSegments(addr1, 100), false);
  assert.equal(at.spansSegments(addr1, segmentSize), false);

  // Even at the end of the logical segment, a small addition stays in the same
  // virtual segment (because virtual segments are 2^45 wide, not segmentSize wide)
  const addr2 = at.encode(0, segmentSize - 10);
  assert.equal(at.spansSegments(addr2, 20), false);

  // Single byte at end of segment does not span
  assert.equal(at.spansSegments(at.encode(0, segmentSize - 1), 1), false);

  // Spanning requires crossing a 2^45 boundary: addr in segment 0 with length
  // large enough to reach segment 1's virtual base
  const seg0End = at.encode(0, 0);
  const crossLength = ADDRESS_TABLE_CONSTANTS.MAX_OFFSET + 2;
  assert.equal(at.spansSegments(seg0End, crossLength), true);
}

// ============================================================================
// AddressTable: splitRange within one segment
// ============================================================================

{
  const segmentSize = 1024;
  const at = new AddressTable(segmentSize);

  const addr = at.encode(0, 100);
  const chunks = at.splitRange(addr, 200);
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].segmentIndex, 0);
  assert.equal(chunks[0].offset, 100);
  assert.equal(chunks[0].length, 200);
}

// ============================================================================
// AddressTable: splitRange within segment at non-zero offset
// ============================================================================

{
  const segmentSize = 1024;
  const at = new AddressTable(segmentSize);

  // Range fits within remaining space of segment 0
  const addr = at.encode(0, 900);
  const chunks = at.splitRange(addr, 100);
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].segmentIndex, 0);
  assert.equal(chunks[0].offset, 900);
  assert.equal(chunks[0].length, 100);
}

// ============================================================================
// AddressTable: getTotalAddressSpace
// ============================================================================

{
  const segmentSize = 4096;
  const at = new AddressTable(segmentSize);
  assert.equal(at.getTotalAddressSpace(), 256 * segmentSize);
}

// ============================================================================
// AddressTable: encode validation - segment index out of range
// ============================================================================

{
  const at = new AddressTable(1024);
  assert.throws(
    () => at.encode(256, 0),
    /exceeds max/
  );
}

// ============================================================================
// AddressTable: encode validation - offset exceeds segment size
// ============================================================================

{
  const at = new AddressTable(1024);
  assert.throws(
    () => at.encode(0, 1024),
    /exceeds segment size/
  );
  assert.throws(
    () => at.encode(0, 2000),
    /exceeds segment size/
  );
}

// ============================================================================
// AddressTable: constructor validation - segment too large
// ============================================================================

{
  assert.throws(
    () => new AddressTable(2 ** 45),
    /exceeds max offset/
  );
}

// ============================================================================
// HeapManager: allocate before init throws
// ============================================================================

{
  const hm = new HeapManager();
  assert.throws(
    () => hm.allocate(100),
    /not initialized/
  );
}

// ============================================================================
// HeapManager: init sets up SEGMENTED strategy lazily in Node
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const stats = hm.getStats();
  assert.equal(stats.strategy, 'SEGMENTED');
  assert.equal(stats.totalAllocated, 0);
  assert.equal(stats.segmentCount, 0);
  assert.equal(stats.memory64HeapSize, 0);

  hm.allocate(16);
  assert.ok(hm.getStats().segmentCount >= 1);
}

// ============================================================================
// HeapManager: double init is idempotent
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();
  await hm.init();

  const stats = hm.getStats();
  assert.equal(stats.strategy, 'SEGMENTED');
}

// ============================================================================
// HeapManager: basic allocation returns valid result
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const alloc = hm.allocate(256);
  assert.equal(alloc.size, 256);
  assert.equal(alloc.strategy, 'SEGMENTED');
  assert.equal(typeof alloc.virtualAddress, 'number');
  assert.ok(alloc.view instanceof Uint8Array);
  assert.equal(alloc.view.length, 256);
  assert.equal(typeof alloc.segmentIndex, 'number');
  assert.equal(typeof alloc.segmentOffset, 'number');
}

// ============================================================================
// HeapManager: sequential allocations produce non-overlapping regions
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const a1 = hm.allocate(100);
  const a2 = hm.allocate(200);
  const a3 = hm.allocate(300);

  assert.equal(a2.virtualAddress, a1.virtualAddress + a1.size);
  assert.equal(a3.virtualAddress, a2.virtualAddress + a2.size);

  const stats = hm.getStats();
  assert.equal(stats.totalAllocated, 600);
}

// ============================================================================
// HeapManager: write and read data
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const alloc = hm.allocate(8);
  const data = new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]);
  hm.write(alloc.virtualAddress, data);

  const readBack = hm.read(alloc.virtualAddress, 8);
  assert.deepEqual([...readBack], [10, 20, 30, 40, 50, 60, 70, 80]);
}

// ============================================================================
// HeapManager: write isolation between allocations
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const a1 = hm.allocate(4);
  const a2 = hm.allocate(4);

  hm.write(a1.virtualAddress, new Uint8Array([1, 2, 3, 4]));
  hm.write(a2.virtualAddress, new Uint8Array([5, 6, 7, 8]));

  assert.deepEqual([...hm.read(a1.virtualAddress, 4)], [1, 2, 3, 4]);
  assert.deepEqual([...hm.read(a2.virtualAddress, 4)], [5, 6, 7, 8]);
}

// ============================================================================
// HeapManager: getBufferSlice returns a copy
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const alloc = hm.allocate(16);
  const data = new Uint8Array(16);
  for (let i = 0; i < 16; i++) data[i] = i + 1;
  hm.write(alloc.virtualAddress, data);

  const slice = hm.getBufferSlice(alloc.virtualAddress, 8);
  assert.equal(slice.byteLength, 8);
  assert.deepEqual([...new Uint8Array(slice)], [1, 2, 3, 4, 5, 6, 7, 8]);

  // Modifying slice does not affect heap
  new Uint8Array(slice)[0] = 99;
  const heapByte = hm.read(alloc.virtualAddress, 1);
  assert.equal(heapByte[0], 1);
}

// ============================================================================
// HeapManager: zero-size allocation before and after positive allocation
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  // Before any positive allocation: stays lazy (0 segments), zero-length reads/slices work,
  // and positive-length reads/slices throw a clear error instead of TypeError.
  const emptyAlloc = hm.allocate(0);
  assert.equal(emptyAlloc.virtualAddress, 0);
  assert.equal(emptyAlloc.size, 0);
  assert.equal(emptyAlloc.view.length, 0);
  assert.equal(emptyAlloc.segmentIndex, 0);
  assert.equal(emptyAlloc.segmentOffset, 0);
  assert.equal(emptyAlloc.strategy, 'SEGMENTED');
  assert.equal(hm.getStats().segmentCount, 0);

  const emptyRead = hm.read(emptyAlloc.virtualAddress, 0);
  assert.ok(emptyRead instanceof Uint8Array);
  assert.equal(emptyRead.length, 0);

  const emptySlice = hm.getBufferSlice(emptyAlloc.virtualAddress, 0);
  assert.ok(emptySlice instanceof ArrayBuffer);
  assert.equal(emptySlice.byteLength, 0);

  hm.write(emptyAlloc.virtualAddress, new Uint8Array(0));
  assert.equal(hm.getStats().segmentCount, 0);

  assert.throws(
    () => hm.read(emptyAlloc.virtualAddress, 4),
    /HeapManager has no allocated segment 0 for virtual address 0/
  );
  assert.throws(
    () => hm.getBufferSlice(emptyAlloc.virtualAddress, 4),
    /HeapManager has no allocated segment 0 for virtual address 0/
  );

  // After a positive allocation: allocate(0) preserves the next sequential offset.
  const a1 = hm.allocate(32);
  assert.ok(hm.getStats().segmentCount >= 1);
  const a0 = hm.allocate(0);
  assert.equal(a0.size, 0);
  assert.equal(a0.view.length, 0);
  assert.equal(a0.virtualAddress, a1.virtualAddress + a1.size);
  assert.equal(a0.segmentIndex, a1.segmentIndex);
  assert.equal(a0.segmentOffset, a1.segmentOffset + a1.size);
}

// ============================================================================
// HeapManager: allocate via view produces readable data
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const alloc = hm.allocate(4);
  alloc.view[0] = 0xAA;
  alloc.view[1] = 0xBB;
  alloc.view[2] = 0xCC;
  alloc.view[3] = 0xDD;

  const readBack = hm.read(alloc.virtualAddress, 4);
  assert.equal(readBack[0], 0xAA);
  assert.equal(readBack[1], 0xBB);
  assert.equal(readBack[2], 0xCC);
  assert.equal(readBack[3], 0xDD);
}

// ============================================================================
// HeapManager: reset clears totalAllocated and drops segments lazily
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  hm.allocate(1024);
  hm.allocate(2048);
  assert.equal(hm.getStats().totalAllocated, 3072);
  assert.ok(hm.getStats().segmentCount >= 1);

  hm.reset();

  const stats = hm.getStats();
  assert.equal(stats.totalAllocated, 0);
  assert.equal(stats.segmentCount, 0);
  assert.equal(stats.memory64HeapSize, 0);

  // Can allocate again after reset, lazily re-creating segment 0
  const alloc = hm.allocate(512);
  assert.equal(alloc.size, 512);
  assert.equal(hm.getStats().totalAllocated, 512);
  assert.ok(hm.getStats().segmentCount >= 1);
}

// ============================================================================
// HeapManager: many small allocations maintain capacity tracking
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const count = 100;
  const size = 64;
  for (let i = 0; i < count; i++) {
    hm.allocate(size);
  }

  assert.equal(hm.getStats().totalAllocated, count * size);
}

// ============================================================================
// HeapManager: large allocation that fits within segment
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const size = 4 * 1024 * 1024; // 4MB
  const alloc = hm.allocate(size);
  assert.equal(alloc.size, size);
  assert.equal(alloc.view.length, size);

  // Write at beginning and end
  alloc.view[0] = 0x01;
  alloc.view[size - 1] = 0xFF;

  const first = hm.read(alloc.virtualAddress, 1);
  assert.equal(first[0], 0x01);

  const last = hm.read(alloc.virtualAddress + size - 1, 1);
  assert.equal(last[0], 0xFF);
}

// ============================================================================
// HeapManager: getStats shape
// ============================================================================

{
  const hm = new HeapManager();
  await hm.init();

  const stats = hm.getStats();
  assert.equal(typeof stats.strategy, 'string');
  assert.equal(typeof stats.totalAllocated, 'number');
  assert.equal(typeof stats.segmentCount, 'number');
  assert.equal(typeof stats.memory64HeapSize, 'number');
  assert.equal(stats.memory64HeapSize, 0);
}

// ============================================================================
// AddressTable: encode/decode consistency across many values
// ============================================================================

{
  const at = new AddressTable(1024 * 1024); // 1MB segments
  const pairs = [
    [0, 0],
    [0, 1],
    [0, 1023],
    [1, 0],
    [127, 500000],
    [255, 1024 * 1024 - 1],
  ];

  for (const [seg, off] of pairs) {
    const addr = at.encode(seg, off);
    const decoded = at.decode(addr);
    assert.equal(decoded.segmentIndex, seg, `segment mismatch for [${seg}, ${off}]`);
    assert.equal(decoded.offset, off, `offset mismatch for [${seg}, ${off}]`);
  }
}

// ============================================================================
// AddressTable: splitRange zero-length returns empty array
// ============================================================================

{
  const at = new AddressTable(1024);
  const chunks = at.splitRange(at.encode(0, 0), 0);
  assert.equal(chunks.length, 0);
}

// ============================================================================
// AddressTable: splitRange exactly one segment
// ============================================================================

{
  const segmentSize = 512;
  const at = new AddressTable(segmentSize);

  const chunks = at.splitRange(at.encode(2, 0), segmentSize);
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].segmentIndex, 2);
  assert.equal(chunks[0].offset, 0);
  assert.equal(chunks[0].length, segmentSize);
}

// ============================================================================
// HeapManager: forced 1 GiB allocation failure falls back to smaller segment
// ============================================================================

{
  const ONE_GIB = 1024 * 1024 * 1024;
  const OrigArrayBuffer = globalThis.ArrayBuffer;
  class Failing1GiBArrayBuffer extends OrigArrayBuffer {
    constructor(byteLength, ...rest) {
      if (byteLength === ONE_GIB) {
        throw new RangeError('Simulated 1 GiB ArrayBuffer allocation failure');
      }
      super(byteLength, ...rest);
    }
  }

  globalThis.ArrayBuffer = Failing1GiBArrayBuffer;
  try {
    const hm = new HeapManager();
    await hm.init();
    assert.equal(hm.getStats().segmentCount, 0);

    const alloc = hm.allocate(256);
    assert.equal(alloc.size, 256);
    assert.equal(hm.getStats().segmentCount, 1);
    assert.ok(
      alloc.view.buffer.byteLength > 0 && alloc.view.buffer.byteLength < ONE_GIB,
      `Expected fallback segment size < 1 GiB, got ${alloc.view.buffer.byteLength}`
    );

    const payload = Uint8Array.from({ length: 256 }, (_, i) => (i * 7 + 3) & 0xff);
    hm.write(alloc.virtualAddress, payload);
    assert.deepEqual([...hm.read(alloc.virtualAddress, 256)], [...payload]);

    const slice = hm.getBufferSlice(alloc.virtualAddress, 256);
    assert.deepEqual([...new Uint8Array(slice)], [...payload]);
  } finally {
    globalThis.ArrayBuffer = OrigArrayBuffer;
  }
}

// ============================================================================
// Capability + HeapManager: isolated child-process memory measurement
// (no --expose-gc; verifies zero-allocation probe/init/reset + positive control)
// ============================================================================

{
  const capCheck = await getMemoryCapabilities();
  assert.equal(capCheck.strategy, 'SEGMENTED');
  assert.ok(capCheck.segmentedLimits && capCheck.segmentedLimits.maxSegmentSize > 0);
  assert.ok(capCheck.segmentedLimits.recommendedSegments >= 1);

  const capabilityUrl = pathToFileURL(path.resolve('src/memory/capability.js')).href;
  const heapManagerUrl = pathToFileURL(path.resolve('src/memory/heap-manager.js')).href;

  // 1) Isolated child process verifying getMemoryCapabilities() x2 allocates < 16 MiB.
  const capScript = `
    import assert from 'node:assert/strict';
    import { getMemoryCapabilities } from ${JSON.stringify(capabilityUrl)};
    const base = process.memoryUsage().arrayBuffers;
    const c1 = await getMemoryCapabilities();
    const c2 = await getMemoryCapabilities();
    const delta = process.memoryUsage().arrayBuffers - base;
    assert.equal(c1.strategy, 'SEGMENTED');
    assert.equal(c2.strategy, 'SEGMENTED');
    assert.ok(c1.segmentedLimits.maxSegmentSize > 0);
    assert.ok(c1.segmentedLimits.recommendedSegments >= 1);
    assert.equal(c2.segmentedLimits.maxSegmentSize, c1.segmentedLimits.maxSegmentSize);
    assert.equal(c2.segmentedLimits.recommendedSegments, c1.segmentedLimits.recommendedSegments);
    assert.ok(delta < 16 * 1024 * 1024, 'getMemoryCapabilities allocated ' + delta + ' bytes');
    console.log(JSON.stringify({ capDeltaBytes: delta, maxSegmentSize: c1.segmentedLimits.maxSegmentSize }));
  `;
  const capOut = execFileSync(process.execPath, ['--input-type=module', '-e', capScript], {
    encoding: 'utf8',
  });
  const capParsed = JSON.parse(capOut.trim().split('\n').pop());
  assert.ok(capParsed.capDeltaBytes < 16 * 1024 * 1024);

  // 2) Isolated child process verifying full lazy lifecycle + positive control allocate(1).
  const lifecycleScript = `
    import assert from 'node:assert/strict';
    import { getMemoryCapabilities } from ${JSON.stringify(capabilityUrl)};
    import { HeapManager } from ${JSON.stringify(heapManagerUrl)};
    const base = process.memoryUsage().arrayBuffers;
    const caps = await getMemoryCapabilities();
    assert.equal(caps.strategy, 'SEGMENTED');
    const hm = new HeapManager();
    await hm.init();
    await hm.init();
    const zeroAlloc = hm.allocate(0);
    assert.equal(zeroAlloc.size, 0);
    hm.reset();
    const lazyDelta = process.memoryUsage().arrayBuffers - base;
    assert.equal(hm.getStats().segmentCount, 0);
    assert.ok(lazyDelta < 16 * 1024 * 1024, 'Lazy lifecycle allocated ' + lazyDelta + ' bytes');

    // Positive control: a 1-byte allocation must lazily allocate the backing segment (>= 512 MiB).
    const posAlloc = hm.allocate(1);
    assert.equal(posAlloc.size, 1);
    const posDelta = process.memoryUsage().arrayBuffers - base;
    assert.equal(hm.getStats().segmentCount, 1);
    assert.ok(posDelta >= 512 * 1024 * 1024, 'Positive control did not detect backing segment: ' + posDelta);
    console.log(JSON.stringify({ lazyDeltaBytes: lazyDelta, posDeltaBytes: posDelta }));
  `;
  const lifecycleOut = execFileSync(process.execPath, ['--input-type=module', '-e', lifecycleScript], {
    encoding: 'utf8',
  });
  const lifecycleParsed = JSON.parse(lifecycleOut.trim().split('\n').pop());
  assert.ok(lifecycleParsed.lazyDeltaBytes < 16 * 1024 * 1024);
  assert.ok(lifecycleParsed.posDeltaBytes >= 512 * 1024 * 1024);
}

// ============================================================================
// Capability + HeapManager: WebAssembly is never touched
// ============================================================================

{
  const origCompile = WebAssembly.compile;
  const origMemory = WebAssembly.Memory;
  let compileCalls = 0;
  let memoryCalls = 0;

  WebAssembly.compile = async (..._args) => {
    compileCalls += 1;
    throw new Error('WebAssembly.compile must not be called');
  };
  WebAssembly.Memory = function SpyWebAssemblyMemory(..._args) {
    memoryCalls += 1;
    throw new Error('WebAssembly.Memory must not be called');
  };

  try {
    const caps = await getMemoryCapabilities();
    assert.equal(compileCalls, 0, 'getMemoryCapabilities must not call WebAssembly.compile');
    assert.equal(memoryCalls, 0, 'getMemoryCapabilities must not call WebAssembly.Memory');
    assert.equal(caps.hasMemory64, false);
    assert.equal(caps.maxHeapSize, null);
    assert.equal(caps.strategy, 'SEGMENTED');
    assert.ok(caps.segmentedLimits !== null);
    assert.ok(caps.segmentedLimits.maxSegmentSize > 0);
    assert.ok(caps.segmentedLimits.recommendedSegments >= 1);

    const hm = new HeapManager();
    await hm.init();
    assert.equal(compileCalls, 0, 'HeapManager.init must not call WebAssembly.compile');
    assert.equal(memoryCalls, 0, 'HeapManager.init must not call WebAssembly.Memory');
    const stats = hm.getStats();
    assert.equal(stats.strategy, 'SEGMENTED');
    assert.equal(stats.memory64HeapSize, 0);
    assert.equal(stats.segmentCount, 0);
    assert.equal(stats.totalAllocated, 0);
  } finally {
    WebAssembly.compile = origCompile;
    WebAssembly.Memory = origMemory;
  }
}

// ============================================================================
// Capability + HeapManager: succeeds when globalThis.WebAssembly is undefined
// ============================================================================

{
  const origDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'WebAssembly');
  globalThis.WebAssembly = undefined;

  try {
    const caps = await getMemoryCapabilities();
    assert.equal(caps.hasMemory64, false);
    assert.equal(caps.maxHeapSize, null);
    assert.equal(caps.strategy, 'SEGMENTED');
    assert.ok(caps.segmentedLimits !== null);
    assert.ok(caps.segmentedLimits.maxSegmentSize > 0);
    assert.ok(caps.segmentedLimits.recommendedSegments >= 1);

    const hm = new HeapManager();
    await hm.init();
    const stats = hm.getStats();
    assert.equal(stats.strategy, 'SEGMENTED');
    assert.equal(stats.memory64HeapSize, 0);
    assert.equal(stats.segmentCount, 0);
  } finally {
    if (origDescriptor) {
      Object.defineProperty(globalThis, 'WebAssembly', origDescriptor);
    }
  }
}

console.log('heap-manager.test: ok');
