// Descriptor capture must precede model load. Request tracing records only commands which
// reach the observed queue. All IDs are request-local WebGPU handle identities.
import assert from 'node:assert/strict';
import { getPipelineProvenance } from '../src/gpu/kernels/pipeline-cache.js';
import { LOOP_CONV_BUFFER_KINDS } from '../src/inference/pipelines/text/loop/loop-session.js';
import { hook } from './inkling-kernel-timestamps.js';

function writeBytes(data, offset = 0, size) {
  const view = ArrayBuffer.isView(data);
  const elementBytes = view ? data.BYTES_PER_ELEMENT ?? 1 : 1;
  const length = size === undefined ? data.byteLength - offset * elementBytes : size * elementBytes;
  return new Uint8Array(view ? data.buffer : data, (view ? data.byteOffset : 0) + offset * elementBytes, length);
}

function observeMethods(target, methods) {
  return new Proxy(target, { get(object, name) {
    const value = Reflect.get(object, name, object);
    if (typeof value !== 'function') return value;
    if (Object.hasOwn(methods, name)) return (...args) => methods[name](value.bind(object), ...args);
    if (['pushDebugGroup', 'popDebugGroup', 'insertDebugMarker'].includes(name)) return value.bind(object);
    throw new Error('Uncaptured GPU method: ' + String(name));
  } });
}

export function installReceiptGpu(device, store) {
  const shaders = new WeakMap(), pipelines = new WeakMap(), groups = new WeakMap();
  const bufferIds = new WeakMap(), pipelineIds = new WeakMap(), groupIds = new WeakMap(), packets = new WeakMap();
  const buffers = [], usedPipelines = [], usedGroups = [], events = [], states = [], slotWrites = [];
  const restore = [];
  let active = false, nextEncoder = 0, nextBuffer = 0, phase = 'request';
  function bufferId(buffer) {
    assert(buffer && Number.isSafeInteger(buffer.size), 'Unobservable GPU buffer');
    if (!bufferIds.has(buffer)) {
      bufferIds.set(buffer, buffers.length);
      buffers.push({ size: buffer.size, usage: buffer.usage, label: buffer.label ?? null });
    }
    return bufferIds.get(buffer);
  }
  function pipelineId(p) {
    if (!pipelineIds.has(p)) {
      const descriptor = pipelines.get(p);
      assert(descriptor?.shader && descriptor.entryPoint, 'Missing compiled shader or entry point for submitted pipeline');
      pipelineIds.set(p, usedPipelines.length);
      usedPipelines.push({ ...descriptor, registeredVariant: getPipelineProvenance(p) });
    }
    return pipelineIds.get(p);
  }
  function groupId(g) {
    if (g === null) return null;
    if (!groupIds.has(g)) {
      const desc = groups.get(g);
      assert(desc, 'Missing bind-group descriptor for submitted dispatch');
      groupIds.set(g, usedGroups.length);
      usedGroups.push({ label: desc.label, entries: desc.entries.map(e => {
        const r = e.resource;
        assert(r?.buffer || Number.isSafeInteger(r?.size), 'Uncaptured nonbuffer binding');
        return { binding: e.binding, buffer: bufferId(r.buffer ?? r), offset: r.offset ?? 0,
          size: r.size ?? ((r.buffer ?? r).size - (r.offset ?? 0)) };
      }) });
    }
    return groupIds.get(g);
  }
  function wrapPass(pass, ops, desc) {
    ops.push({ op: 'beginComputePass', label: desc?.label ?? null });
    assert(!desc?.timestampWrites, 'Uncaptured timestamp writes in compute pass');
    return observeMethods(pass, {
      setPipeline(fn, pipeline) { fn(pipeline); ops.push({ op: 'setPipeline', pipeline: pipelineId(pipeline) }); },
      setBindGroup(fn, index, group, offsets, start, length) {
        const args = [index, group];
        if (offsets !== undefined) args.push(offsets);
        if (start !== undefined) args.push(start, length);
        fn(...args);
        const all = Array.from(offsets ?? []);
        ops.push({ op: 'setBindGroup', index, group: groupId(group), dynamicOffsets: start === undefined ? all : all.slice(start, start + length) });
      },
      dispatchWorkgroups(fn, x, y = 1, z = 1) { fn(x, y, z); ops.push({ op: 'dispatch', workgroups: [x, y, z] }); },
      dispatchWorkgroupsIndirect(fn, buffer, offset) { fn(buffer, offset); ops.push({ op: 'indirect', buffer: bufferId(buffer), offset }); },
      end(fn) { fn(); ops.push({ op: 'endComputePass' }); },
    });
  }
  try {
    restore.push(hook(device, 'createShaderModule', fn => function (d) {
      const module = fn.call(this, d);
      assert.equal(typeof d.code, 'string');
      shaders.set(module, store.put(d.code));
      return module;
    }));
    for (const method of ['createComputePipeline', 'createComputePipelineAsync']) {
      restore.push(hook(device, method, fn => function (d) {
        const desc = { label: d.label ?? null, shader: shaders.get(d.compute.module), entryPoint: d.compute.entryPoint ?? null,
          constants: structuredClone(d.compute.constants ?? {}) };
        const save = p => { pipelines.set(p, desc); return p; };
        const result = fn.call(this, d);
        return method.endsWith('Async') ? result.then(save) : save(result);
      }));
    }
    restore.push(hook(device, 'createBindGroup', fn => function (d) {
      const entries = Array.from(d.entries);
      const group = fn.call(this, { ...d, entries });
      groups.set(group, { label: d.label ?? null, entries: entries.map(e => ({
        binding: e.binding, resource: e.resource?.buffer ? { buffer: e.resource.buffer, offset: e.resource.offset, size: e.resource.size } : e.resource,
      })) });
      return group;
    }));
    restore.push(hook(device, 'createCommandEncoder', fn => function (...args) {
      const encoder = fn.apply(this, args);
      if (!active) return encoder;
      const ops = [], id = nextEncoder++, origin = phase;
      return observeMethods(encoder, {
        beginComputePass(begin, desc) { return wrapPass(begin(desc), ops, desc); },
        copyBufferToBuffer(copy, ...params) {
          const [src, a, b, c, d] = params;
          const compact = typeof a !== 'number';
          const srcOffset = compact ? 0 : a, dst = compact ? a : b, dstOffset = compact ? 0 : c ?? 0;
          const size = (compact ? b : d) ?? Math.min(src.size - srcOffset, dst.size - dstOffset);
          copy(...params);
          ops.push({ op: 'copy', src: bufferId(src), srcOffset, dst: bufferId(dst), dstOffset, size });
        },
        clearBuffer(clear, buffer, offset = 0, size = buffer.size - offset) {
          clear(buffer, offset, size); ops.push({ op: 'clear', buffer: bufferId(buffer), offset, size });
        },
        finish(finish, ...opts) {
          const command = finish(...opts);
          packets.set(command, { id: nextBuffer++, encoder: id, origin, label: args[0]?.label ?? null, ops });
          return command;
        },
      });
    }));
    restore.push(hook(device.queue, 'submit', fn => function (commands) {
      const list = Array.from(commands);
      const result = fn.call(this, list);
      if (active) {
        const commandBuffers = list.map(c => { assert(packets.has(c), 'Submitted an unobserved command buffer'); return packets.get(c); });
        events.push({ op: 'submit', phase, commandBuffers });
      }
      return result;
    }));
    restore.push(hook(device.queue, 'writeBuffer', fn => function (buffer, offset, data, dataOffset, size) {
      if (active) {
        const dataRef = store.put(writeBytes(data, dataOffset, size));
        const result = fn.apply(this, arguments);
        events.push({ op: 'write', phase, buffer: bufferId(buffer), offset, data: dataRef });
        return result;
      }
      return fn.apply(this, arguments);
    }));
    for (const name of ['writeTexture', 'copyExternalImageToTexture']) {
      if (typeof device.queue[name] === 'function') restore.push(hook(device.queue, name, fn => function (...args) {
        assert(!active, 'Uncaptured GPU queue method ' + name); return fn.apply(this, args);
      }));
    }
  } catch (e) { for (const undo of restore.reverse()) undo(); throw e; }
  return {
    start() { assert(!active); active = true; },
    phase(value) { phase = value; },
    slotWrite(step, span, state) {
      const slot = step.stateSlotId, spec = state.kvCache.layerSpecs[slot], session = state.loopSession;
      const layer = state.kvCache.layers[slot];
      slotWrites.push({ phase, slot, startPos: span.startPos, rows: span.numTokens,
        queueEventsSeenAtHostCallback: events.length, keys: bufferId(layer.keysGPU), values: bufferId(layer.valuesGPU),
        firstPhysicalRow: spec.layout === 'ring' ? span.startPos % spec.capacityTokens : span.startPos,
        conv: Object.fromEntries(LOOP_CONV_BUFFER_KINDS.map(kind => [kind, {
          buffer: bufferId(session.getBuffer(kind)), offsetBytes: 4 * session.getSlotOffsetFloats(kind, slot),
          sizeBytes: 4 * session.strides[kind],
        }])) });
    },
    state(name, state) {
      const cache = state.kvCache, session = state.loopSession;
      const snapshot = { name, phase, seqLen: state.currentSeqLen, slotSeqLens: Array.from(session.slotSeqLens),
        kv: cache.layers.map((layer, i) => ({ ...cache.layerSpecs[i], keys: bufferId(layer.keysGPU), values: bufferId(layer.valuesGPU), seqLen: layer.seqLen })),
        conv: Object.fromEntries(LOOP_CONV_BUFFER_KINDS.map(kind => [kind, { live: bufferId(session.getBuffer(kind)), strideBytes: 4 * session.strides[kind],
          shadow: session.shadowBuffers?.[kind] ? bufferId(session.shadowBuffers[kind]) : null }])),
        journal: cache._journalBuffer ? bufferId(cache._journalBuffer) : null };
      states.push(snapshot);
    },
    finish() { active = false; return { events, buffers, groups: usedGroups, pipelines: usedPipelines, states, slotWrites }; },
    close() { active = false; for (const undo of restore.splice(0).reverse()) undo(); },
  };
}
