import assert from 'node:assert/strict';

import { runNodeCommand } from '../../src/tooling/node-command-runner.js';

const originalWebgpuModule = process.env.DOPPLER_NODE_WEBGPU_MODULE;
const originalBufferUsage = globalThis.GPUBufferUsage;
const originalShaderStage = globalThis.GPUShaderStage;

try {
  globalThis.GPUBufferUsage = undefined;
  globalThis.GPUShaderStage = undefined;
  process.env.DOPPLER_NODE_WEBGPU_MODULE = `doppler-webgpu-missing-${Date.now()}`;

  await assert.rejects(
    () => runNodeCommand({
      command: 'verify',
      suite: 'kernels',
    }),
    /node command: WebGPU runtime is incomplete in Node\./
  );

  // A failure inside the isolated run has the same error shape as in the browser runner.
  process.env.DOPPLER_NODE_WEBGPU_MODULE = `data:text/javascript,${encodeURIComponent(`
    export const globals = { GPUBufferUsage: { STORAGE: 128 }, GPUShaderStage: { COMPUTE: 4 }, GPUMapMode: { READ: 1 }, GPUTextureUsage: {} };
    export const create = () => ({ getPreferredCanvasFormat: () => 'bgra8unorm', requestAdapter: async () => ({
      features: new Set(), limits: {}, info: {}, requestDevice: async () => { throw new Error('no device'); } }) });
  `)}`;
  await assert.rejects(
    () => runNodeCommand({ command: 'verify', workload: 'inference', modelId: 'm', runtimeProfile: 'profiles/does-not-exist' }),
    (error) => error.name === 'ToolingCommandError' && error.code === 'runtime-config-not-found'
      && error.details?.surface === 'node' && /Failed to load runtime config/.test(error.message)
  );
} finally {
  if (originalBufferUsage === undefined) {
    delete globalThis.GPUBufferUsage;
  } else {
    globalThis.GPUBufferUsage = originalBufferUsage;
  }

  if (originalShaderStage === undefined) {
    delete globalThis.GPUShaderStage;
  } else {
    globalThis.GPUShaderStage = originalShaderStage;
  }

  if (originalWebgpuModule === undefined) {
    delete process.env.DOPPLER_NODE_WEBGPU_MODULE;
  } else {
    process.env.DOPPLER_NODE_WEBGPU_MODULE = originalWebgpuModule;
  }
}

console.log('node-command-runtime-gating.test: ok');
