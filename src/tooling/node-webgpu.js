import { readFileSync } from 'node:fs';
import { getRuntimeConfig } from '../config/runtime.js';
import {
  createConfigInvalidError,
  normalizeNodeWebGpuPollIntervalMs,
} from '../config/param-validator.js';
import { installNodeWebGpuPollThrottle } from './node-webgpu-poll-throttle.js';

const CONFIG_INVALID_CODE = 'DOPPLER_CONFIG_INVALID';

const PROVIDER_CONTRACT_SPECIFIER = './provider-v1-contract.js';
const PROVIDER_CONTRACT_SCHEMA = 'doe.webgpu-provider/v1';
const DEFAULT_PROVIDER_CONFIG_URL = new URL(
  './node-webgpu-provider.v1.json',
  import.meta.url,
);
const WEBGPU_GLOBAL_BINDINGS = Object.freeze({
  GPUBufferUsage: 'globals.GPUBufferUsage',
  GPUShaderStage: 'globals.GPUShaderStage',
  GPUMapMode: 'globals.GPUMapMode',
  GPUTextureUsage: 'globals.GPUTextureUsage',
});

let ownedProviderSession = null;
let ownedPollThrottleState = null;
let providerTransitionPending = false;
let openingProvider = null;

export function getNodeWebGpuPollThrottleState() {
  return ownedPollThrottleState ? { ...ownedPollThrottleState } : null;
}

function formatPollInterval(intervalMs) {
  return intervalMs > 0 ? `${intervalMs} ms` : 'off (0)';
}

function resolveRequestedPollIntervalMs(options = {}) {
  const explicitRaw = options?.pollIntervalMs !== undefined
    ? options.pollIntervalMs
    : options?.runtimeConfig?.shared?.tooling?.nodeWebGpuPollIntervalMs;
  if (explicitRaw !== undefined && explicitRaw !== null) {
    return {
      specified: true,
      explicit: true,
      intervalMs: normalizeNodeWebGpuPollIntervalMs(explicitRaw),
    };
  }
  const globalRaw = getRuntimeConfig()?.shared?.tooling?.nodeWebGpuPollIntervalMs;
  const globalInterval = normalizeNodeWebGpuPollIntervalMs(globalRaw ?? null);
  return {
    specified: globalRaw !== null && globalRaw !== undefined,
    explicit: false,
    intervalMs: globalInterval,
  };
}

export function assertNodeWebGpuPollThrottleCompatibility(options = {}) {
  const req = resolveRequestedPollIntervalMs(options);
  if (ownedProviderSession === null) {
    if (req.intervalMs > 0 && typeof globalThis.navigator !== 'undefined' && globalThis.navigator?.gpu) {
      throw createConfigInvalidError(
        `DopplerConfigError: runtime.shared.tooling.nodeWebGpuPollIntervalMs (${req.intervalMs} ms) requires Doppler to open Node's "webgpu" provider itself, but navigator.gpu was already provided by the host program.`,
      );
    }
    return;
  }

  const activeIntervalMs = ownedPollThrottleState?.active ? ownedPollThrottleState.intervalMs : 0;
  const activeProviderId = ownedProviderSession.receipt?.selectedProviderId ?? null;

  if (req.intervalMs > 0 && activeProviderId !== 'webgpu') {
    throw createConfigInvalidError(
      `DopplerConfigError: runtime.shared.tooling.nodeWebGpuPollIntervalMs (${req.intervalMs} ms) is only supported for Node's "webgpu" provider, but the active provider is "${activeProviderId ?? 'unknown'}".`,
    );
  }

  if (req.specified && req.intervalMs !== activeIntervalMs) {
    throw createConfigInvalidError(
      `DopplerConfigError: runtime.shared.tooling.nodeWebGpuPollIntervalMs requested ${formatPollInterval(req.intervalMs)}, ` +
      `but Doppler already opened Node WebGPU with ${formatPollInterval(activeIntervalMs)}. ` +
      'This option applies per process and must be set before the first load (or after releaseNodeWebGPU()).',
    );
  }
}

function readDefaultProviderOptions() {
  const parsed = JSON.parse(readFileSync(DEFAULT_PROVIDER_CONFIG_URL, 'utf8'));
  if (parsed?.schema !== PROVIDER_CONTRACT_SCHEMA) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_CONFIG_INVALID',
      `default Node WebGPU provider config must declare schema "${PROVIDER_CONTRACT_SCHEMA}".`,
      { stage: 'configuration' },
    );
  }
  const { schema: _schema, ...providerOptions } = parsed;
  return providerOptions;
}

// Dawn withholds shader-f16 on NVIDIA Vulkan drivers older than 615.71 unless
// vulkan_enable_f16_on_nvidia is set. Jetson Orin ships 540.4 (shaderFloat16 and
// storageBuffer16BitAccess true): without the toggle every f16 path widens to
// f32. Qualified on Orin with Qwen 4 35B: exact 32-token greedy parity.
// probeShaderF16 (src/gpu/device.js) still disables f16 if a compile fails.
export const DEFAULT_CREATE_ARGS = Object.freeze(['enable-dawn-features=allow_unsafe_apis,vulkan_enable_f16_on_nvidia']);

function environmentProviderOptions(defaultOptions) {
  const moduleSpecifier = typeof process.env.DOPPLER_NODE_WEBGPU_MODULE === 'string'
    ? process.env.DOPPLER_NODE_WEBGPU_MODULE.trim()
    : '';
  if (!moduleSpecifier) return defaultOptions;

  const rawArgs = typeof process.env.DOPPLER_NODE_WEBGPU_PROVIDER_ARGS === 'string'
    ? process.env.DOPPLER_NODE_WEBGPU_PROVIDER_ARGS.trim()
    : '';
  const createArgs = rawArgs
    ? rawArgs.split(',').map((value) => value.trim()).filter(Boolean)
    : [...DEFAULT_CREATE_ARGS];
  return {
    providers: [{
      id: moduleSpecifier,
      kind: 'module',
      module: moduleSpecifier,
      gpu: { kind: 'factory', path: 'create', args: [createArgs] },
      globals: { ...WEBGPU_GLOBAL_BINDINGS },
    }],
    adapterOptions: defaultOptions.adapterOptions,
    globals: defaultOptions.globals,
  };
}

async function loadProviderContract(specifier = PROVIDER_CONTRACT_SPECIFIER) {
  let contract;
  try {
    contract = await import(specifier);
  } catch (cause) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_CONTRACT_UNAVAILABLE',
      `Node WebGPU provider-v1 contract "${specifier}" is unavailable: ${cause?.message || String(cause)}`,
      { stage: 'contract.import', cause },
    );
  }
  if (
    contract.NODE_WEBGPU_PROVIDER_SCHEMA !== PROVIDER_CONTRACT_SCHEMA
    || typeof contract.openNodeWebGPU !== 'function'
  ) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_CONTRACT_INVALID',
      `Node WebGPU provider contract "${specifier}" does not implement ${PROVIDER_CONTRACT_SCHEMA}.`,
      { stage: 'contract.validate' },
    );
  }
  return contract;
}

function providerFromSpecifier(providerSpecifier, options = {}) {
  if (typeof providerSpecifier !== 'string' || providerSpecifier.trim().length === 0) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_CONFIG_INVALID',
      'providerSpecifier must be a non-empty string.',
      { stage: 'configuration' },
    );
  }
  const createArgs = options.createArgs ?? [...DEFAULT_CREATE_ARGS];
  if (!Array.isArray(createArgs)) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_CONFIG_INVALID',
      'provider createArgs must be an array.',
      { stage: 'configuration' },
    );
  }
  return {
    id: options.id ?? providerSpecifier,
    kind: 'module',
    module: providerSpecifier,
    gpu: options.gpu ?? { kind: 'factory', path: 'create', args: [createArgs] },
    globals: options.globals ?? { ...WEBGPU_GLOBAL_BINDINGS },
  };
}

function resultFromSession(session) {
  return {
    ok: true,
    provider: session.receipt.selectedProviderId,
    detail: null,
    module: session.module,
    session,
    receipt: session.receipt,
  };
}

export class DopplerNodeWebGPUError extends Error {
  constructor(code, message, options = {}) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = 'DopplerNodeWebGPUError';
    this.code = code;
    this.stage = options.stage ?? 'provider';
    this.receipt = options.receipt ?? null;
  }
}

export async function openNodeWebGPU(providerOptions, options = {}) {
  if (ownedProviderSession !== null || providerTransitionPending) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_ALREADY_ACTIVE',
      'a Doppler-owned Node WebGPU provider session is already active; release it before selecting another provider.',
      { stage: 'lifecycle' },
    );
  }
  const requestedPoll = resolveRequestedPollIntervalMs(options);
  providerTransitionPending = true;
  try {
    openingProvider = (async () => {
      const contract = await loadProviderContract(options.providerContractModule);
      const external = await contract.openNodeWebGPU(providerOptions);
      const selectedProviderId = external.receipt?.selectedProviderId ?? null;
      let pollThrottle = {
        active: false,
        intervalMs: 0,
        reason: 'disabled',
        uninstall() {},
      };
      if (requestedPoll.intervalMs > 0) {
        if (selectedProviderId !== 'webgpu') {
          await external.close().catch(() => {});
          throw createConfigInvalidError(
            `DopplerConfigError: runtime.shared.tooling.nodeWebGpuPollIntervalMs (${requestedPoll.intervalMs} ms) is only supported when Doppler opens Node's "webgpu" provider, but the selected provider is "${selectedProviderId ?? 'unknown'}".`,
          );
        }
        pollThrottle = installNodeWebGpuPollThrottle({
          gpu: external.gpu,
          adapter: external.adapter,
          intervalMs: requestedPoll.intervalMs,
        });
        if (!pollThrottle.active) {
          await external.close().catch(() => {});
          const detail = pollThrottle.reason === 'global-not-writable'
            ? 'globalThis.setImmediate is not writable'
            : pollThrottle.reason;
          throw createConfigInvalidError(
            `DopplerConfigError: runtime.shared.tooling.nodeWebGpuPollIntervalMs (${requestedPoll.intervalMs} ms) could not be enabled (${detail}).`,
          );
        }
      }
      const throttleSnapshot = {
        active: pollThrottle.active,
        intervalMs: pollThrottle.intervalMs,
        reason: pollThrottle.reason,
      };
      let closing = null;
      const session = {
        get gpu() { return external.gpu; },
        get adapter() { return external.adapter; },
        get module() { return external.module; },
        get receipt() { return external.receipt; },
        close() {
          if (closing) return closing;
          closing = Promise.resolve().then(() => {
            pollThrottle.uninstall();
            return external.close();
          }).then(() => {
            if (ownedProviderSession === session) {
              ownedProviderSession = null;
              ownedPollThrottleState = null;
            }
          }, error => { closing = null; throw error; });
          return closing;
        },
      };
      ownedProviderSession = session;
      ownedPollThrottleState = throttleSnapshot;
      return session;
    })();
    return await openingProvider;
  } finally { providerTransitionPending = false; openingProvider = null; }
}

export async function bootstrapNodeWebGPUProvider(providerSpecifier, options = {}) {
  const provider = options.provider ?? providerFromSpecifier(providerSpecifier, options);
  const session = await openNodeWebGPU({
    providers: [provider],
    adapterOptions: options.adapterOptions ?? null,
    globals: { mode: options.globalMode ?? 'replace' },
  }, options);
  return resultFromSession(session);
}

export async function bootstrapNodeWebGPU(options = {}) {
  if (ownedProviderSession !== null) {
    assertNodeWebGpuPollThrottleCompatibility(options);
    return resultFromSession(ownedProviderSession);
  }
  let providerOptions;
  try {
    providerOptions = options.providerOptions
      ?? environmentProviderOptions(readDefaultProviderOptions());
    const session = await openNodeWebGPU(providerOptions, options);
    return resultFromSession(session);
  } catch (error) {
    if (error?.code === CONFIG_INVALID_CODE) {
      throw error;
    }
    const receipt = error?.receipt ?? null;
    const lastAttempt = Array.isArray(receipt?.attempts)
      ? receipt.attempts[receipt.attempts.length - 1]
      : null;
    return {
      ok: false,
      provider: lastAttempt?.providerId ?? null,
      detail: error?.message || String(error),
      module: null,
      session: null,
      receipt,
      error,
    };
  }
}

export async function ensureNodeWebGPUAvailable(options = {}) {
  if (typeof globalThis.navigator !== 'undefined' && globalThis.navigator?.gpu) {
    assertNodeWebGpuPollThrottleCompatibility(options);
    return { ok: true, owned: ownedProviderSession !== null, result: null };
  }
  const result = await bootstrapNodeWebGPU(options);
  if (result.ok && globalThis.navigator?.gpu) {
    return { ok: true, owned: true, result };
  }
  return { ok: false, owned: false, result };
}

export async function releaseNodeWebGPU() {
  // A release requested during import/adapter creation must not leave a later
  // successful open orphaned. Selection itself is not cancellable WebGPU work.
  if (openingProvider) await openingProvider.catch(() => {});
  const session = ownedProviderSession;
  if (!session) {
    return { released: false, provider: null, reason: 'not-owned', receipt: null };
  }
  const provider = session.receipt?.selectedProviderId ?? null;
  try {
    await session.close();
    return { released: true, provider, reason: null, receipt: session.receipt };
  } catch (cause) {
    throw new DopplerNodeWebGPUError(
      'DOPPLER_PROVIDER_RELEASE_FAILED',
      `failed to release Node WebGPU provider "${provider}": ${cause?.message || String(cause)}`,
      { stage: 'lifecycle.release', cause, receipt: session.receipt },
    );
  }
}
