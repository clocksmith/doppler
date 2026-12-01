import assert from 'node:assert/strict';
import test from 'node:test';

import { classifyProviderFailure, FAILURE_CLASSES } from '../../src/client/failure-taxonomy.js';
import { ERROR_CODES, createDopplerError } from '../../src/errors/doppler-error.js';
import {
  P2P_TRANSPORT_ERROR_CODES, createP2PTransportError, normalizeP2PTransportError,
} from '../../src/experimental/distribution/p2p-transport-contract.js';
import { AbortError } from '../../src/inference/pipelines/text/contracts/abort-contract.js';
import { installDeviceMemoryAccounting, setDeviceMemoryBudget } from '../../src/memory/device-budget.js';

test('peer errors: an abort stays an abort whatever its text says', () => {
  for (const message of ['timeout', 'peer unavailable', 'deadline exceeded', 'stopped']) {
    const error = normalizeP2PTransportError(new DOMException(message, 'AbortError'));
    assert.equal(error.code, P2P_TRANSPORT_ERROR_CODES.aborted);
    assert.equal(error.retryable, false);
  }
  assert.equal(normalizeP2PTransportError(new Error('timeout')).code, P2P_TRANSPORT_ERROR_CODES.timeout);
});

test('errors that carry a code are classified by it and keep it', () => {
  const budget = refusedAllocation();
  const expected = [
    [budget, 'RESOURCE_EXHAUSTED', FAILURE_CLASSES.GPU_OOM],
    [Object.assign(new Error('replaced'), { code: 'COMMAND_DEVICE_LOST' }), 'COMMAND_DEVICE_LOST', FAILURE_CLASSES.GPU_DEVICE_LOST],
    [createDopplerError(ERROR_CODES.RESIDENT_PREPARATION_TIMEOUT, 'late'), ERROR_CODES.RESIDENT_PREPARATION_TIMEOUT, FAILURE_CLASSES.GPU_TIMEOUT],
    [createP2PTransportError(P2P_TRANSPORT_ERROR_CODES.timeout, 'shard 3 timeout'), P2P_TRANSPORT_ERROR_CODES.timeout, FAILURE_CLASSES.MODEL_LOAD_FAILED],
    [createP2PTransportError(P2P_TRANSPORT_ERROR_CODES.policyDenied, 'denied'), P2P_TRANSPORT_ERROR_CODES.policyDenied, FAILURE_CLASSES.POLICY_DENIED],
    [createP2PTransportError(P2P_TRANSPORT_ERROR_CODES.aborted, 'aborted'), P2P_TRANSPORT_ERROR_CODES.aborted, FAILURE_CLASSES.CANCELLED],
    [createDopplerError(ERROR_CODES.DISTRIBUTION_SHARD_HASH_MISMATCH, 'bytes'), ERROR_CODES.DISTRIBUTION_SHARD_HASH_MISMATCH, FAILURE_CLASSES.MODEL_LOAD_FAILED],
    [new AbortError('manifest load timeout'), 'ABORT_ERR', FAILURE_CLASSES.CANCELLED],
    [Object.assign(new AbortError(), { code: 'COMMAND_ABORTED' }), 'COMMAND_ABORTED', FAILURE_CLASSES.CANCELLED],
  ];
  for (const [error, code, failureClass] of expected) {
    const failure = classifyProviderFailure(error);
    assert.deepEqual([failure.failureCode, failure.failureClass], [code, failureClass], error.message);
  }
  // Uncoded errors keep their text classification.
  assert.equal(classifyProviderFailure(new Error('WebGPU out of memory during prefill')).failureClass, FAILURE_CLASSES.GPU_OOM);
  assert.equal(classifyProviderFailure(new Error('nothing known')).failureClass, FAILURE_CLASSES.UNKNOWN);
});

function refusedAllocation() {
  const device = { createBuffer: () => ({ destroy() {} }) };
  installDeviceMemoryAccounting(device);
  setDeviceMemoryBudget(device, 16);
  try {
    device.createBuffer({ size: 32, label: 'weights' });
  } catch (error) {
    return error;
  }
  return assert.fail('the budget must refuse the allocation');
}
