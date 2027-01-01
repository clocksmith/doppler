import { createTensor } from '../../tensor.js';
import { acquireBuffer, releaseBuffer } from '../../../memory/buffer-pool.js';
import { createPipeline } from '../pipeline-cache.js';
import { createUniformBufferWithView } from '../uniform-utils.js';
import { dispatch, recordDispatch } from '../dispatch.js';
import { getDevice } from '../../device.js';
import { destroyAfterSubmit } from '../kernel-execution.js';

export async function runLayerNormBackward(input, weight, gradOutput, options = {}) {
  const {
    numTokens,
    hiddenSize,
    eps = 1e-5,
    outputBuffer = null,
    gradWeightBuffer = null,
    gradBiasBuffer = null,
  } = options;

  if (!numTokens || !hiddenSize) {
    throw new Error('layernorm backward requires numTokens and hiddenSize');
  }

  const device = getDevice();
  const outputSize = numTokens * hiddenSize * 4; // f32
  const weightGradSize = hiddenSize * 4;
  const ownsOutput = !outputBuffer;
  const ownsWeightGrad = !gradWeightBuffer;
  const ownsBiasGrad = !gradBiasBuffer;

  let outputBuf = outputBuffer;
  let weightGradBuf = gradWeightBuffer;
  let biasGradBuf = gradBiasBuffer;
  let uniformBuffer = null;
  let dispatchAttempted = false;
  let completed = false;

  try {
    if (!outputBuf) {
      outputBuf = acquireBuffer(outputSize, undefined, 'layernorm_backward_output');
    }
    if (!weightGradBuf) {
      weightGradBuf = acquireBuffer(weightGradSize, undefined, 'layernorm_backward_weight_grad');
    }
    if (!biasGradBuf) {
      biasGradBuf = acquireBuffer(weightGradSize, undefined, 'layernorm_backward_bias_grad');
    }

    // Zero out atomics
    device.queue.writeBuffer(weightGradBuf, 0, new Float32Array(hiddenSize));
    device.queue.writeBuffer(biasGradBuf, 0, new Float32Array(hiddenSize));

    const pipeline = await createPipeline('layernorm_backward', 'default');

    uniformBuffer = createUniformBufferWithView(
      'layernorm_backward_uniforms',
      16,
      (view) => {
        view.setUint32(0, hiddenSize, true);
        view.setUint32(4, numTokens, true);
        view.setFloat32(8, eps, true);
      },
      null,
      device
    );

    const bindGroup = device.createBindGroup({
      label: 'layernorm_backward_bind_group',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: input.buffer } },
        { binding: 2, resource: { buffer: weight.buffer } },
        { binding: 3, resource: { buffer: gradOutput.buffer } },
        { binding: 4, resource: { buffer: outputBuf } },
        { binding: 5, resource: { buffer: weightGradBuf } },
        { binding: 6, resource: { buffer: biasGradBuf } },
      ],
    });

    const workgroups = numTokens; // 1 workgroup per token
    dispatchAttempted = true;
    dispatch(device, pipeline, bindGroup, workgroups, 'layernorm_backward');

    completed = true;
    return {
      gradInput: createTensor(outputBuf, 'f32', [numTokens, hiddenSize], 'layernorm_backward_output'),
      gradWeight: createTensor(weightGradBuf, 'f32', [hiddenSize], 'layernorm_backward_weight_grad'),
      gradBias: createTensor(biasGradBuf, 'f32', [hiddenSize], 'layernorm_backward_bias_grad'),
    };
  } finally {
    if (uniformBuffer) {
      if (dispatchAttempted) {
        destroyAfterSubmit(device, uniformBuffer);
      } else {
        uniformBuffer.destroy();
      }
    }
    if (!completed) {
      if (ownsOutput && outputBuf) releaseBuffer(outputBuf);
      if (ownsWeightGrad && weightGradBuf) releaseBuffer(weightGradBuf);
      if (ownsBiasGrad && biasGradBuf) releaseBuffer(biasGradBuf);
    }
  }
}

export async function recordLayerNormBackward(recorder, input, weight, gradOutput, options = {}) {
  const {
    numTokens,
    hiddenSize,
    eps = 1e-5,
    outputBuffer = null,
    gradWeightBuffer = null,
    gradBiasBuffer = null,
  } = options;

  if (!numTokens || !hiddenSize) {
    throw new Error('layernorm backward requires numTokens and hiddenSize');
  }

  const device = recorder.device;
  const outputSize = numTokens * hiddenSize * 4; // f32
  const weightGradSize = hiddenSize * 4;
  const ownsOutput = !outputBuffer;
  const ownsWeightGrad = !gradWeightBuffer;
  const ownsBiasGrad = !gradBiasBuffer;

  let outputBuf = outputBuffer;
  let weightGradBuf = gradWeightBuffer;
  let biasGradBuf = gradBiasBuffer;
  let weightGradCleared = false;
  let biasGradCleared = false;
  let dispatchRecorded = false;
  let completed = false;

  try {
    if (!outputBuf) {
      outputBuf = acquireBuffer(outputSize, undefined, 'layernorm_backward_output');
    }
    if (!weightGradBuf) {
      weightGradBuf = acquireBuffer(weightGradSize, undefined, 'layernorm_backward_weight_grad');
    }
    if (!biasGradBuf) {
      biasGradBuf = acquireBuffer(weightGradSize, undefined, 'layernorm_backward_bias_grad');
    }

    const encoder = recorder.getEncoder();
    weightGradCleared = true;
    encoder.clearBuffer(weightGradBuf, 0, weightGradSize);
    biasGradCleared = true;
    encoder.clearBuffer(biasGradBuf, 0, weightGradSize);

    const pipeline = await createPipeline('layernorm_backward', 'default');

    const uniformBuffer = createUniformBufferWithView(
      'layernorm_backward_uniforms',
      16,
      (view) => {
        view.setUint32(0, hiddenSize, true);
        view.setUint32(4, numTokens, true);
        view.setFloat32(8, eps, true);
      },
      recorder
    );

    const bindGroup = device.createBindGroup({
      label: 'layernorm_backward_bind_group',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: input.buffer } },
        { binding: 2, resource: { buffer: weight.buffer } },
        { binding: 3, resource: { buffer: gradOutput.buffer } },
        { binding: 4, resource: { buffer: outputBuf } },
        { binding: 5, resource: { buffer: weightGradBuf } },
        { binding: 6, resource: { buffer: biasGradBuf } },
      ],
    });

    const workgroups = numTokens;
    dispatchRecorded = true;
    recordDispatch(recorder, pipeline, bindGroup, workgroups, 'layernorm_backward');

    completed = true;
    return {
      gradInput: createTensor(outputBuf, 'f32', [numTokens, hiddenSize], 'layernorm_backward_output'),
      gradWeight: createTensor(weightGradBuf, 'f32', [hiddenSize], 'layernorm_backward_weight_grad'),
      gradBias: createTensor(biasGradBuf, 'f32', [hiddenSize], 'layernorm_backward_bias_grad'),
    };
  } finally {
    if (!completed) {
      if (ownsOutput && outputBuf) {
        if (dispatchRecorded) {
          recorder.trackTemporaryBuffer(outputBuf);
        } else {
          releaseBuffer(outputBuf);
        }
      }
      if (ownsWeightGrad && weightGradBuf) {
        if (weightGradCleared || dispatchRecorded) {
          recorder.trackTemporaryBuffer(weightGradBuf);
        } else {
          releaseBuffer(weightGradBuf);
        }
      }
      if (ownsBiasGrad && biasGradBuf) {
        if (biasGradCleared || dispatchRecorded) {
          recorder.trackTemporaryBuffer(biasGradBuf);
        } else {
          releaseBuffer(biasGradBuf);
        }
      }
    }
  }
}
