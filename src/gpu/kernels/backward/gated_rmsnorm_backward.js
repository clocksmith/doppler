import { getDevice } from '../../device.js';
import { acquireBuffer, releaseBuffer } from '../../../memory/buffer-pool.js';
import { createTensor } from '../../tensor.js';
import { dispatch, recordDispatch } from '../dispatch.js';
import { createPipeline } from '../pipeline-cache.js';
import { createUniformBufferWithView } from '../uniform-utils.js';
import { destroyAfterSubmit } from '../kernel-execution.js';

function validate(input, gate, weight, gradOutput, options) {
  const rows = Math.floor(Number(options?.rows));
  const width = Math.floor(Number(options?.width));
  const eps = Number(options?.eps);
  if (rows < 1 || width < 1 || !Number.isFinite(eps) || eps <= 0) {
    throw new Error('gated RMSNorm backward requires rows, width, and positive eps.');
  }
  for (const [label, tensor] of [
    ['input', input],
    ['gate', gate],
    ['weight', weight],
    ['gradOutput', gradOutput],
  ]) {
    if (tensor?.dtype !== 'f32') {
      throw new Error(`gated RMSNorm backward requires f32 ${label}.`);
    }
  }
  return { rows, width, eps };
}

async function execute(recorder, input, gate, weight, gradOutput, options = {}) {
  const dims = validate(input, gate, weight, gradOutput, options);
  const device = recorder?.device || getDevice();
  if (!device) throw new Error('gated RMSNorm backward requires an active GPU device.');
  const outputBytes = dims.rows * dims.width * 4;
  const ownsGradInput = !options.gradInputBuffer;
  const ownsGradGate = !options.gradGateBuffer;

  let gradInputBuf = options.gradInputBuffer || null;
  let gradGateBuf = options.gradGateBuffer || null;
  let uniformBuffer = null;
  let dispatchAttempted = false;
  let completed = false;

  try {
    if (!gradInputBuf) {
      gradInputBuf = acquireBuffer(outputBytes, undefined, 'gated_rmsnorm_backward_input');
    }
    if (!gradGateBuf) {
      gradGateBuf = acquireBuffer(outputBytes, undefined, 'gated_rmsnorm_backward_gate');
    }
    const pipeline = await createPipeline('gated_rmsnorm_backward', 'default');
    uniformBuffer = createUniformBufferWithView(
      'gated_rmsnorm_backward_uniforms',
      16,
      (view) => {
        view.setUint32(0, dims.rows, true);
        view.setUint32(4, dims.width, true);
        view.setFloat32(8, dims.eps, true);
      },
      recorder || null,
      device
    );
    const bindGroup = device.createBindGroup({
      label: 'gated_rmsnorm_backward_bind_group',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: input.buffer } },
        { binding: 2, resource: { buffer: gate.buffer } },
        { binding: 3, resource: { buffer: weight.buffer } },
        { binding: 4, resource: { buffer: gradOutput.buffer } },
        { binding: 5, resource: { buffer: gradInputBuf } },
        { binding: 6, resource: { buffer: gradGateBuf } },
      ],
    });
    dispatchAttempted = true;
    if (recorder) {
      recordDispatch(recorder, pipeline, bindGroup, dims.rows, 'gated_rmsnorm_backward');
    } else {
      dispatch(device, pipeline, bindGroup, dims.rows, 'gated_rmsnorm_backward');
    }
    completed = true;
    return {
      gradInput: createTensor(
        gradInputBuf,
        'f32',
        [dims.rows, dims.width],
        'gated_rmsnorm_backward_input'
      ),
      gradGate: createTensor(
        gradGateBuf,
        'f32',
        [dims.rows, dims.width],
        'gated_rmsnorm_backward_gate'
      ),
    };
  } finally {
    if (!recorder && uniformBuffer) {
      if (dispatchAttempted) {
        destroyAfterSubmit(device, uniformBuffer);
      } else {
        uniformBuffer.destroy();
      }
    }
    if (!completed) {
      if (ownsGradInput && gradInputBuf) {
        if (recorder && dispatchAttempted) {
          recorder.trackTemporaryBuffer(gradInputBuf);
        } else {
          releaseBuffer(gradInputBuf);
        }
      }
      if (ownsGradGate && gradGateBuf) {
        if (recorder && dispatchAttempted) {
          recorder.trackTemporaryBuffer(gradGateBuf);
        } else {
          releaseBuffer(gradGateBuf);
        }
      }
    }
  }
}

export function runGatedRmsNormBackward(input, gate, weight, gradOutput, options = {}) {
  return execute(null, input, gate, weight, gradOutput, options);
}

export function recordGatedRmsNormBackward(recorder, input, gate, weight, gradOutput, options = {}) {
  return execute(recorder, input, gate, weight, gradOutput, options);
}
