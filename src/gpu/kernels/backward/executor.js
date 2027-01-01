import { getDevice } from '../../device.js';
import { createTensor, dtypeBytes } from '../../tensor.js';
import { releaseUniformBuffer } from '../../uniform-cache.js';
import { acquireBuffer, releaseBuffer } from '../../../memory/buffer-pool.js';
import { WORKGROUP_SIZES } from '../constants.js';
import { dispatch, recordDispatch } from '../dispatch.js';
import { destroyAfterSubmit } from '../kernel-execution.js';
import { createPipeline } from '../pipeline-cache.js';
import { createUniformBufferWithView } from '../uniform-utils.js';

export async function runBackwardKernel(
  opName,
  input,
  gradOutput,
  uniformSize,
  writeUniforms,
  options = {}
) {
  const device = getDevice();
  const { count, outputBuffer = null } = options;
  const bytesPerElement = dtypeBytes(gradOutput.dtype);
  const inferredCount = count ?? Math.floor(gradOutput.buffer.size / bytesPerElement);
  const pipeline = await createPipeline(opName, 'default');
  const outputSize = inferredCount * bytesPerElement;
  let outputBuf = outputBuffer;
  let uniformBuffer = null;
  let completed = false;
  try {
    if (!outputBuf) {
      outputBuf = acquireBuffer(outputSize, undefined, `${opName}_backward_output`);
    }
    uniformBuffer = createUniformBufferWithView(
      `${opName}_uniforms`,
      uniformSize,
      (view) => writeUniforms(view, inferredCount)
    );
    const bindGroup = device.createBindGroup({
      label: `${opName}_bind_group`,
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: input.buffer } },
        { binding: 2, resource: { buffer: gradOutput.buffer } },
        { binding: 3, resource: { buffer: outputBuf } },
      ],
    });
    const workgroups = Math.ceil(inferredCount / WORKGROUP_SIZES.DEFAULT);
    dispatch(device, pipeline, bindGroup, workgroups, opName);
    const result = createTensor(outputBuf, gradOutput.dtype, [...gradOutput.shape], `${opName}_output`);
    completed = true;
    return result;
  } finally {
    if (uniformBuffer) {
      releaseUniformBuffer(uniformBuffer);
    }
    if (!completed && !outputBuffer && outputBuf) {
      releaseBuffer(outputBuf);
    }
  }
}

export async function recordBackwardKernel(
  recorder,
  opName,
  input,
  gradOutput,
  uniformSize,
  writeUniforms,
  options = {}
) {
  const device = recorder.device;
  const { count, outputBuffer = null } = options;
  const bytesPerElement = dtypeBytes(gradOutput.dtype);
  const inferredCount = count ?? Math.floor(gradOutput.buffer.size / bytesPerElement);
  const pipeline = await createPipeline(opName, 'default');
  const outputSize = inferredCount * bytesPerElement;
  let outputBuf = outputBuffer;
  let completed = false;
  try {
    if (!outputBuf) {
      outputBuf = acquireBuffer(outputSize, undefined, `${opName}_backward_output`);
    }
    const uniformBuffer = createUniformBufferWithView(
      `${opName}_uniforms`,
      uniformSize,
      (view) => writeUniforms(view, inferredCount),
      recorder
    );
    const bindGroup = device.createBindGroup({
      label: `${opName}_bind_group`,
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: input.buffer } },
        { binding: 2, resource: { buffer: gradOutput.buffer } },
        { binding: 3, resource: { buffer: outputBuf } },
      ],
    });
    const workgroups = Math.ceil(inferredCount / WORKGROUP_SIZES.DEFAULT);
    recordDispatch(recorder, pipeline, bindGroup, workgroups, opName);
    const result = createTensor(outputBuf, gradOutput.dtype, [...gradOutput.shape], `${opName}_output`);
    completed = true;
    return result;
  } finally {
    if (!completed && !outputBuffer && outputBuf) {
      recorder.trackTemporaryBuffer(outputBuf);
    }
  }
}

export function createBackwardKernel(opName, spec) {
  const {
    uniformSize,
    writeUniforms,
    calcWorkgroups,
    outputBytes,
    outputShape,
    validate,
    dtype: specDtype,
    getDevice: useGetDevice,
  } = spec;

  async function run(...args) {
    const opts = args[args.length - 1];
    const inputs = args.slice(0, -1);
    if (validate) validate(opts);
    const { outputBuffer = null } = opts;
    const device = useGetDevice ? getDevice() : inputs[0].buffer.device;
    const outSize = outputBytes(opts);
    let outputBuf = outputBuffer;
    let uniformBuffer = null;
    let dispatchAttempted = false;
    let completed = false;
    try {
      if (!outputBuf) {
        outputBuf = acquireBuffer(outSize, undefined, `${opName}_output`);
      }
      const pipeline = await createPipeline(opName, 'default');
      uniformBuffer = createUniformBufferWithView(
        `${opName}_uniforms`,
        uniformSize,
        (view) => writeUniforms(view, opts),
        null,
        device
      );
      const entries = [{ binding: 0, resource: { buffer: uniformBuffer } }];
      for (let i = 0; i < inputs.length; i++) {
        entries.push({ binding: i + 1, resource: { buffer: inputs[i].buffer } });
      }
      entries.push({ binding: inputs.length + 1, resource: { buffer: outputBuf } });
      const bindGroup = device.createBindGroup({
        label: `${opName}_bind_group`,
        layout: pipeline.getBindGroupLayout(0),
        entries,
      });
      dispatchAttempted = true;
      dispatch(device, pipeline, bindGroup, calcWorkgroups(opts), opName);
      const dtype = specDtype ? specDtype(opts, inputs) : (inputs[0] ? inputs[0].dtype : 'f32');
      const result = createTensor(outputBuf, dtype, outputShape(opts), `${opName}_output`);
      completed = true;
      return result;
    } finally {
      if (uniformBuffer) {
        if (dispatchAttempted) {
          destroyAfterSubmit(device, uniformBuffer);
        } else {
          uniformBuffer.destroy();
        }
      }
      if (!completed && !outputBuffer && outputBuf) {
        releaseBuffer(outputBuf);
      }
    }
  }

  async function record(recorder, ...args) {
    const opts = args[args.length - 1];
    const inputs = args.slice(0, -1);
    if (validate) validate(opts);
    const { outputBuffer = null } = opts;
    const device = recorder.device;
    const outSize = outputBytes(opts);
    let outputBuf = outputBuffer;
    let completed = false;
    try {
      if (!outputBuf) {
        outputBuf = acquireBuffer(outSize, undefined, `${opName}_output`);
      }
      const pipeline = await createPipeline(opName, 'default');
      const uniformBuffer = createUniformBufferWithView(
        `${opName}_uniforms`,
        uniformSize,
        (view) => writeUniforms(view, opts),
        recorder
      );
      const entries = [{ binding: 0, resource: { buffer: uniformBuffer } }];
      for (let i = 0; i < inputs.length; i++) {
        entries.push({ binding: i + 1, resource: { buffer: inputs[i].buffer } });
      }
      entries.push({ binding: inputs.length + 1, resource: { buffer: outputBuf } });
      const bindGroup = device.createBindGroup({
        label: `${opName}_bind_group`,
        layout: pipeline.getBindGroupLayout(0),
        entries,
      });
      recordDispatch(recorder, pipeline, bindGroup, calcWorkgroups(opts), opName);
      const dtype = specDtype ? specDtype(opts, inputs) : (inputs[0] ? inputs[0].dtype : 'f32');
      const result = createTensor(outputBuf, dtype, outputShape(opts), `${opName}_output`);
      completed = true;
      return result;
    } finally {
      if (!completed && !outputBuffer && outputBuf) {
        recorder.trackTemporaryBuffer(outputBuf);
      }
    }
  }

  return { run, record };
}

export function createElementwiseBackwardKernel(opName, overrides = {}) {
  const { run, record } = createBackwardKernel(opName, {
    uniformSize: 16,
    writeUniforms: (view, opts) => {
      view.setUint32(0, opts._count, true);
    },
    calcWorkgroups: (opts) => Math.ceil(opts._count / WORKGROUP_SIZES.DEFAULT),
    outputBytes: (opts) => opts._count * opts._bytesPerElement,
    outputShape: (opts) => opts._shape,
    dtype: (opts) => opts._dtype,
    getDevice: true,
    ...overrides,
  });

  const resolveOptions = (gradOutput, options) => {
    const bytesPerElement = dtypeBytes(gradOutput.dtype);
    const count = options.count ?? Math.floor(gradOutput.buffer.size / bytesPerElement);
    return {
      ...options,
      _count: count,
      _bytesPerElement: bytesPerElement,
      _shape: [...gradOutput.shape],
      _dtype: gradOutput.dtype,
    };
  };

  return {
    run: (input, gradOutput, options = {}) => run(input, gradOutput, resolveOptions(gradOutput, options)),
    record: (recorder, input, gradOutput, options = {}) => record(recorder, input, gradOutput, resolveOptions(gradOutput, options)),
  };
}
