

import { dispatch, recordDispatch } from './dispatch.js';
import { getPipelineFast } from './pipeline-cache.js';


export class KernelBase {

  device;


  /**
   * @param {GPUDevice} device
   */
  constructor(device) {
    this.device = device;
  }


  /**
   * @param {string} operation
   * @param {string} variant
   */
  async getPipelineFor(
    operation,
    variant,
    bindGroupLayout = null,
    constants = null
  ) {
    return getPipelineFast(operation, variant, bindGroupLayout, constants);
  }


  /**
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBindGroup} bindGroup
   * @param {number | [number, number, number]} workgroups
   * @param {string | undefined} label
   */
  dispatchKernel(
    pipeline,
    bindGroup,
    workgroups,
    label
  ) {
    dispatch(this.device, pipeline, bindGroup, workgroups, label);
  }


  /**
   * @param {import("../command-recorder.js").CommandRecorder} recorder
   * @param {GPUComputePipeline} pipeline
   * @param {GPUBindGroup} bindGroup
   * @param {number | [number, number, number]} workgroups
   * @param {string | undefined} label
   */
  recordKernel(
    recorder,
    pipeline,
    bindGroup,
    workgroups,
    label
  ) {
    recordDispatch(recorder, pipeline, bindGroup, workgroups, label);
  }
}
