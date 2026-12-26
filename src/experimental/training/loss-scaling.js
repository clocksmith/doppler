
import { readBuffer } from '../../memory/buffer-pool.js';
import { tensorBytes } from '../../gpu/tensor.js';
import { runScale } from '../../gpu/kernels/scale.js';
import { decodeFloatBuffer } from './tensor-factory.js';

/** @type {typeof import('./loss-scaling.js').detectOverflow} */
export async function detectOverflow(grads) {
  for (const grad of grads.values()) {
    const bytes = tensorBytes(grad.shape, grad.dtype);
    const data = decodeFloatBuffer(await readBuffer(grad.buffer, bytes), grad.dtype);
    for (let i = 0; i < data.length; i += 1) {
      const value = data[i];
      if (!Number.isFinite(value)) {
        return true;
      }
    }
  }
  return false;
}

export class DynamicLossScaler {
  /**
   * @param {{ enabled: unknown; initialScale: number; minScale: number; maxScale: number; scaleFactor: number; backoffFactor: number; growthInterval: number; overflowCheck: boolean; }} config
   */
  constructor(config) {
    this.enabled = Boolean(config?.enabled);
    this.scale = config?.initialScale ?? 1024;
    this.minScale = config?.minScale ?? 1;
    this.maxScale = config?.maxScale ?? 65536;
    this.scaleFactor = config?.scaleFactor ?? 2;
    this.backoffFactor = config?.backoffFactor ?? 0.5;
    this.growthInterval = config?.growthInterval ?? 2000;
    this.overflowCheck = config?.overflowCheck ?? true;
    this._growthSteps = 0;
  }

  shouldScale() {
    return this.enabled && this.scale !== 1;
  }

  /**
   * @param {import("../../gpu/tensor.js").Tensor} loss
   */
  async scaleLoss(loss) {
    if (!this.shouldScale()) {
      return loss;
    }
    return runScale(loss, this.scale, { inplace: true });
  }

  /**
   * @param {Map<import("../../gpu/tensor.js").Tensor, import("../../gpu/tensor.js").Tensor>} grads
   */
  async unscaleGradients(grads) {
    if (!this.shouldScale()) {
      return grads;
    }
    const invScale = 1 / this.scale;
    const unscaled = new Map();
    for (const [param, grad] of grads.entries()) {
      const scaled = await runScale(grad, invScale, { inplace: true });
      unscaled.set(param, scaled);
    }
    return unscaled;
  }

  /**
   * @param {unknown} hasOverflow
   */
  update(hasOverflow) {
    if (!this.enabled) {
      return;
    }
    if (hasOverflow) {
      const next = Math.max(this.minScale, this.scale * this.backoffFactor);
      this.scale = next;
      this._growthSteps = 0;
      return;
    }
    this._growthSteps += 1;
    if (this._growthSteps >= this.growthInterval) {
      const next = Math.min(this.maxScale, this.scale * this.scaleFactor);
      this.scale = next;
      this._growthSteps = 0;
    }
  }
}
