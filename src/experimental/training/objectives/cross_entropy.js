import { crossEntropyLoss as defaultCrossEntropyLoss } from '../loss.js';
import { createTrainingObjective } from './base.js';
import { createLossGradient } from '../tensor-factory.js';

export function createCrossEntropyObjective(options = {}) {
  const lossFn = options.crossEntropyLoss || defaultCrossEntropyLoss;
  if (typeof lossFn !== 'function') {
    throw new Error('Cross-entropy objective requires crossEntropyLoss(logits, targets, config, tape).');
  }

  return createTrainingObjective({
    name: 'cross-entropy',
    async forward({ model, batch, tape }) {
      const logits = await model.forward(batch.input, tape);
      return { logits };
    },
    async computeLoss({ batch, config, tape, forwardState }) {
      const loss = await lossFn(forwardState.logits, batch.targets, config, tape);
      return { loss };
    },
    backwardTargets({ loss, lossScale }) {
      return createLossGradient(loss, lossScale, 'loss_grad_output');
    },
  });
}

export const CROSS_ENTROPY_OBJECTIVE = createCrossEntropyObjective();
