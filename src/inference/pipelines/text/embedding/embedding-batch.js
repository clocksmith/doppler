import { assertNotAborted } from "../contracts/abort-contract.js";

/**
 * Scheduling owns no model/device/configuration state. The injected operation
 * retains its own session and execution scope for each prompt.
 * @template T
 * @param {readonly string[]} prompts
 * @param {{ signal?: AbortSignal }} request
 * @param {(prompt: string) => Promise<T>} execute
 * @returns {Promise<T[]>}
 */
export async function executeEmbeddingBatch(prompts, request, execute) {
  if (!Array.isArray(prompts)) throw new Error('embedBatch expects an array of prompts');
  const inputs = [...prompts];
  assertNotAborted(request.signal);
  const outputs = [];
  for (const prompt of inputs) {
    assertNotAborted(request.signal);
    outputs.push(await execute(prompt));
  }
  assertNotAborted(request.signal);
  return outputs;
}

/**
 * Splits token sequences, in order, into groups of at most tokenBudget tokens.
 * A longer sequence is a group of its own.
 * @template {ArrayLike<number>} T
 * @param {readonly T[]} sequences
 * @param {number} tokenBudget
 * @returns {T[][]}
 */
export function packTokenSequences(sequences, tokenBudget) {
  /** @type {T[][]} */
  const groups = [];
  let total = 0;
  for (const tokens of sequences) {
    if (groups.length === 0 || total + tokens.length > tokenBudget) {
      groups.push([]);
      total = 0;
    }
    groups[groups.length - 1].push(tokens);
    total += tokens.length;
  }
  return groups;
}
