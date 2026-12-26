// Ignores values that are not finite.
/** @type {typeof import('./argmax.js').argmax} */
export function argmax(values) {
  let bestIndex = 0;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < values.length; index += 1) {
    if (Number.isFinite(values[index]) && values[index] > bestValue) {
      bestValue = values[index];
      bestIndex = index;
    }
  }
  return bestIndex;
}
