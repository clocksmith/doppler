// A test calls this only after it probed a working device, so anything else the suite
// throws (shader, checkpoint, metrics, buffer, fetch) is a product error and must fail.
export function isProviderUnavailableError(value) {
  return /createShaderModule is not a function|GPUBuffer is not defined/.test(String(value ?? ''));
}
