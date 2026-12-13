// Chromium flags that give a headless or headed browser a real WebGPU adapter
// on each host platform. Shared by the browser checks and benchmark harnesses.
export function resolveBrowserArgs(hostPlatform = process.platform) {
  const common = ['--enable-unsafe-webgpu'];
  if (hostPlatform === 'darwin') {
    return [...common, '--use-angle=metal'];
  }
  if (hostPlatform === 'linux') {
    return [
      ...common,
      '--enable-features=Vulkan',
      '--use-angle=vulkan',
      '--disable-vulkan-surface',
    ];
  }
  if (hostPlatform === 'win32') {
    return common;
  }
  throw new Error(`Unsupported WebGPU browser host platform "${hostPlatform}".`);
}
