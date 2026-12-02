export interface BindingValidationDevice extends GPUDevice { __dopplerBindGroupValidationWrapped?: boolean; }
/**
 * While a cache is active for a device, its wrapped `createBindGroup` returns an earlier bind
 * group for an identical buffer-only descriptor. Pass `null` to stop.
 */
export function setActiveBindGroupCache(device: GPUDevice | null | undefined, cache: import('./bind-group-cache.js').BindGroupCache | null): void;
export function getActiveBindGroupCache(device: GPUDevice | null | undefined): import('./bind-group-cache.js').BindGroupCache | null;
/** Preserves native creation while rejecting malformed or cross-device owned buffers. */
export function wrapDeviceCreateBindGroup(device: BindingValidationDevice | null | undefined): BindingValidationDevice | null | undefined;
