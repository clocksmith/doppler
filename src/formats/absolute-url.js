// The URL parser reads the drive letter of "C:\x" and "C:/x" as a protocol. No web or file
// address has a one-letter protocol, so one letter and a colon is a Windows path here.

/** @type {typeof import('./absolute-url.js').isAbsoluteUrl} */
export function isAbsoluteUrl(value) {
  return typeof value === 'string' && /^[a-z][a-z0-9+.-]+:/i.test(value);
}

/** @type {typeof import('./absolute-url.js').isWindowsDrivePath} */
export function isWindowsDrivePath(value) {
  return typeof value === 'string' && /^[a-z]:[\\/]/i.test(value);
}

/** @type {typeof import('./absolute-url.js').windowsDrivePathToFileUrl} */
export function windowsDrivePathToFileUrl(value) {
  return `file:///${encodeURI(value.replaceAll('\\', '/')).replace(/[?#]/g, encodeURIComponent)}`;
}
