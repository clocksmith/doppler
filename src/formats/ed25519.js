import { bytesToHex } from './hex.js';

/** @type {typeof import('./ed25519.js').signTextEd25519} */
export async function signTextEd25519(subtle, privateKeyJwk, text) {
  const key = await subtle.importKey('jwk', privateKeyJwk, { name: 'Ed25519' }, false, ['sign']);
  return bytesToHex(new Uint8Array(await subtle.sign('Ed25519', key, new TextEncoder().encode(text))));
}

// Returns false for a signature that does not match. Callers check its format first and word the error.
/** @type {typeof import('./ed25519.js').verifyTextEd25519} */
export async function verifyTextEd25519(subtle, publicKeyJwk, signatureHex, text) {
  const key = await subtle.importKey('jwk', publicKeyJwk, { name: 'Ed25519' }, false, ['verify']);
  const signature = Uint8Array.from(signatureHex.match(/.{2}/g) ?? [], (pair) => Number.parseInt(pair, 16));
  return subtle.verify('Ed25519', key, signature, new TextEncoder().encode(text));
}
