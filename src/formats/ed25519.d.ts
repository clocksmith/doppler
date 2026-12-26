export declare function signTextEd25519(subtle: SubtleCrypto, privateKeyJwk: JsonWebKey, text: string): Promise<string>;
export declare function verifyTextEd25519(
  subtle: SubtleCrypto, publicKeyJwk: JsonWebKey, signatureHex: string, text: string
): Promise<boolean>;
