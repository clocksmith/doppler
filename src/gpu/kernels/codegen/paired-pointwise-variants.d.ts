/** Byte-pinned paired pointwise codegen entries. */
export declare const PAIRED_POINTWISE_VARIANTS: ReadonlyArray<{
  id: string;
  source: string;
  target: string;
  byteIdenticalTarget: true;
  rules: { type: 'literal'; count: number; from: string; to: string }[];
}>;
