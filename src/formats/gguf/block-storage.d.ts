export type GGUFBlockDtype = 'q4_0' | 'q4_1' | 'q5_0' | 'q8_0' | 'q6k' | 'q5k';
export interface GGUFBlockFormat { values: number; bytes: number; code: number; variant: GGUFBlockDtype; source: string }
export declare const GGUF_BLOCK_SOURCE_DTYPES: readonly string[];
export declare function isGgufBlockSourceDtype(dtype: unknown): boolean;
export declare const GGUF_BLOCK_DTYPES: readonly GGUFBlockDtype[];
export declare function isGgufBlockDtype(dtype: unknown): dtype is GGUFBlockDtype;
export declare function ggufBlockFormat(dtype: string): GGUFBlockFormat;
export declare function ggufBlockBytes(shape: readonly number[], dtype: string): number;
export declare function ggufBlockSourceBytes(shape: readonly number[], dtype: string): number;

/** The weight types a kernel may declare for a tensor stored in one packed encoding. The
 * loader keeps Q4_K packed, decodes it to F16 or F32, or does both, as its consumers ask;
 * GGUF blocks are only ever bound as they are stored.
 */
export function runtimeWeightDtypes(storedDtype: string): readonly string[];
