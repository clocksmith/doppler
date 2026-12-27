/** The weight types a kernel may declare for a tensor stored in one packed encoding. The
 * loader keeps Q4_K packed, decodes it to F16 or F32, or does both, as its consumers ask;
 * GGUF blocks are only ever bound as they are stored.
 */
export function runtimeWeightDtypes(storedDtype: string): readonly string[];
