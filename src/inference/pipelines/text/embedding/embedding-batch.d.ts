/** Scheduling only. Execution and resource lifetime belong to the supplied operation. */
export function executeEmbeddingBatch<T>(prompts: readonly string[], request: { signal?: AbortSignal },
  execute: (prompt: string) => Promise<T>): Promise<T[]>;

/** Groups token sequences in order, at most tokenBudget tokens a group; a longer sequence stands alone. */
export function packTokenSequences<T extends readonly number[]>(sequences: readonly T[], tokenBudget: number): T[][];
