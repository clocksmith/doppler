export interface SampleStats {
  mean: number;
  median: number;
  min: number;
  max: number;
  p95: number;
  p99: number;
  stdDev: number;
  ci95: number;
  samples: number;
  samplesAfterOutlierRemoval: number;
  outliersRemoved: number;
}

export interface ArrayStats {
  min: number;
  max: number;
  mean: number;
  std: number;
  maxAbs: number;
  nanCount: number;
  infCount: number;
  zeroCount: number;
  validCount: number;
}

export interface BasicStats {
  mean: number;
  min: number;
  max: number;
  total: number;
  count: number;
}

export declare function computeRatePerSecond(count: number, durationMs: number): number;
export declare function percentile(sorted: number[], p: number): number;
export declare function median(sorted: number[]): number;
export declare function computeSampleStats(values: number[], options?: { outlierIqrMultiplier?: number; outlierPolicy?: 'iqr' | 'none' }): SampleStats;
export declare function computeArrayStats(values: ArrayLike<number>, limit?: number): ArrayStats;
export declare function computeBasicStats(values: number[]): BasicStats;
