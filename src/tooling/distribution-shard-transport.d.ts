export declare function downloadShardWithOptionalDistribution(
  baseUrl: string,
  shardIndex: number,
  shardInfo: Record<string, unknown>,
  options?: Record<string, unknown>
): Promise<Record<string, unknown>>;

export declare function loadDistributionModule(): Promise<typeof import('../experimental/distribution/shard-delivery.js')>;
