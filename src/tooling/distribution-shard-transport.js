let distributionModulePromise = null;

export async function loadDistributionModule() {
  distributionModulePromise ??= import('../experimental/distribution/shard-delivery.js');
  return distributionModulePromise;
}

/** @type {typeof import('./distribution-shard-transport.js').downloadShardWithOptionalDistribution} */
export async function downloadShardWithOptionalDistribution(baseUrl, shardIndex, shardInfo, options = {}) {
  const { downloadShard } = await loadDistributionModule();
  return downloadShard(baseUrl, shardIndex, shardInfo, options);
}
