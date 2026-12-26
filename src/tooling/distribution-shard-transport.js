let distributionModulePromise = null;

async function getDistributionModule() {
  distributionModulePromise ??= import('../experimental/distribution/shard-delivery.js');
  return distributionModulePromise;
}

/** @type {typeof import('./distribution-shard-transport.js').downloadShardWithOptionalDistribution} */
export async function downloadShardWithOptionalDistribution(baseUrl, shardIndex, shardInfo, options = {}) {
  const { downloadShard } = await getDistributionModule();
  return downloadShard(baseUrl, shardIndex, shardInfo, options);
}
