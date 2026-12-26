

import { getManifest } from './parsing.js';

/** @type {typeof import('./groups.js').getShardsForExpert} */
export function getShardsForExpert(layerIdx, expertIdx, manifest = /** @type {import('./types.js').RDRRManifest | null} */ (getManifest())) {
  const groupId = `layer.${layerIdx}.expert.${expertIdx}`;
  const group = manifest?.groups?.[groupId];
  if (group) {
    return group.shards;
  }
  throw new Error(`Missing expert group mapping: ${groupId}`);
}

/** @type {typeof import('./groups.js').getTensorsForExpert} */
export function getTensorsForExpert(layerIdx, expertIdx, manifest = /** @type {import('./types.js').RDRRManifest | null} */ (getManifest())) {
  const groupId = `layer.${layerIdx}.expert.${expertIdx}`;
  const group = manifest?.groups?.[groupId];
  if (group) {
    return group.tensors;
  }
  throw new Error(`Missing expert group mapping: ${groupId}`);
}

/** @type {typeof import('./groups.js').getExpertBytes} */
export function getExpertBytes(manifest = /** @type {import('./types.js').RDRRManifest | null} */ (getManifest())) {
  const expertGroups = Object.entries(manifest?.groups || {})
    .filter(([id]) => id.includes('.expert.'));

  if (expertGroups.length > 0) {
    let totalSize = 0;
    for (const [, group] of expertGroups) {
      for (const shardIdx of group.shards) {
        const shard = manifest?.shards[shardIdx];
        if (shard) totalSize += shard.size;
      }
    }
    return Math.floor(totalSize / expertGroups.length);
  }

  return manifest?.moeConfig?.expertBytes || 0;
}
