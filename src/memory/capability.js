

import { detectUnifiedMemory } from './unified-detect.js';
import { getRuntimeConfig } from '../config/runtime.js';

// ============================================================================
// Detection Functions
// ============================================================================


function probeSegmentedLimits() {
  const { segmentTestSizes, safeSegmentSizeBytes } = getRuntimeConfig().shared.memory.segmentTesting;
  const { targetAddressSpaceBytes } = getRuntimeConfig().shared.memory.addressSpace;

  const preferred = Array.isArray(segmentTestSizes)
    ? segmentTestSizes.find((s) => Number.isFinite(s) && s > 0)
    : null;
  const maxSegmentSize = preferred ?? safeSegmentSizeBytes;

  return {
    maxSegmentSize,
    recommendedSegments: Math.ceil(targetAddressSpaceBytes / maxSegmentSize),
  };
}

// ============================================================================
// Public API
// ============================================================================


export async function getMemoryCapabilities() {
  const unifiedMemory = await detectUnifiedMemory();
  const segmentedLimits = probeSegmentedLimits();

  return {
    hasMemory64: false,
    isUnifiedMemory: unifiedMemory.isUnified,
    unifiedMemoryInfo: unifiedMemory,
    maxHeapSize: null,
    segmentedLimits,
    strategy: 'SEGMENTED',
  };
}
