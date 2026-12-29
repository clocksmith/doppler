import type { StorageTelemetrySnapshot } from '../../../../storage/artifact-storage-context.js';
import type { PipelineStorageTelemetryReport } from '../contracts/metrics.js';

export type PipelineStorageCheckpoint =
  | 'beforeLoadWeights'
  | 'afterLoadWeights'
  | 'beforeWarmGeneration'
  | 'afterWarmGeneration'
  | 'preRelease';

export declare function destroyMoERouter(router: { destroy?(): void } | null | undefined): void;
export declare function createPipelineLoadTiming(modelId?: string | null): any;
export declare function recordPipelineStorageCheckpoint(
  loadTiming: { details?: { storage?: PipelineStorageTelemetryReport | null } } | null | undefined,
  storageContext: { getStorageTelemetry?: () => StorageTelemetrySnapshot } | null | undefined,
  checkpoint: PipelineStorageCheckpoint
): void;
export declare function finalizePipelineStorageTelemetry(
  loadTiming: { details?: { storage?: PipelineStorageTelemetryReport | null } } | null | undefined,
  storageContext: { getStorageTelemetry?: () => StorageTelemetrySnapshot } | null | undefined
): void;
export declare function finishPipelineLoadTimingPhase(
  loadTiming: any,
  phase: string,
  startMs: number
): void;
export declare function timedPipelineLoadPhase<T>(
  loadTiming: any,
  phase: string,
  context: Record<string, unknown>,
  run: () => Promise<T>
): Promise<T>;
