import type { ActivationTraceReceipt } from '../../../src/debug/activation-trace.js';
/** A saved activity recording (doppler.activation-recording/v1), before packing. */
export interface ActivationRecording {
  schema: 'doppler.activation-recording/v1';
  demoBuild: string;
  display: { layout: string; palette: string; scale: number; scales?: Record<string, number> };
  trace: ActivationTraceReceipt;
  fingerprint?: unknown;
  inputTokenIds?: number[] | null;
  generatedTokenIds?: number[] | null;
  outputText?: string | null;
  prompt?: string | null;
}
export function encodeRecording(recording: ActivationRecording): unknown;
export function decodeRecording(input: unknown): unknown;

interface PackedValues { encoding: string; dtype: string; length: number; data: string; }
type PackedFrame<T> = Omit<T, 'values' | 'summary'> & { values: PackedValues | null; summary?: { blockSize: number; observedValues: number; values: PackedValues } };
type Weight = import('../../../src/debug/activity-trace.js').ActivityWeight;
type PackedWeight = Omit<Weight, 'rms' | 'raw' | 'columnEnergy' | 'error'> & { rms: PackedValues; raw: PackedValues; columnEnergy: PackedValues; error?: PackedValues };
export interface PackedRecording extends Omit<ActivationRecording, 'schema' | 'trace'> {
  schema: 'doppler.activation-recording/v2';
  trace: Omit<ActivationRecording['trace'], 'frames' | 'activity'> & {
    frames: PackedFrame<import('../../../src/debug/activation-trace.js').ActivationFrame>[];
    activity?: Omit<import('../../../src/debug/activity-trace.js').ActivityReceipt, 'frames' | 'weights'> & {
      frames: PackedFrame<import('../../../src/debug/activity-trace.js').ActivityFrame>[]; weights: PackedWeight[];
    };
  };
}
