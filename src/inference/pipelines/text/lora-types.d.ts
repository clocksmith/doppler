/**
 * LoRA adapter type definitions for pipeline modules.
 *
 * @module inference/pipelines/text/lora-types
 */

import type { MaybeGPUBuffer } from "./contracts/buffer-types.js";
import type { LoRAWeightLayoutName } from '../../../config/lora-layouts.js';

export type LoRAModuleName =
  | 'q_proj'
  | 'k_proj'
  | 'v_proj'
  | 'o_proj'
  | 'o_gate_proj'
  | 'gate_proj'
  | 'up_proj'
  | 'down_proj'
  | 'gate_up_proj'
  | 'in_proj_a'
  | 'in_proj_b'
  | 'in_proj_qkv'
  | 'in_proj_z'
  | 'out_proj';

export interface LoRAModuleWeights {
  weightsLayout?: LoRAWeightLayoutName;
  aShape?: readonly [number, number];
  bShape?: readonly [number, number];
  a: MaybeGPUBuffer;
  b: MaybeGPUBuffer;
  rank: number;
  alpha: number;
  scale: number;
}

export type LoRALayerMap = Record<string, LoRAModuleWeights>;

export interface LoRAAdapter {
  id?: string;
  name: string;
  version?: string;
  baseModel?: string;
  rank: number;
  alpha: number;
  targetModules?: LoRAModuleName[];
  layers: Map<number, LoRALayerMap>;
  identity?: {
    schema: 'doppler.lora-execution-identity/v1';
    id: string | null;
    name: string;
    tensorCount: number;
    digest: `sha256:${string}`;
  };
}

export const LORA_MODULE_ALIASES: Record<string, LoRAModuleName>;
