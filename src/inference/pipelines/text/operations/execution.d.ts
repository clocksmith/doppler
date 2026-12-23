export {
  createImageTranscriptionResourceScope,
  transcribeImage,
} from './image-transcription.js';
export declare const transcribeVideo: any;
export declare const transcribeAudio: any;
export declare const embed: any;
export declare const embedBatch: any;
export interface EmbeddingPack { sequences: readonly ArrayLike<number>[]; prompts: readonly unknown[] }
export declare function planEmbeddingPacks(prompts: readonly unknown[], options?: { signal?: AbortSignal }): Promise<EmbeddingPack[] | null>;
export declare function embedPack(pack: EmbeddingPack, options?: { signal?: AbortSignal }): Promise<readonly unknown[]>;
export declare const encodeSequence: any;
export declare const embedImage: any;
export declare const embedAudio: any;
