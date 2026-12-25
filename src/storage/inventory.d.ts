export type StorageBackend = 'opfs' | 'indexeddb' | 'memory' | 'unknown';

export interface StorageInventoryEntry {
  modelId: string;
  backend: StorageBackend;
  root?: string;
  totalBytes: number;
  fileCount: number;
  shardCount: number;
  hasManifest: boolean;
  kind?: 'model' | 'system';
  label?: string;
}

export interface StorageInventoryResult {
  entries: StorageInventoryEntry[];
  systemEntries: StorageInventoryEntry[];
  opfsRoots: string[];
  backendAvailability: {
    opfs: boolean;
    indexeddb: boolean;
  };
}

export function listStorageInventory(): Promise<StorageInventoryResult>;
/**
 * The OPFS directory of a downloaded model, found with this build's own storage settings.
 * Rejects with NotFoundError when the model is not stored; creates nothing.
 */
export function openModelDirectory(modelId: string): Promise<FileSystemDirectoryHandle>;
export function deleteStorageEntry(entry: StorageInventoryEntry): Promise<boolean>;
