export interface NodeStatVerification {
  isSourceVerified(relativePath: string, expectedHash: string, expectedSize: number): Promise<boolean>;
  markSourceVerified(relativePath: string, expectedHash: string, expectedSize: number): Promise<void>;
}

export declare function createNodeStatVerification(
  resolveFile: (relativePath: string) => Promise<string>,
): NodeStatVerification;
