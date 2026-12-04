export interface StructuredPromptRequest {
  messages: unknown[];
}

export declare function resolveEffectiveThinking(
  modelConfig: Record<string, unknown> | null | undefined,
  useChatTemplate: boolean,
  thinkingOverride?: boolean
): boolean | null;

export declare function resolvePromptInput(
  state: Record<string, unknown>,
  prompt: string | unknown[] | StructuredPromptRequest,
  useChatTemplate: boolean,
  contextLabel: string,
  thinkingOverride?: boolean
): string;
