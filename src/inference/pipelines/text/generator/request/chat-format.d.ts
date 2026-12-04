export type ChatRole = 'system' | 'user' | 'assistant';

export interface TranslateGemmaTextContent {
  type: 'text';
  source_lang_code: string;
  target_lang_code: string;
  text: string;
}

export interface TranslateGemmaImageContent {
  type: 'image';
  source_lang_code: string;
  target_lang_code: string;
  image?: string;
}

export type ChatContentBlock =
  | TranslateGemmaTextContent
  | TranslateGemmaImageContent
  | Record<string, unknown>;

export type ChatMessageContent = string | ChatContentBlock[];

export interface ChatMessage {
  role: ChatRole;
  content: ChatMessageContent;
}

export type ChatTemplateType =
  | 'gemma'
  | 'gemma4'
  | 'llama3'
  | 'gpt-oss'
  | 'chatml'
  | 'qwen'
  | 'glmocr'
  | 'translategemma'
  | 'inkling2'
  | null;

export interface ChatFormatOptions {
  thinking?: boolean;
}

export interface ThinkingPromptContract {
  readonly defaultThinking: boolean;
  readonly thinkingOnSuffix: string;
  readonly thinkingOffSuffix: string;
  readonly userOffSuffix?: string;
  readonly effortLevelOn?: string;
  readonly effortLevelOff?: string;
}

export declare const THINKING_PROMPT_CONTRACTS: Readonly<{
  gemma4: ThinkingPromptContract;
  qwen: ThinkingPromptContract;
  glmocr: ThinkingPromptContract;
  inkling2: ThinkingPromptContract;
}>;

export declare const CHAT_FORMATTER_TYPES: readonly Exclude<ChatTemplateType, null>[];

export declare function supportsChatTemplateThinking(templateType: ChatTemplateType | string | null | undefined): boolean;

export declare function formatChatMessages(messages: ChatMessage[], templateType?: ChatTemplateType, options?: ChatFormatOptions): string;
