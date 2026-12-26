import { formatChatMessages } from '../generator/request/chat-format.js';

// ============================================================================
// Chat Templates
// ============================================================================

// Simple prompt templates for single-turn chat.
// For multi-turn conversations, use formatChatMessages from chat-format.js.

/**
 * @param {import('../generator/request/chat-format.js').ChatTemplateType} templateType
 */
function formatSingleTurnTemplate(templateType) {
  return (/** @type {string} */ prompt, /** @type {import("../generator/request/chat-format.js").ChatFormatOptions | undefined} */ options) => formatChatMessages(
    [{ role: 'user', content: prompt }],
    templateType,
    options
  );
}

const applyTurnBasedTemplate = formatSingleTurnTemplate('gemma');
const applyGemma4Template = formatSingleTurnTemplate('gemma4');
const applyHeaderBasedTemplate = formatSingleTurnTemplate('llama3');
const applyChannelBasedTemplate = formatSingleTurnTemplate('gpt-oss');
const applyChatMLTemplate = formatSingleTurnTemplate('chatml');
const applyQwenTemplate = formatSingleTurnTemplate('qwen');
const applyGlmOcrTemplate = formatSingleTurnTemplate('glmocr');
const applyInkling2Template = formatSingleTurnTemplate('inkling2');

function applyTranslateGemmaTemplate() {
  throw new Error(
    'TranslateGemma template requires structured messages. ' +
    'Use formatChatMessages(messages, "translategemma") instead of applyChatTemplate(prompt, ...).'
  );
}

// Template type to formatter mapping.
// Add new template types here rather than adding switch cases.
const PROMPT_TEMPLATES = {
  'gemma': applyTurnBasedTemplate,
  'gemma4': applyGemma4Template,
  'llama3': applyHeaderBasedTemplate,
  'gpt-oss': applyChannelBasedTemplate,
  'chatml': applyChatMLTemplate,
  'qwen': applyQwenTemplate,
  'glmocr': applyGlmOcrTemplate,
  'translategemma': applyTranslateGemmaTemplate,
  'inkling2': applyInkling2Template,
};

/** @type {typeof import('./init-chat-templates.js').applyChatTemplate} */
export function applyChatTemplate(prompt, templateType, options = undefined) {
  if (templateType == null) {
    return prompt;
  }
  const formatter = /** @type {Record<string, any>} */ (PROMPT_TEMPLATES)[templateType];
  if (formatter) {
    return formatter(prompt, options);
  }
  throw new Error(`Unrecognized chat template type: ${templateType}`);
}

// Exports preserved for existing external imports.
export const applyGemmaChatTemplate = applyTurnBasedTemplate;
export const applyGemma4ChatTemplate = applyGemma4Template;
export const applyLlama3ChatTemplate = applyHeaderBasedTemplate;
export const applyGptOssChatTemplate = applyChannelBasedTemplate;
export const applyQwenChatTemplate = applyQwenTemplate;


/** @type {typeof import('./init-chat-templates.js').isStopToken} */
export function isStopToken(token, stopTokenIds, eosTokenId) {
  if (stopTokenIds.includes(token)) return true;
  if (typeof eosTokenId === 'number' && token === eosTokenId) return true;
  return false;
}
