import { formatChatMessages, supportsChatTemplateThinking } from "./chat-format.js";
import { applyChatTemplate } from "../../init.js";

function isStructuredChatRequest(prompt) {
  return prompt != null
    && typeof prompt === 'object'
    && !Array.isArray(prompt)
    && Array.isArray(prompt.messages);
}

export function resolveEffectiveThinking(modelConfig, useChatTemplate, thinkingOverride) {
  if (thinkingOverride !== undefined && typeof thinkingOverride !== 'boolean') {
    throw new Error('Generation thinking must be a boolean when supplied.');
  }
  const templateType = useChatTemplate ? modelConfig?.chatTemplateType : null;
  if (typeof thinkingOverride === 'boolean') {
    if (!useChatTemplate || !supportsChatTemplateThinking(templateType)) {
      throw new Error(
        `Chat template "${templateType ?? 'none'}" does not support per-request thinking.`
      );
    }
    return thinkingOverride;
  }
  if (!useChatTemplate || !supportsChatTemplateThinking(templateType)) {
    return null;
  }
  if (typeof modelConfig?.chatTemplateThinking === 'boolean') {
    return modelConfig.chatTemplateThinking;
  }
  return null;
}

export function resolvePromptInput(state, prompt, useChatTemplate, contextLabel, thinkingOverride = undefined) {
  const effectiveThinking = resolveEffectiveThinking(state.modelConfig, useChatTemplate, thinkingOverride);
  const chatOptions = effectiveThinking === true
    ? { thinking: true }
    : effectiveThinking === false
      ? { thinking: false }
      : undefined;
  if (typeof prompt === 'string') {
    if (useChatTemplate && state.modelConfig.chatTemplateType) {
      if (state.modelConfig.chatTemplateType === 'translategemma') {
        throw new Error(
          `[Pipeline] ${contextLabel}: translategemma chat template requires structured messages. ` +
          'Pass { messages: [...] } instead of a plain string prompt.'
        );
      }
      return applyChatTemplate(prompt, state.modelConfig.chatTemplateType, chatOptions);
    }
    return prompt;
  }
  if (
    prompt != null
    && typeof prompt === 'object'
    && !Array.isArray(prompt)
    && 'messages' in prompt
    && !Array.isArray(prompt.messages)
  ) {
    throw new Error(
      `[Pipeline] ${contextLabel}: prompt.messages must be an array of chat messages, got ${typeof prompt.messages}. ` +
      'Pass { messages: [{ role: "user", content: "..." }, ...] }.'
    );
  }
  const messages = isStructuredChatRequest(prompt)
    ? prompt.messages
    : (Array.isArray(prompt) ? prompt : null);
  if (!messages) {
    throw new Error(
      `[Pipeline] ${contextLabel}: prompt must be a string, chat message array, or { messages: [...] }.`
    );
  }
  const templateType = useChatTemplate ? state.modelConfig.chatTemplateType : null;
  return formatChatMessages(messages, templateType, chatOptions);
}
