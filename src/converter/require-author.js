import { isPlainObject } from '../formats/plain-object.js';

/** @type {typeof import('./require-author.js').requireAuthor} */
export function requireAuthor(author, label) {
  if (!isPlainObject(author) || typeof author.kind !== 'string' || !['human', 'ai', 'tool'].includes(author.kind)
    || typeof author.actor !== 'string' || !author.actor.trim()) {
    throw new Error(`${label} requires attributable authorship.`);
  }
}
