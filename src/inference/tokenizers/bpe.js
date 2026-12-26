

import { BaseTokenizer } from './base.js';


export class BPETokenizer extends BaseTokenizer {
  
  #vocab = new Map();
  
  #reverseVocab = new Map();
  
  #mergeRanks = new Map();

  
  constructor(config = {}) {
    // BPETokenizer gets vocabSize from load(), so defer validation
    super({
      ...config,
    });
  }

  #resetState() {
    this.#vocab.clear();
    this.#reverseVocab.clear();
    this.#mergeRanks.clear();
    this.vocabSize = 0;
  }

  
  /**
   * @param {{ [s: string]: unknown; } | ArrayLike<unknown>} vocab
   * @param {string | unknown[]} merges
   */
  load(vocab, merges) {
    this.#resetState();
    // Build vocab maps
    for (const [token, id] of Object.entries(vocab)) {
      this.#vocab.set(token, id);
      this.#reverseVocab.set(id, token);
    }

    this.vocabSize = this.#vocab.size;

    // Build merge ranks
    for (let i = 0; i < merges.length; i++) {
      this.#mergeRanks.set(merges[i], i);
    }
  }

  
  /**
   * @param {string | unknown[]} word
   */
  #getPairs(word) {
    
    const pairs = [];
    for (let i = 0; i < word.length - 1; i++) {
      pairs.push(`${word[i]} ${word[i + 1]}`);
    }
    return pairs;
  }

  
  /**
   * @param {string} word
   */
  #bpe(word) {
    let tokens = word.split('');

    while (tokens.length > 1) {
      // Find the pair with lowest rank
      const pairs = this.#getPairs(tokens);
      
      let minPair = null;
      let minRank = Infinity;

      for (const pair of pairs) {
        const rank = this.#mergeRanks.get(pair);
        if (rank !== undefined && rank < minRank) {
          minRank = rank;
          minPair = pair;
        }
      }

      if (minPair === null) break;

      // Merge the pair
      const [first, second] = minPair.split(' ');
      
      const newTokens = [];
      let i = 0;

      while (i < tokens.length) {
        if (i < tokens.length - 1 &&
            tokens[i] === first &&
            tokens[i + 1] === second) {
          newTokens.push(first + second);
          i += 2;
        } else {
          newTokens.push(tokens[i]);
          i += 1;
        }
      }

      tokens = newTokens;
    }

    return tokens;
  }

  
  /**
   * @param {string} text
   */
  encode(text) {
    
    const ids = [];

    if (this.addBosToken) {
      if (this.specialTokens.bos == null) {
        throw new Error('[Tokenizer] bos token is required when addBosToken is enabled.');
      }
      ids.push(this.specialTokens.bos);
    }

    // Simple word-level tokenization then BPE
    // In production, would use proper pre-tokenization
    const words = text.split(/(\s+)/);

    for (const word of words) {
      if (word.trim() === '') {
        // Handle whitespace
        const wsToken = this.#vocab.get(word);
        if (wsToken !== undefined) {
          ids.push(wsToken);
        }
        continue;
      }

      // Apply BPE
      const tokens = this.#bpe(word);

      for (const token of tokens) {
        const id = this.#vocab.get(token);
        if (id !== undefined) {
          ids.push(id);
        } else {
          // Unknown token
          if (this.specialTokens.unk == null) {
            throw new Error('[Tokenizer] unk token is required to encode unknown tokens.');
          }
          ids.push(this.specialTokens.unk);
        }
      }
    }

    if (this.addEosToken) {
      if (this.specialTokens.eos == null) {
        throw new Error('[Tokenizer] eos token is required when addEosToken is enabled.');
      }
      ids.push(this.specialTokens.eos);
    }

    return ids;
  }

  
  /**
   * @param {number[]} ids
   */
  decode(ids, skipSpecialTokens = true, trim = true) {
    
    const tokens = [];

    for (const id of ids) {
      if (skipSpecialTokens && this.isSpecialToken(id)) {
        continue;
      }

      const token = this.#reverseVocab.get(id);
      if (token !== undefined) {
        tokens.push(token);
      }
    }

    // Join tokens (handle special whitespace markers like Ġ)
    const result = tokens.join('')
      .replace(/Ġ/g, ' ')
      .replace(/Ċ/g, '\n');
    return trim ? result.trim() : result;
  }
}
