// Writes a copy of an RDRR artifact whose n-gram lookup table is stored as Q4_0 rows instead of BF16.
// Every other shard is linked unchanged. Usage: node tools/quantize-ngram-table.js <artifact dir> <new dir> <new model id>
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { link, mkdir, open, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildArtifactIdentity } from '../src/converter/artifact-identity.js';
import { assertModelIdDescribesFormat } from '../src/converter/model-naming.js';
import { buildVariantTag } from '../src/converter/quantization-info.js';
import { Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE } from '../src/config/schema/manifest/quantization.schema.js';
import { ngramTableRowBytes } from '../src/config/schema/execution/ngram-embedding.schema.js';
import { buildIntegrityExtensions } from '../src/formats/rdrr/integrity.js';
import { generateShardFilename, parseManifest, serializeManifest } from '../src/formats/rdrr/index.js';
import { readManifestFormat } from '../src/config/manifest-format.js';

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const CHUNK_ROWS = 65536;
const word = new Uint32Array(1);
const real = new Float32Array(word.buffer);

/** Nearest IEEE half (ties to even) of a finite f32, as its bits. */
export function float32ToHalfBits(value) {
  real[0] = value;
  const bits = word[0];
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 255;
  const mantissa = bits & 0x7fffff;
  if (exponent === 255) throw new Error('A table value is not finite.');
  if (exponent < 102) return sign;
  const shift = exponent < 113 ? 126 - exponent : 13;
  const whole = exponent < 113 ? mantissa | 0x800000 : ((exponent - 112) << 23) | mantissa;
  const kept = Math.floor(whole / 2 ** shift);
  const rest = whole - kept * 2 ** shift;
  const half = 2 ** (shift - 1);
  const rounded = kept + (rest > half || (rest === half && kept % 2 === 1) ? 1 : 0);
  if (rounded >= 0x7c00) throw new Error(`Table value ${value} is outside the Q4_0 scale range.`);
  return sign | rounded;
}

/**
 * GGML's reference Q4_0: per 32 values an f16 scale, then 16 bytes of codes (value j low nibble, value j + 16 high).
 * @param {Uint8Array} source little-endian BF16 values @returns {Uint8Array}
 */
export function quantizeBf16RowsToQ40(source) {
  const values = source.byteLength / 2;
  if (!Number.isInteger(values / Q4_0_BLOCK_SIZE)) throw new Error('Q4_0 rows need a multiple of 32 values.');
  const half = new Uint16Array(source.byteOffset % 2 ? source.slice().buffer : source.buffer, source.byteOffset % 2 ? 0 : source.byteOffset, values);
  const bits = new Uint32Array(Q4_0_BLOCK_SIZE);
  const block = new Float32Array(bits.buffer);
  const output = new Uint8Array(values / Q4_0_BLOCK_SIZE * Q4_0_BLOCK_BYTES);
  for (let start = 0, at = 0; start < values; start += Q4_0_BLOCK_SIZE, at += Q4_0_BLOCK_BYTES) {
    let extreme = 0;
    for (let i = 0; i < Q4_0_BLOCK_SIZE; i++) {
      bits[i] = half[start + i] << 16;
      if (Math.abs(block[i]) > Math.abs(extreme)) extreme = block[i];
    }
    const scale = Math.fround(extreme / -8);
    const inverse = scale === 0 ? 0 : Math.fround(1 / scale);
    const stored = float32ToHalfBits(scale);
    output[at] = stored & 255;
    output[at + 1] = stored >>> 8;
    for (let i = 0; i < 16; i++) {
      const low = Math.min(15, Math.trunc(Math.fround(Math.fround(block[i] * inverse) + 8.5)));
      const high = Math.min(15, Math.trunc(Math.fround(Math.fround(block[i + 16] * inverse) + 8.5)));
      output[at + 2 + i] = low | (high << 4);
    }
  }
  return output;
}

const tablePart = (name) => /\.ngram_embedding\.shard_(0|[1-9]\d*)\.weight$/.exec(name);

/** The new artifact's manifest: the source's, with the packed table's shards, tensors and block roots, and its own name. */
export async function describeQuantizedArtifact(manifestText, { modelId, shards, tensors, roots }) {
  const manifest = JSON.parse(manifestText);
  const { retainedSourceShards, ...conversion } = manifest.conversion ?? {};
  const quantizationInfo = { ...manifest.quantizationInfo, perLayerEmbeddings: 'q4_0' };
  quantizationInfo.variantTag = buildVariantTag(quantizationInfo);
  assertModelIdDescribesFormat(modelId, quantizationInfo.variantTag);
  const next = {
    ...manifest,
    modelId,
    quantizationInfo,
    inference: { ...manifest.inference, ngramEmbedding: { ...manifest.inference.ngramEmbedding, tableDtype: 'q4_0' } },
    shards,
    tensors,
    totalSize: shards.reduce((sum, shard) => sum + shard.size, 0),
    conversion: { ...conversion, quantizedNgramTable: { dtype: 'q4_0', method: 'ggml-reference', sourceManifest: sha256(manifestText), sourceShards: retainedSourceShards ?? [] } },
  };
  const identity = { ...manifest.artifactIdentity };
  for (const key of ['shardSetHash', 'weightCapsuleHash', 'weightCapsuleId', 'manifestVariantId']) delete identity[key];
  next.artifactIdentity = await buildArtifactIdentity({
    explicitArtifactIdentity: identity,
    hashString: async (text) => sha256(text),
    modelId,
    modelType: next.modelType,
    hashAlgorithm: next.hashAlgorithm,
    shards,
    quantizationInfo,
    inference: next.inference,
    manifestConfig: next.config,
  });
  const merkle = manifest.integrityExtensions?.blockMerkle;
  if (merkle) next.integrityExtensions = { ...manifest.integrityExtensions, blockMerkle: { ...merkle, roots: { ...merkle.roots, ...roots } } };
  const text = `${serializeManifest(next)}\n`;
  parseManifest(text);
  return { manifest: next, manifestText: text, manifestHash: sha256(text) };
}

/** @param {{ sourceDir: string, destinationDir: string, modelId: string, onProgress?: (done: number, total: number) => void }} options */
export async function quantizeNgramTable({ sourceDir, destinationDir, modelId, onProgress }) {
  const manifestText = await readFile(path.join(sourceDir, 'manifest.json'), 'utf8');
  const manifest = readManifestFormat(JSON.parse(manifestText));
  const contract = manifest.inference?.ngramEmbedding;
  if (contract?.tableDtype !== 'bf16' || manifest.hashAlgorithm !== 'sha256') throw new Error('Expected a SHA-256 artifact with a BF16 n-gram table.');
  if (modelId === manifest.modelId) throw new Error('The new artifact needs its own model ID.');
  const parts = Object.entries(manifest.tensors).filter(([, tensor]) => tensor.role === 'ngram_table')
    .sort(([left], [right]) => Number(tablePart(left)?.[1]) - Number(tablePart(right)?.[1]));
  const first = Math.min(...parts.map(([, tensor]) => tensor.shard));
  for (const [name, tensor] of Object.entries(manifest.tensors)) {
    const used = tensor.spans ? Math.max(...tensor.spans.map((span) => span.shardIndex)) : tensor.shard;
    if ((tensor.role === 'ngram_table') !== (used >= first)) throw new Error(`${name} shares a shard with the table.`);
  }
  const kept = manifest.shards.slice(0, first);
  const tableShards = manifest.shards.slice(first);
  const sourceRow = ngramTableRowBytes(contract.headDim, 'bf16');
  const targetRow = ngramTableRowBytes(contract.headDim, 'q4_0');
  await mkdir(destinationDir, { recursive: false });
  for (const file of [...kept.map((shard) => shard.filename), manifest.tokenizer?.file ?? []].flat()) {
    await link(path.join(sourceDir, file), path.join(destinationDir, file));
  }
  for (const shard of tableShards) {
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(path.join(sourceDir, shard.filename), { highWaterMark: 1 << 22 })) hash.update(chunk);
    if (hash.digest('hex') !== shard.hash) throw new Error(`${shard.filename} does not match its checksum.`);
  }
  const shards = [...kept];
  const tensors = { ...manifest.tensors };
  for (const [index, [name, tensor]] of parts.entries()) {
    const [rows, width] = tensor.shape;
    if (width !== contract.headDim || tensor.size !== rows * sourceRow || tensor.spans) throw new Error(`${name} is not a whole BF16 table part.`);
    const filename = generateShardFilename(shards.length);
    const input = await open(path.join(sourceDir, manifest.shards[tensor.shard].filename), 'r');
    const output = await open(path.join(destinationDir, filename), 'wx');
    const hash = createHash('sha256');
    try {
      for (let row = 0; row < rows; row += CHUNK_ROWS) {
        const bytes = new Uint8Array(Math.min(CHUNK_ROWS, rows - row) * sourceRow);
        const { bytesRead } = await input.read(bytes, 0, bytes.byteLength, tensor.offset + row * sourceRow);
        if (bytesRead !== bytes.byteLength) throw new Error(`${name} ended early.`);
        const packed = quantizeBf16RowsToQ40(bytes);
        hash.update(packed);
        await output.writeFile(packed);
      }
    } finally {
      await input.close();
      await output.close();
    }
    const previous = shards.at(-1);
    const size = rows * targetRow;
    tensors[name] = { ...tensor, shard: shards.length, offset: 0, size, dtype: 'Q4_0' };
    shards.push({ index: shards.length, filename, size, hash: hash.digest('hex'), offset: previous ? previous.offset + previous.size : 0 });
    onProgress?.(index + 1, parts.length);
  }
  const handles = new Map();
  let roots;
  try {
    const rebuilt = await buildIntegrityExtensions(manifest, {
      tensorMap: Object.fromEntries(parts.map(([name]) => [name, tensors[name]])),
      readShardRange: async (index, offset, length) => {
        if (!handles.has(index)) handles.set(index, await open(path.join(destinationDir, shards[index].filename), 'r'));
        const bytes = new Uint8Array(length);
        await handles.get(index).read(bytes, 0, length, offset);
        return bytes;
      },
    });
    roots = rebuilt.integrityExtensions.blockMerkle.roots;
  } finally {
    await Promise.all([...handles.values()].map((handle) => handle.close()));
  }
  const described = await describeQuantizedArtifact(manifestText, { modelId, shards, tensors, roots });
  await writeFile(path.join(destinationDir, 'manifest.json'), described.manifestText, { flag: 'wx' });
  return described;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [sourceDir, destinationDir, modelId] = process.argv.slice(2);
  if (!modelId) throw new Error('Usage: node tools/quantize-ngram-table.js <artifact dir> <new dir> <new model id>');
  const { manifest, manifestHash } = await quantizeNgramTable({ sourceDir, destinationDir, modelId,
    onProgress: (done, total) => { if (done % 16 === 0) console.log(`${done} of ${total} table parts`); } });
  console.log(JSON.stringify({ modelId, manifestHash, totalSize: manifest.totalSize, shards: manifest.shards.length }));
}
