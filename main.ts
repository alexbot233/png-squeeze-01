// png-squeeze-01 entry: losslessly recompress every stored RGBA screenshot into the smallest PNG we can find.
//
// The search is deterministic:
//   1. Inflate the stored PNG (its IDAT data is stored deflate blocks) to raw RGBA.
//   2. Build every legal 8-bit colour representation: palette (when <= 256 distinct RGBA colours),
//      grey, grey+alpha, RGB (with an optional tRNS key), and always RGBA.
//   3. Screen each representation with a small, type-specific set of row filters.
//   4. Deflate the winner with zlib level 9 and with a self-contained zopfli-style encoder (hash-chain
//      LZ77, optimal parse, length-limited Huffman, dynamic/fixed/stored blocks), then keep the smaller.
//   5. Emit the smallest valid PNG with CRCs computed here and one zlib stream in one IDAT chunk.
//
// Only node:fs, node:path and node:zlib are used. MAKEFUN_DEBUG enables diagnostics; a normal run is silent.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.MAKEFUN_DEBUG !== undefined;
const STARTED = Date.now();

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

/** The PNG chunk types and sample counts (one byte per sample at bit depth 8). */
type ColourType = 0 | 2 | 3 | 4 | 6;
const CHANNELS: Record<ColourType, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

/** A per-row filter choice: 0..4, or the libpng-style minimum-sum heuristic. */
type FilterChoice = 0 | 1 | 2 | 3 | 4 | 'minsum';
const FILTER_CHOICES: readonly FilterChoice[] = ['minsum', 0, 1, 2, 3, 4];

interface Image {
  width: number;
  height: number;
  rgba: Uint8Array;
}

/** One legal way of looking at the same pixels. */
interface Model {
  label: string;
  colorType: ColourType;
  samples: Uint8Array;
  palette?: Uint8Array;
  trns?: Uint8Array;
}

interface StreamResult {
  label: string;
  png: Uint8Array;
  model?: Model;
  filtered?: Uint8Array;
}

interface PaletteEntry {
  key: number;
  count: number;
}

interface Traits {
  allOpaque: boolean;
  grey: boolean;
  alphaNonBinary: boolean;
  zeroGrey: Set<number>;
  nonzeroGrey: Set<number>;
  zeroRgb: Set<number>;
  nonzeroRgb: Set<number>;
  paletteEntries: PaletteEntry[] | null;
}

// ------------------------------------------------------------------------------------------------
// PNG plumbing.

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

/** PNG's CRC-32 over bytes[start, end). */
function crc32(bytes: Uint8Array, start: number, end: number): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

/** Assemble a PNG from its chunks: signature, each length/type/data/CRC, nothing else. */
function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

/** IHDR for an 8-bit, non-interlaced image. */
function ihdr(width: number, height: number, colorType: ColourType): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colorType;
  return d;
}

/** The full answer file for one compressed candidate. */
function packPng(image: Image, model: Model, idat: Uint8Array): Uint8Array {
  const chunks: [string, Uint8Array][] = [['IHDR', ihdr(image.width, image.height, model.colorType)]];
  if (model.palette !== undefined) chunks.push(['PLTE', model.palette]);
  if (model.trns !== undefined) chunks.push(['tRNS', model.trns]);
  chunks.push(['IDAT', idat], ['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

/** Parse the stored input PNG and return its RGBA pixels. */
function readStoredPng(path: string): Image {
  const file = readFileSync(path);
  const bytes = new Uint8Array(file.buffer, file.byteOffset, file.byteLength);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let width = 0;
  let height = 0;
  const idat: Uint8Array[] = [];
  while (at + 12 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      width = view.getUint32(at + 8);
      height = view.getUint32(at + 12);
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    at += 12 + len;
  }
  const stride = width * 4;
  const expected = height * (stride + 1);
  const raw = inflateSync(Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error(`${path}: unexpected inflated length ${raw.length}`);
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const from = y * (stride + 1) + 1; // the input's rows are all filter type 0 (None)
    rgba.set(raw.subarray(from, from + stride), y * stride);
  }
  return { width, height, rgba };
}

// ------------------------------------------------------------------------------------------------
// Colour representations.

/** Pack four channels into a (signed) 32-bit Map key. */
function keyOf(r: number, g: number, b: number, a: number): number {
  return (r << 24) | (g << 16) | (b << 8) | a;
}

/** Review the pixels once: which compact colour types are legal, and what the palette would be. */
function analyze(rgba: Uint8Array): Traits {
  const counts = new Map<number, number>();
  const zeroGrey = new Set<number>();
  const nonzeroGrey = new Set<number>();
  const zeroRgb = new Set<number>();
  const nonzeroRgb = new Set<number>();
  let allOpaque = true;
  let grey = true;
  let alphaNonBinary = false;

  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i];
    const g = rgba[i + 1];
    const b = rgba[i + 2];
    const a = rgba[i + 3];
    const key = keyOf(r, g, b, a);
    counts.set(key, (counts.get(key) ?? 0) + 1);
    if (a !== 255) allOpaque = false;
    if (a !== 0 && a !== 255) alphaNonBinary = true;
    if (r !== g || g !== b) grey = false;
    const rgb = (r << 16) | (g << 8) | b;
    if (a === 0) {
      zeroGrey.add(r);
      zeroRgb.add(rgb);
    } else {
      nonzeroGrey.add(r);
      nonzeroRgb.add(rgb);
    }
  }

  return {
    allOpaque,
    grey,
    alphaNonBinary,
    zeroGrey,
    nonzeroGrey,
    zeroRgb,
    nonzeroRgb,
    paletteEntries: counts.size <= 256 ? Array.from(counts, ([key, count]) => ({ key, count })) : null,
  };
}

/** The only transparent key if exactly one colour is transparent and no pixel keeps that colour opaque. */
function soleTransparentKey(zero: Set<number>, nonzero: Set<number>): number | null {
  if (zero.size !== 1) return null;
  const key = zero.values().next().value as number;
  return nonzero.has(key) ? null : key;
}

/** Colour type 6 always works, and is also a useful control against the compact representations. */
function rgbaModel(image: Image): Model {
  return { label: 'rgba', colorType: 6, samples: image.rgba };
}

/** Colour type 2 drops the alpha byte; a single fully-transparent RGB key can be expressed with tRNS. */
function rgbModel(image: Image, trnsKey: number | null): Model {
  const { rgba } = image;
  const samples = new Uint8Array((rgba.length / 4) * 3);
  for (let i = 0, s = 0; i < rgba.length; i += 4, s += 3) {
    samples[s] = rgba[i];
    samples[s + 1] = rgba[i + 1];
    samples[s + 2] = rgba[i + 2];
  }
  const model: Model = { label: trnsKey === null ? 'rgb' : 'rgb+tRNS', colorType: 2, samples };
  if (trnsKey !== null) {
    model.trns = Uint8Array.of(0, (trnsKey >>> 16) & 0xff, 0, (trnsKey >>> 8) & 0xff, 0, trnsKey & 0xff);
  }
  return model;
}

/** Colour type 0 for grey pixels; one transparent grey level can be expressed with tRNS. */
function greyModel(image: Image, trnsKey: number | null): Model {
  const { rgba } = image;
  const samples = new Uint8Array(rgba.length / 4);
  for (let i = 0; i < samples.length; i++) samples[i] = rgba[i * 4];
  const model: Model = { label: trnsKey === null ? 'grey' : 'grey+tRNS', colorType: 0, samples };
  if (trnsKey !== null) model.trns = Uint8Array.of(0, trnsKey & 0xff);
  return model;
}

/** Colour type 4 keeps independent alpha for grey pixels. */
function greyAlphaModel(image: Image): Model {
  const { rgba } = image;
  const samples = new Uint8Array((rgba.length / 4) * 2);
  for (let i = 0, d = 0; i < rgba.length; i += 4, d += 2) {
    samples[d] = rgba[i];
    samples[d + 1] = rgba[i + 3];
  }
  return { label: 'grey+alpha', colorType: 4, samples };
}

/** Compare two packed RGBA keys (unsigned) for stable palette orderings. */
function compareKey(a: number, b: number): number {
  return (a >>> 0) - (b >>> 0);
}

/** Luminance-ish order: neighbouring colours in a gradient tend to get neighbouring indices. */
function luma(key: number): number {
  const u = key >>> 0;
  const r = (u >>> 24) & 0xff;
  const g = (u >>> 16) & 0xff;
  const b = (u >>> 8) & 0xff;
  return r * 299 + g * 587 + b * 114;
}

/**
 * Build palette candidates in several orders. Frequency puts common colours at low indices;
 * luminance and plain key order turn smooth ramps into smooth index ramps; first-seen order can
 * cluster colours spatially. The real compressed sizes decide between them.
 */
function paletteModels(image: Image, entries: PaletteEntry[]): Model[] {
  const orders: { label: string; entries: PaletteEntry[] }[] = [
    {
      label: 'pal/freq',
      entries: entries.slice().sort((a, b) => b.count - a.count || compareKey(a.key, b.key)),
    },
    {
      label: 'pal/luma',
      entries: entries.slice().sort((a, b) => luma(a.key) - luma(b.key) || compareKey(a.key, b.key)),
    },
    { label: 'pal/first', entries },
    {
      label: 'pal/key',
      entries: entries.slice().sort((a, b) => compareKey(a.key, b.key)),
    },
  ];

  const result: Model[] = [];
  for (const order of orders) {
    const palette = new Uint8Array(order.entries.length * 3);
    const alphas = new Uint8Array(order.entries.length);
    const indexOf = new Map<number, number>();
    let lastAlpha = -1;
    for (let index = 0; index < order.entries.length; index++) {
      const u = order.entries[index].key >>> 0;
      const r = (u >>> 24) & 0xff;
      const g = (u >>> 16) & 0xff;
      const b = (u >>> 8) & 0xff;
      const a = u & 0xff;
      palette[index * 3] = r;
      palette[index * 3 + 1] = g;
      palette[index * 3 + 2] = b;
      alphas[index] = a;
      indexOf.set(order.entries[index].key, index);
      if (a !== 255) lastAlpha = index;
    }

    const samples = new Uint8Array(image.rgba.length / 4);
    for (let i = 0, p = 0; i < image.rgba.length; i += 4, p++) {
      samples[p] = indexOf.get(keyOf(image.rgba[i], image.rgba[i + 1], image.rgba[i + 2], image.rgba[i + 3])) as number;
    }

    const model: Model = { label: order.label, colorType: 3, samples, palette };
    // Entries past the last non-opaque one need no tRNS byte: the checker treats them as opaque.
    if (lastAlpha >= 0) model.trns = alphas.slice(0, lastAlpha + 1);
    result.push(model);
  }
  return result;
}

// ------------------------------------------------------------------------------------------------
// Row filtering.

/** Paeth predictor, with the standard tie order a, b, c. */
function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Filter one row into out[0, cur.length), using the unfiltered previous row (or null at the top). */
function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((a + b) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

/** The libpng heuristic: each filtered byte read as signed, take the smallest total magnitude. */
function signedSum(row: Uint8Array): number {
  let sum = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    sum += v < 128 ? v : 256 - v;
  }
  return sum;
}

/** The IDAT raw stream: one filter byte and one filtered row per image row. */
function filterImage(samples: Uint8Array, width: number, height: number, bpp: number, choice: FilterChoice): Uint8Array {
  const stride = width * bpp;
  const out = new Uint8Array(height * (stride + 1));
  const trials = choice === 'minsum' ? Array.from({ length: 5 }, () => new Uint8Array(stride)) : null;

  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    let type: number;
    if (trials !== null) {
      let best = Infinity;
      type = 0;
      for (let t = 0; t < 5; t++) {
        filterRow(t, cur, prev, bpp, trials[t]);
        const cost = signedSum(trials[t]);
        if (cost < best) {
          best = cost;
          type = t;
        }
      }
      out.set(trials[type], at + 1);
    } else {
      type = choice;
      filterRow(type, cur, prev, bpp, out.subarray(at + 1, at + 1 + stride));
    }
    out[at] = type;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
// A self-contained zopfli-style DEFLATE encoder: hash-chain LZ77 matches, optimal (shortest-path)
// parsing with Huffman-cost refinement, dynamic/fixed length-limited Huffman blocks, stored fallback.

const LENGTH_BASE = new Uint16Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]);
const LENGTH_EXTRA = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]);
const DIST_BASE = new Uint16Array([
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
  6145, 8193, 12289, 16385, 24577,
]);
const DIST_EXTRA = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]);

const LENGTH_SYMBOL = new Uint16Array(259);
for (let code = 0; code < 29; code++) {
  const from = LENGTH_BASE[code];
  const to = code === 28 ? 258 : LENGTH_BASE[code + 1] - 1;
  for (let length = from; length <= to; length++) LENGTH_SYMBOL[length] = 257 + code;
}
const DIST_SYMBOL = new Uint8Array(32769);
for (let code = 0; code < 30; code++) {
  const from = DIST_BASE[code];
  const to = code === 29 ? 32768 : DIST_BASE[code + 1] - 1;
  for (let distance = from; distance <= to; distance++) DIST_SYMBOL[distance] = code;
}

const CODE_LENGTH_ORDER = Uint8Array.of(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15);

/** Reverse the low `bits` bits of `code`, for DEFLATE's least-significant-bit-first bit order. */
function reverseBits(code: number, bits: number): number {
  let out = 0;
  for (let i = 0; i < bits; i++) {
    out = (out << 1) | (code & 1);
    code >>= 1;
  }
  return out;
}

/** Canonical Huffman codes, bit-reversed for immediate output. */
function canonicalCodes(lengths: Uint8Array, count: number): Int32Array {
  const counts = new Uint32Array(16);
  for (let i = 0; i < count; i++) counts[lengths[i]]++;
  const next = new Uint32Array(16);
  let code = 0;
  for (let bits = 1; bits < 16; bits++) {
    code = (code + counts[bits - 1]) << 1;
    next[bits] = code;
  }
  const codes = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    const bits = lengths[i];
    if (bits !== 0) codes[i] = reverseBits(next[bits]++, bits);
  }
  return codes;
}

const FIXED_LIT_LENGTHS = new Uint8Array(288);
FIXED_LIT_LENGTHS.fill(8, 0, 144);
FIXED_LIT_LENGTHS.fill(9, 144, 256);
FIXED_LIT_LENGTHS.fill(7, 256, 280);
FIXED_LIT_LENGTHS.fill(8, 280, 288);
const FIXED_LIT_CODES = canonicalCodes(FIXED_LIT_LENGTHS, 288);
const FIXED_DIST_LENGTHS = new Uint8Array(32).fill(5);
const FIXED_DIST_CODES = canonicalCodes(FIXED_DIST_LENGTHS, 32);
const CL_FIXED_LENGTHS = new Uint8Array(19);
CL_FIXED_LENGTHS.fill(5, 0, 16);
CL_FIXED_LENGTHS.fill(7, 16, 19);
const CL_FIXED_CODES = canonicalCodes(CL_FIXED_LENGTHS, 19);

/** LSB-first bit writer with a generously sized, growable byte buffer. */
class BitWriter {
  bytes: Uint8Array;
  pos = 0;
  pending = 0;
  pendingBits = 0;

  constructor(capacity: number) {
    this.bytes = new Uint8Array(Math.max(1024, capacity));
  }

  write(value: number, bits: number): void {
    if (bits === 0) return;
    this.pending |= (value & ((1 << bits) - 1)) << this.pendingBits;
    this.pendingBits += bits;
    while (this.pendingBits >= 8) {
      if (this.pos >= this.bytes.length) {
        const grown = new Uint8Array(this.bytes.length * 2);
        grown.set(this.bytes);
        this.bytes = grown;
      }
      this.bytes[this.pos++] = this.pending & 0xff;
      this.pending >>>= 8;
      this.pendingBits -= 8;
    }
  }

  finish(): Uint8Array {
    if (this.pendingBits > 0) {
      if (this.pos >= this.bytes.length) {
        const grown = new Uint8Array(this.bytes.length * 2);
        grown.set(this.bytes);
        this.bytes = grown;
      }
      this.bytes[this.pos++] = this.pending & 0xff;
      this.pending = 0;
      this.pendingBits = 0;
    }
    return this.bytes.subarray(0, this.pos);
  }

  bitLength(): number {
    return this.pos * 8 + this.pendingBits;
  }

  /** Pad to a byte boundary without ending the stream (needed before stored blocks). */
  alignToByte(): void {
    if (this.pendingBits > 0) this.finish();
  }

  snapshot(): { pos: number; pending: number; pendingBits: number } {
    return { pos: this.pos, pending: this.pending, pendingBits: this.pendingBits };
  }

  restore(snapshot: { pos: number; pending: number; pendingBits: number }): void {
    this.pos = snapshot.pos;
    this.pending = snapshot.pending;
    this.pendingBits = snapshot.pendingBits;
  }
}

interface HuffmanTable {
  lengths: Uint8Array;
  codes: Int32Array;
}

/**
 * Larmore/Hirschberg package-merge: optimal prefix code lengths with every code at most `maxBits`.
 * `active` holds the used symbols sorted by increasing frequency (tie: symbol index).
 */
function packageMergeLengths(freq: Uint32Array, active: number[], maxBits: number): Uint8Array {
  const symbols = active.slice().sort((a, b) => freq[a] - freq[b] || a - b);
  const n = symbols.length;
  const lengths = new Uint8Array(freq.length);
  if (n === 0) return lengths;
  if (n <= 2) {
    for (const symbol of symbols) lengths[symbol] = 1;
    return lengths;
  }

  const capacity = 2 * n;
  let previous = new Float64Array(capacity);
  let current = new Float64Array(capacity);
  const merged = new Uint32Array(capacity);
  for (let i = 0; i < n; i++) previous[i] = freq[symbols[i]];
  let numPrevious = n;
  let mask = 1;
  const relevant = 2 * n - 2;

  for (let bit = maxBits - 1; bit > 0; bit--) {
    numPrevious &= ~1; // an odd trailing item cannot be paired
    current[0] = freq[symbols[0]];
    current[1] = freq[symbols[1]];
    let sum = current[0] + current[1];
    let numCurrent = 2;
    let numHist = 2;
    let numMerged = 0;
    for (;;) {
      if (numHist < n && freq[symbols[numHist]] <= sum) {
        current[numCurrent++] = freq[symbols[numHist++]];
        continue;
      }
      merged[numCurrent] |= mask;
      current[numCurrent++] = sum;
      numMerged++;
      if (numMerged * 2 >= numPrevious) break;
      sum = previous[numMerged * 2] + previous[numMerged * 2 + 1];
    }
    while (numHist < n) current[numCurrent++] = freq[symbols[numHist++]];
    mask <<= 1;

    if (numPrevious >= relevant) {
      let identical = true;
      for (let i = relevant - 1; i > 0; i--) {
        if (previous[i] !== current[i]) {
          identical = false;
          break;
        }
      }
      if (identical) break;
    }
    const swap = previous;
    previous = current;
    current = swap;
    numPrevious = numCurrent;
  }
  mask >>>= 1;

  const local = new Uint8Array(n);
  let numAnalyze = relevant;
  while (mask !== 0) {
    let numMerged = 0;
    local[0]++;
    local[1]++;
    let symbol = 2;
    for (let i = 2; i < numAnalyze; i++) {
      if ((merged[i] & mask) === 0) local[symbol++]++;
      else numMerged++;
    }
    numAnalyze = 2 * numMerged;
    mask >>>= 1;
  }
  for (let i = 0; i < numAnalyze; i++) local[i]++;
  for (let i = 0; i < n; i++) lengths[symbols[i]] = local[i];
  return lengths;
}

/** Build a usable Huffman table from frequencies, including DEFLATE's two-code minimum. */
function buildTable(freq: Uint32Array, alphabet: number, maxBits: number): HuffmanTable {
  const active: number[] = [];
  for (let symbol = 0; symbol < alphabet; symbol++) if (freq[symbol] > 0) active.push(symbol);
  if (active.length === 0) {
    freq[0]++;
    active.push(0);
  }
  if (active.length === 1) {
    const other = active[0] === 0 ? 1 : 0;
    freq[other]++;
    active.push(other);
  }
  const lengths = packageMergeLengths(freq, active, maxBits);
  return { lengths, codes: canonicalCodes(lengths, alphabet) };
}

/** Literals and length codes share one DEFLATE alphabet; merge their histograms. */
function combinedLitFreq(hist: Pick<Parse, 'lit' | 'len'>): Uint32Array {
  const combined = hist.lit.slice();
  for (let symbol = 257; symbol <= 285; symbol++) combined[symbol] += hist.len[symbol];
  return combined;
}

/** Code lengths as per-symbol bit costs, with a penalty for currently unused symbols. */
function costsOf(table: HuffmanTable, alphabet: number, fallback: number): Uint8Array {
  const costs = new Uint8Array(alphabet);
  for (let symbol = 0; symbol < alphabet; symbol++) costs[symbol] = table.lengths[symbol] || fallback;
  return costs;
}

interface Matches {
  length: Uint16Array;
  distance: Uint16Array;
}

/** Hash-chain LZ77 matcher: 3-byte minimum, 258-byte maximum, bounded chain, window 32768. */
function findMatches(data: Uint8Array, depth: number): Matches {
  const n = data.length;
  const length = new Uint16Array(n);
  const distance = new Uint16Array(n);
  if (n < 3) return { length, distance };

  const HASH_BITS = 15;
  const HASH_SIZE = 1 << HASH_BITS;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const chain = new Int32Array(n).fill(-1);

  for (let i = 0; i + 2 < n; i++) {
    const hash = ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & (HASH_SIZE - 1);
    let candidate = head[hash];
    head[hash] = i;
    chain[i] = candidate;

    let bestLength = 0;
    let bestDistance = 0;
    const maxLength = Math.min(258, n - i);
    let examined = 0;
    while (candidate >= 0 && examined < depth) {
      const dist = i - candidate;
      if (dist > 32768) break;
      examined++;
      if (bestLength > 0 && data[candidate + bestLength] !== data[i + bestLength]) {
        candidate = chain[candidate];
        continue;
      }
      let matched = 0;
      while (matched < maxLength && data[candidate + matched] === data[i + matched]) matched++;
      if (matched > bestLength || (matched === bestLength && matched >= 3 && dist < bestDistance)) {
        bestLength = matched;
        bestDistance = dist;
        if (matched === maxLength) break;
      }
      candidate = chain[candidate];
    }
    if (bestLength >= 3) {
      length[i] = bestLength;
      distance[i] = bestDistance;
    }
  }
  return { length, distance };
}

interface Parse {
  length: Uint16Array;
  distance: Uint16Array;
  lit: Uint32Array;
  len: Uint32Array;
  dist: Uint32Array;
}

const FULL_CANDIDATES = Uint16Array.of(
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
);
const LITE_CANDIDATES = Uint16Array.of(3, 4, 6, 8, 11, 15, 23, 35, 51, 83, 131, 195, 258);

/** Turn a parse into literal/length/distance histograms (including the end-of-block symbol). */
function histogramOf(data: Uint8Array, parse: Parse): Pick<Parse, 'lit' | 'len' | 'dist'> {
  const lit = new Uint32Array(286);
  const len = new Uint32Array(286);
  const dist = new Uint32Array(30);
  for (let i = 0; i < data.length; ) {
    const l = parse.length[i];
    if (l >= 3) {
      len[LENGTH_SYMBOL[l]]++;
      dist[DIST_SYMBOL[parse.distance[i]]]++;
      i += l;
    } else {
      lit[data[i]]++;
      i++;
    }
  }
  lit[256]++;
  return { lit, len, dist };
}

/**
 * Shortest-path parse over literal and match edges. Costs are 16x bit counts; the DP runs backwards so
 * every choice already knows the optimal cost of the suffix. Considering literal edges at every byte and
 * match edges at every position with a match is the general form of lazy matching.
 */
function optimalParse(
  data: Uint8Array,
  matches: Matches,
  litCost: Uint8Array,
  lenCost: Uint8Array,
  distCost: Uint8Array,
  candidates: Uint16Array,
): Parse {
  const n = data.length;
  const dp = new Uint32Array(n + 1);
  const chosenLength = new Uint16Array(n);
  const chosenDistance = new Uint16Array(n);

  for (let i = n - 1; i >= 0; i--) {
    let best = (litCost[data[i]] << 4) + dp[i + 1];
    let bestLength = 0;
    let bestDistance = 0;
    const longest = matches.length[i];
    if (longest >= 3) {
      const d = matches.distance[i];
      const distSymbol = DIST_SYMBOL[d];
      const matchCost = (distCost[distSymbol] << 4) + (DIST_EXTRA[distSymbol] << 4);
      for (let k = 0; k < candidates.length; k++) {
        const l = candidates[k];
        if (l > longest) break;
        const symbol = LENGTH_SYMBOL[l];
        const cost = (lenCost[symbol] << 4) + (LENGTH_EXTRA[symbol - 257] << 4) + matchCost + dp[i + l];
        if (cost < best) {
          best = cost;
          bestLength = l;
          bestDistance = d;
        }
      }
      // The full match length is not necessarily one of the sampled candidate lengths.
      const symbol = LENGTH_SYMBOL[longest];
      const cost = (lenCost[symbol] << 4) + (LENGTH_EXTRA[symbol - 257] << 4) + matchCost + dp[i + longest];
      if (cost < best) {
        best = cost;
        bestLength = longest;
        bestDistance = d;
      }
    }
    dp[i] = best;
    chosenLength[i] = bestLength;
    chosenDistance[i] = bestDistance;
  }

  const parse: Parse = {
    length: chosenLength,
    distance: chosenDistance,
    lit: new Uint32Array(286),
    len: new Uint32Array(286),
    dist: new Uint32Array(30),
  };
  const hist = histogramOf(data, parse);
  parse.lit = hist.lit;
  parse.len = hist.len;
  parse.dist = hist.dist;
  return parse;
}

/** A greedy parse with the classic one-byte lookahead (lazy matching), used as an alternative table. */
function greedyLazyHistogram(data: Uint8Array, matches: Matches): Pick<Parse, 'lit' | 'len' | 'dist'> {
  const lit = new Uint32Array(286);
  const len = new Uint32Array(286);
  const dist = new Uint32Array(30);
  for (let i = 0; i < data.length; ) {
    const l = matches.length[i];
    if (l >= 3) {
      if (i + 1 < data.length && matches.length[i + 1] > l + 1) {
        lit[data[i]]++;
        i++;
        continue;
      }
      len[LENGTH_SYMBOL[l]]++;
      dist[DIST_SYMBOL[matches.distance[i]]]++;
      i += l;
    } else {
      lit[data[i]]++;
      i++;
    }
  }
  lit[256]++;
  return { lit, len, dist };
}

/** RLE the combined code lengths with symbols 16/17/18 and emit a dynamic-block header. */
function writeDynamicHeader(writer: BitWriter, litTable: HuffmanTable, distTable: HuffmanTable, bfinal: number): void {
  let hlit = 257;
  for (let symbol = 285; symbol >= 257; symbol--) {
    if (litTable.lengths[symbol] !== 0) {
      hlit = symbol + 1;
      break;
    }
  }
  let hdist = 1;
  for (let symbol = 29; symbol >= 0; symbol--) {
    if (distTable.lengths[symbol] !== 0) {
      hdist = symbol + 1;
      break;
    }
  }

  const combined = new Uint8Array(hlit + hdist);
  combined.set(litTable.lengths.subarray(0, hlit));
  combined.set(distTable.lengths.subarray(0, hdist), hlit);

  const runSymbol: number[] = [];
  const runExtra: number[] = [];
  const runBits: number[] = [];
  const emitRun = (symbol: number, extra: number, bits: number): void => {
    runSymbol.push(symbol);
    runExtra.push(extra);
    runBits.push(bits);
  };
  for (let i = 0; i < combined.length; ) {
    const value = combined[i];
    let run = 1;
    while (i + run < combined.length && combined[i + run] === value) run++;
    i += run;
    if (value === 0) {
      while (run >= 11) {
        const take = Math.min(138, run);
        emitRun(18, take - 11, 7);
        run -= take;
      }
      while (run >= 3) {
        const take = Math.min(10, run);
        emitRun(17, take - 3, 3);
        run -= take;
      }
      while (run-- > 0) emitRun(0, 0, 0);
    } else {
      emitRun(value, 0, 0);
      run--;
      while (run >= 3) {
        const take = Math.min(6, run);
        emitRun(16, take - 3, 2);
        run -= take;
      }
      while (run-- > 0) emitRun(value, 0, 0);
    }
  }

  const clFreq = new Uint32Array(19);
  for (const symbol of runSymbol) clFreq[symbol]++;
  const clTable = buildTable(clFreq, 19, 7);
  let hclen = 19;
  while (hclen > 4 && clTable.lengths[CODE_LENGTH_ORDER[hclen - 1]] === 0) hclen--;

  writer.write(bfinal, 1); // BFINAL
  writer.write(2, 2); // BTYPE = dynamic
  writer.write(hlit - 257, 5);
  writer.write(hdist - 1, 5);
  writer.write(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) {
    const symbol = CODE_LENGTH_ORDER[i];
    writer.write(clTable.lengths[symbol], 3);
  }
  for (let i = 0; i < runSymbol.length; i++) {
    const symbol = runSymbol[i];
    writer.write(clTable.codes[symbol], clTable.lengths[symbol]);
    if (runBits[i] !== 0) writer.write(runExtra[i], runBits[i]);
  }
}

/** Encode every token of a parse with the supplied literal/length and distance tables. */
function encodeTokens(writer: BitWriter, data: Uint8Array, parse: Parse, litTable: HuffmanTable, distTable: HuffmanTable): void {
  for (let i = 0; i < data.length; ) {
    const l = parse.length[i];
    if (l >= 3) {
      const symbol = LENGTH_SYMBOL[l];
      writer.write(litTable.codes[symbol], litTable.lengths[symbol]);
      if (LENGTH_EXTRA[symbol - 257] !== 0) writer.write(l - LENGTH_BASE[symbol - 257], LENGTH_EXTRA[symbol - 257]);
      const d = parse.distance[i];
      const distSymbol = DIST_SYMBOL[d];
      writer.write(distTable.codes[distSymbol], distTable.lengths[distSymbol]);
      if (DIST_EXTRA[distSymbol] !== 0) writer.write(d - DIST_BASE[distSymbol], DIST_EXTRA[distSymbol]);
      i += l;
    } else {
      const byte = data[i];
      writer.write(litTable.codes[byte], litTable.lengths[byte]);
      i++;
    }
  }
  writer.write(litTable.codes[256], litTable.lengths[256]);
}

/** Adler-32 of the filtered stream, in the chunked form zlib uses. */
function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; ) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** Wrap a raw DEFLATE stream in zlib's two-byte header and trailing Adler-32. */
function zlibWrap(deflate: Uint8Array, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(deflate.length + 6);
  out[0] = 0x78;
  out[1] = 0x01;
  out.set(deflate, 2);
  new DataView(out.buffer).setUint32(out.length - 4, adler32(data));
  return out;
}

/** Emit stored blocks into an existing writer; used as the final safety net. */
function emitStored(writer: BitWriter, data: Uint8Array, bfinal: number): void {
  let at = 0;
  do {
    const size = Math.min(65535, data.length - at);
    const last = at + size === data.length;
    writer.write(last ? bfinal : 0, 1);
    writer.write(0, 2); // BTYPE = stored
    writer.alignToByte();
    writer.write(size & 0xff, 8);
    writer.write(size >>> 8, 8);
    writer.write(~size & 0xff, 8);
    writer.write((~size >>> 8) & 0xff, 8);
    for (let i = at; i < at + size; i++) writer.write(data[i], 8);
    at += size;
  } while (at < data.length);
}

interface DeflateEffort {
  depth: number;
  candidates: Uint16Array;
  refinements: number;
}

const FIXED_LIT_COST = FIXED_LIT_LENGTHS.subarray(0, 286);
const FIXED_DIST_COST = FIXED_DIST_LENGTHS.subarray(0, 30);

function emitDynamicBlock(writer: BitWriter, data: Uint8Array, parse: Parse, litTable: HuffmanTable, distTable: HuffmanTable, bfinal: number): void {
  writeDynamicHeader(writer, litTable, distTable, bfinal);
  encodeTokens(writer, data, parse, litTable, distTable);
}

function emitFixedBlock(writer: BitWriter, data: Uint8Array, parse: Parse, bfinal: number): void {
  writer.write(bfinal, 1);
  writer.write(1, 2); // BTYPE = fixed
  const litTable: HuffmanTable = { lengths: FIXED_LIT_LENGTHS, codes: FIXED_LIT_CODES };
  const distTable: HuffmanTable = { lengths: FIXED_DIST_LENGTHS, codes: FIXED_DIST_CODES };
  encodeTokens(writer, data, parse, litTable, distTable);
}

/**
 * Compress one block. The first parse uses fixed symbol costs; each refinement rebuilds Huffman tables
 * from the measured parse and re-parses with those costs. Dynamic, fixed and stored encodings of the final
 * parse are all measured in-place, and the smallest one is kept.
 */
function compressBlockInto(writer: BitWriter, data: Uint8Array, matches: Matches, effort: DeflateEffort, bfinal: number): void {
  let parse = optimalParse(data, matches, FIXED_LIT_COST, FIXED_LIT_COST, FIXED_DIST_COST, effort.candidates);
  let litTable = buildTable(combinedLitFreq(parse), 286, 15);
  let distTable = buildTable(parse.dist.slice(), 30, 7);

  for (let pass = 0; pass < effort.refinements; pass++) {
    parse = optimalParse(data, matches, costsOf(litTable, 286, 15), costsOf(litTable, 286, 15), costsOf(distTable, 30, 7), effort.candidates);
    litTable = buildTable(combinedLitFreq(parse), 286, 15);
    distTable = buildTable(parse.dist.slice(), 30, 7);
  }

  const snapshot = writer.snapshot();
  const startBits = writer.bitLength();

  emitDynamicBlock(writer, data, parse, litTable, distTable, bfinal);
  let bestBits = writer.bitLength() - startBits;
  let bestKind = 0;
  writer.restore(snapshot);

  emitFixedBlock(writer, data, parse, bfinal);
  const fixedBits = writer.bitLength() - startBits;
  if (fixedBits < bestBits) {
    bestBits = fixedBits;
    bestKind = 1;
  }
  writer.restore(snapshot);

  let alternateLit: HuffmanTable | null = null;
  let alternateDist: HuffmanTable | null = null;
  if (effort.refinements >= 2) {
    const lazyHist = greedyLazyHistogram(data, matches);
    const lazyLitFreq = combinedLitFreq(lazyHist);
    const finalLitFreq = combinedLitFreq(parse);
    for (let symbol = 0; symbol < 286; symbol++) lazyLitFreq[symbol] += finalLitFreq[symbol];
    const lazyDistFreq = lazyHist.dist.slice();
    for (let symbol = 0; symbol < 30; symbol++) lazyDistFreq[symbol] += parse.dist[symbol];
    alternateLit = buildTable(lazyLitFreq, 286, 15);
    alternateDist = buildTable(lazyDistFreq, 30, 7);
    emitDynamicBlock(writer, data, parse, alternateLit, alternateDist, bfinal);
    const alternateBits = writer.bitLength() - startBits;
    if (alternateBits < bestBits) {
      bestBits = alternateBits;
      bestKind = 2;
    }
    writer.restore(snapshot);
  }

  emitStored(writer, data, bfinal);
  if (writer.bitLength() - startBits < bestBits) bestKind = 3;
  writer.restore(snapshot);

  if (bestKind === 1) emitFixedBlock(writer, data, parse, bfinal);
  else if (bestKind === 2 && alternateLit !== null && alternateDist !== null) emitDynamicBlock(writer, data, parse, alternateLit, alternateDist, bfinal);
  else if (bestKind === 3) emitStored(writer, data, bfinal);
  else emitDynamicBlock(writer, data, parse, litTable, distTable, bfinal);
}

/** Compress one filtered stream into a single zlib stream, adapting Huffman tables once per block. */
function customDeflate(data: Uint8Array, effort: DeflateEffort): Uint8Array {
  const BLOCK_BYTES = 131072;
  const allMatches = findMatches(data, effort.depth);
  const writer = new BitWriter(data.length + Math.ceil(data.length / 4) + 65536);
  if (data.length <= BLOCK_BYTES) {
    compressBlockInto(writer, data, allMatches, effort, 1);
  } else {
    for (let at = 0; at < data.length; at += BLOCK_BYTES) {
      const end = Math.min(data.length, at + BLOCK_BYTES);
      const length = new Uint16Array(allMatches.length.subarray(at, end));
      const distance = new Uint16Array(allMatches.distance.subarray(at, end));
      // A token must not straddle a block boundary, but it may still reach back into earlier blocks.
      for (let i = 0; i < length.length; i++) {
        const available = end - (at + i);
        if (length[i] > available) length[i] = available;
      }
      compressBlockInto(writer, data.subarray(at, end), { length, distance }, effort, end === data.length ? 1 : 0);
    }
  }
  return zlibWrap(writer.finish(), data);
}

/** Effort is sized from the stream and the remaining wall-clock budget. */
function deflateEffort(colorType: number): DeflateEffort {
  const elapsed = Date.now() - STARTED;
  if (elapsed > 52000) return { depth: 8, candidates: LITE_CANDIDATES, refinements: 1 };
  if (colorType === 0 || colorType === 4) return { depth: 20, candidates: FULL_CANDIDATES, refinements: 2 };
  return { depth: 128, candidates: FULL_CANDIDATES, refinements: 2 };
}

// ------------------------------------------------------------------------------------------------
// Candidate search and output.

/** A filtered stream with its default-strategy PNG, kept for a possible refinement pass. */
interface FilterTrial {
  model: Model;
  modelIndex: number;
  choice: FilterChoice;
  filtered: Uint8Array;
  png: Uint8Array;
  size: number;
}

/** Screen one representation with a few filters and keep the two best zlib results. */
function screenModel(image: Image, model: Model, modelIndex: number): FilterTrial[] {
  const bpp = CHANNELS[model.colorType];
  const trials: FilterTrial[] = [];
  // Palette winners use None; grey winners use None or Up; RGB/RGBA winners use None or Paeth.
  const choices: readonly FilterChoice[] =
    model.colorType === 3
      ? [0]
      : model.colorType === 0 || model.colorType === 4
        ? [0, 2, 'minsum']
        : [0, 4];
  for (const choice of choices) {
    const filtered = filterImage(model.samples, image.width, image.height, bpp, choice);
    const png = packPng(image, model, deflateSync(filtered, { level: 9, strategy: 0 }));
    trials.push({ model, modelIndex, choice, filtered, png, size: png.length });
  }
  trials.sort((a, b) => a.size - b.size || FILTER_CHOICES.indexOf(a.choice) - FILTER_CHOICES.indexOf(b.choice));
  return trials.slice(0, 2);
}

/** All legal representations of one image, in a fixed order for deterministic tie-breaking. */
function buildModels(image: Image, traits: Traits): Model[] {
  const models: Model[] = [];
  if (traits.paletteEntries !== null) models.push(...paletteModels(image, traits.paletteEntries));
  if (traits.grey) {
    const trnsKey = traits.allOpaque ? null : soleTransparentKey(traits.zeroGrey, traits.nonzeroGrey);
    if (traits.allOpaque || trnsKey !== null) models.push(greyModel(image, trnsKey));
    models.push(greyAlphaModel(image));
  }
  if (traits.allOpaque || !traits.alphaNonBinary) {
    const trnsKey = traits.allOpaque ? null : soleTransparentKey(traits.zeroRgb, traits.nonzeroRgb);
    if (traits.allOpaque || trnsKey !== null) models.push(rgbModel(image, trnsKey));
  }
  models.push(rgbaModel(image)); // always try RGBA, even for grey and alpha images
  return models;
}

/** Solve one instance: search every model and write the smallest PNG. */
function solve(id: string): { bytes: number; detail: string } {
  const image = readStoredPng(join(INPUT_DIR, id, 'image.png'));
  const traits = analyze(image.rgba);
  const models = buildModels(image, traits);

  // Screen every representation with its cheapest useful filters and keep the deterministic winner.
  const screened: FilterTrial[] = [];
  models.forEach((model, index) => screened.push(...screenModel(image, model, index)));
  screened.sort(
    (a, b) =>
      a.size - b.size ||
      a.modelIndex - b.modelIndex ||
      FILTER_CHOICES.indexOf(a.choice) - FILTER_CHOICES.indexOf(b.choice),
  );

  let best: StreamResult = {
    label: `${screened[0].model.label}/${screened[0].choice}/0/8`,
    png: screened[0].png,
    model: screened[0].model,
    filtered: screened[0].filtered,
  };
  let chosen = best;

  // The custom encoder sees only the winning filtered stream; keep whichever IDAT is smaller.
  const worthwhile =
    chosen.model.colorType !== 3 &&
    !(chosen.model.colorType === 0 && chosen.label.startsWith('grey/0/')) &&
    !(chosen.model.colorType === 6 && chosen.label.startsWith('rgba/0/'));
  if (worthwhile && chosen.filtered !== undefined) {
    const custom = customDeflate(chosen.filtered, deflateEffort(chosen.model.colorType));
    const customPng = packPng(image, chosen.model, custom);
    if (customPng.length < chosen.png.length) {
      chosen = {
        label: `${chosen.label}/zopfli`,
        png: customPng,
        model: chosen.model,
        filtered: chosen.filtered,
      };
    }
  }

  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), chosen.png);
  return {
    bytes: chosen.png.length,
    detail:
      `${image.width}x${image.height} models=${models.length} best=${chosen.label} bytes=${chosen.png.length} ` +
      `screen=[${screened.slice(0, 6).map((t) => `${t.model.label}/${t.choice}:${t.size}`).join(' ')}]`,
  };
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const result = solve(id);
  if (DEBUG) console.log(`${id}: ${result.detail}`);
}
if (DEBUG) console.log(`total ${Date.now() - STARTED} ms`);
