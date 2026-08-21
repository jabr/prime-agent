import { mkdir, readFile, rename, writeFile } from "fs/promises";
import { join } from "path";

const POTION_MODEL_ID = "minishlab/potion-base-8M";
export const POTION_DIM = 256;
export const POTION_VOCAB_SIZE = 29528;
const F16_CACHE_FILENAME = "potion-base-8M.f16.bin";
const VOCAB_CACHE_FILENAME = "potion-base-8M.vocab.json";
const SAFETENSORS_URL = `https://huggingface.co/${POTION_MODEL_ID}/resolve/main/model.safetensors`;
const VOCAB_URL = `https://huggingface.co/${POTION_MODEL_ID}/resolve/main/vocab.txt`;
const SPACE_MARKER = "\u0120";

export interface EmbeddingTable {
	readonly dim: number;
	readonly vocab: readonly string[];
	/** Mean of matched token vectors, L2-normalized. Undefined if no vocab token matches. */
	embed(text: string): Float32Array | undefined;
	/** Vector for a single vocab token (with or without leading space). Undefined if unknown. */
	vectorFor(token: string): Float32Array | undefined;
}

/**
 * Greedy longest-match segmentation of lowercased text against the vocab.
 * Vocab entries with the WordPiece space marker are matched in both their
 * " token" and "token" surface forms.
 */
export function tokenizeWithVocab(text: string, vocab: readonly string[]): string[] {
	const lookup = buildVocabLookup(vocab);
	return tokenizeTextWithLookup(text.toLowerCase(), lookup);
}

export function createEmbeddingTable(vocab: readonly string[], rows: Float32Array, dim: number): EmbeddingTable {
	if (dim <= 0) {
		throw new Error("embedding dim must be positive");
	}
	if (rows.length < vocab.length * dim) {
		throw new Error("embedding rows do not cover the vocab");
	}
	const lookup = buildVocabLookup(vocab);
	const vectorFor = (token: string): Float32Array | undefined => {
		const rowIndex = lookup.entries.get(token.toLowerCase());
		if (rowIndex === undefined) {
			return undefined;
		}
		return rows.slice(rowIndex * dim, (rowIndex + 1) * dim);
	};
	return {
		dim,
		vocab,
		vectorFor,
		embed(text: string) {
			const tokens = tokenizeTextWithLookup(text.toLowerCase(), lookup);
			if (tokens.length === 0) {
				return undefined;
			}
			const mean = new Float32Array(dim);
			let matched = 0;
			for (const token of tokens) {
				const vector = vectorFor(token);
				if (!vector) {
					continue;
				}
				matched++;
				for (let i = 0; i < dim; i++) {
					mean[i] += vector[i];
				}
			}
			if (matched === 0) {
				return undefined;
			}
			let norm = 0;
			for (let i = 0; i < dim; i++) {
				mean[i] /= matched;
				norm += mean[i] * mean[i];
			}
			norm = Math.sqrt(norm);
			if (norm === 0) {
				return undefined;
			}
			for (let i = 0; i < dim; i++) {
				mean[i] /= norm;
			}
			return mean;
		},
	};
}

interface VocabLookup {
	byLengthDesc: number[];
	entries: Map<string, number>;
}

function buildVocabLookup(vocab: readonly string[]): VocabLookup {
	const entries = new Map<string, number>();
	for (let i = 0; i < vocab.length; i++) {
		const entry = vocab[i];
		const stripped = entry.replaceAll(SPACE_MARKER, "").toLowerCase();
		if (stripped.length > 0 && !entries.has(stripped)) {
			entries.set(stripped, i);
		}
		const spaced = entry.startsWith(SPACE_MARKER) ? ` ${entry.slice(1)}`.toLowerCase() : null;
		if (spaced && spaced.trim().length > 0 && !entries.has(spaced)) {
			entries.set(spaced, i);
		}
	}
	const byLengthDesc = [...new Set([...entries.keys()].map((token) => token.length))].sort((a, b) => b - a);
	return { byLengthDesc, entries };
}

function tokenizeTextWithLookup(text: string, lookup: VocabLookup): string[] {
	const tokens: string[] = [];
	let i = 0;
	while (i < text.length) {
		let matched = false;
		for (const length of lookup.byLengthDesc) {
			if (length > text.length - i) {
				continue;
			}
			const candidate = text.slice(i, i + length);
			if (lookup.entries.has(candidate)) {
				tokens.push(candidate);
				i += length;
				matched = true;
				break;
			}
		}
		if (!matched) {
			i++;
		}
	}
	return tokens;
}

const f32Scratch = new Float32Array(1);
const i32Scratch = new Int32Array(f32Scratch.buffer);

/** Round-to-nearest-even float32 -> IEEE 754 half-precision bits. */
export function float32ToF16Bits(value: number): number {
	f32Scratch[0] = value;
	const x = i32Scratch[0];
	const sign = (x >>> 16) & 0x8000;
	const exp = (x >>> 23) & 0xff;
	const mant = x & 0x007fffff;
	if (exp === 0xff) {
		return sign | 0x7c00 | (mant !== 0 ? 0x0200 : 0);
	}
	if (exp === 0) {
		return sign;
	}
	const halfExp = exp - 127 + 15;
	if (halfExp >= 0x1f) {
		return sign | 0x7c00;
	}
	if (halfExp <= 0) {
		const full = mant | 0x00800000;
		const halfMant = Math.round(full * 2 ** (exp - 126));
		if (halfMant >= 0x400) {
			return sign | 0x400;
		}
		return sign | halfMant;
	}
	let halfMant = mant >>> 13;
	const remainder = mant & 0x1fff;
	if (remainder > 0x1000 || (remainder === 0x1000 && (halfMant & 1) === 1)) {
		halfMant++;
	}
	if (halfMant === 0x800) {
		return sign | ((halfExp + 1) << 10);
	}
	return sign | (halfExp << 10) | halfMant;
}

export function f16BitsToFloat(bits: number): number {
	const sign = (bits & 0x8000) !== 0 ? -1 : 1;
	const exp = (bits >>> 10) & 0x1f;
	const mant = bits & 0x03ff;
	if (exp === 0) {
		return sign * mant * 2 ** -24;
	}
	if (exp === 0x1f) {
		return mant !== 0 ? NaN : sign * Infinity;
	}
	return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

export function encodeFp16(values: ArrayLike<number>): Uint16Array {
	const halves = new Uint16Array(values.length);
	for (let i = 0; i < values.length; i++) {
		halves[i] = float32ToF16Bits(values[i]);
	}
	return halves;
}

export function decodeFp16(halves: ArrayLike<number>): Float32Array {
	const values = new Float32Array(halves.length);
	for (let i = 0; i < halves.length; i++) {
		values[i] = f16BitsToFloat(halves[i]);
	}
	return values;
}

export interface ConvertedSafetensors {
	fp16: Uint16Array;
	vocabSize: number;
	dim: number;
}

/** Parse a safetensors buffer and convert its "embeddings" F32 tensor to fp16. */
export function convertSafetensorsToFp16(data: Uint8Array): ConvertedSafetensors {
	if (data.byteLength < 8) {
		throw new Error("safetensors buffer too small");
	}
	const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
	const headerLength = Number(view.getBigUint64(0, true));
	const headerBytes = data.subarray(8, 8 + headerLength);
	if (headerBytes.length < headerLength) {
		throw new Error("safetensors header truncated");
	}
	const header = JSON.parse(new TextDecoder().decode(headerBytes)) as Record<string, unknown>;
	const entry = header.embeddings;
	if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
		throw new Error('safetensors header has no "embeddings" tensor');
	}
	const tensor = entry as { dtype?: unknown; shape?: unknown; data_offsets?: unknown };
	if (tensor.dtype !== "F32") {
		throw new Error(`unsupported embeddings dtype: ${String(tensor.dtype)}`);
	}
	if (
		!Array.isArray(tensor.shape) ||
		tensor.shape.length !== 2 ||
		!Array.isArray(tensor.data_offsets) ||
		tensor.data_offsets.length !== 2
	) {
		throw new Error("unexpected embeddings tensor shape");
	}
	const [vocabSize, dim] = tensor.shape as number[];
	const [start, end] = tensor.data_offsets as number[];
	const count = vocabSize * dim;
	if ((end - start) / 4 < count) {
		throw new Error("safetensors embeddings data truncated");
	}
	// data_offsets are relative to the data section, which starts after the
	// 8-byte header length and the header JSON.
	const dataStart = 8 + headerLength;
	const halves = new Uint16Array(count);
	for (let i = 0; i < count; i++) {
		halves[i] = float32ToF16Bits(view.getFloat32(dataStart + start + i * 4, true));
	}
	return { fp16: halves, vocabSize, dim };
}

/**
 * Load the potion-base-32k embedding table, using an fp16 + vocab cache under
 * cacheDir and downloading/converting on miss. Returns undefined on any
 * failure so callers can degrade to BM25-only search.
 */
export async function loadEmbeddingTable(cacheDir: string): Promise<EmbeddingTable | undefined> {
	try {
		const cached = await readTableFromCache(cacheDir);
		if (cached) {
			return cached;
		}
		const headers = huggingFaceHeaders();
		const [safetensorsRes, vocabRes] = await Promise.all([
			fetch(SAFETENSORS_URL, { headers }),
			fetch(VOCAB_URL, { headers }),
		]);
		if (!safetensorsRes.ok || !vocabRes.ok) {
			return undefined;
		}
		const safetensors = new Uint8Array(await safetensorsRes.arrayBuffer());
		const vocabRaw = parseVocabTxt(await vocabRes.text());
		if (vocabRaw === undefined) {
			return undefined;
		}
		const converted = convertSafetensorsToFp16(safetensors);
		const vocab = vocabRaw;
		if (converted.vocabSize < vocab.length) {
			return undefined;
		}
		await writeCache(cacheDir, converted.fp16, vocab);
		return createEmbeddingTable(vocab, decodeFp16(converted.fp16), converted.dim);
	} catch {
		return undefined;
	}
}

/**
 * HF gateways in some environments reject anonymous requests even for public
 * repos, so send the standard HF_TOKEN when present.
 */
function huggingFaceHeaders(): Record<string, string> | undefined {
	const token = process.env.HF_TOKEN;
	return token ? { Authorization: `Bearer ${token}` } : undefined;
}

/** One token per line, index = row. A single trailing newline is expected. */
function parseVocabTxt(text: string): string[] | undefined {
	if (text.length === 0) {
		return undefined;
	}
	const lines = text.split("\n");
	if (lines.at(-1) === "") {
		lines.pop();
	}
	if (lines.some((line) => typeof line !== "string")) {
		return undefined;
	}
	return lines;
}

async function readTableFromCache(cacheDir: string): Promise<EmbeddingTable | undefined> {
	try {
		const [bin, vocabRaw] = await Promise.all([
			readFile(join(cacheDir, F16_CACHE_FILENAME)),
			readFile(join(cacheDir, VOCAB_CACHE_FILENAME), "utf8"),
		]);
		const vocab = JSON.parse(vocabRaw) as unknown;
		if (!Array.isArray(vocab) || vocab.some((entry) => typeof entry !== "string")) {
			return undefined;
		}
		if (bin.byteLength % 2 !== 0) {
			return undefined;
		}
		const halves = new Uint16Array(bin.buffer, bin.byteOffset, bin.byteLength / 2);
		return createEmbeddingTable(vocab as string[], decodeFp16(halves), POTION_DIM);
	} catch {
		return undefined;
	}
}

async function writeCache(cacheDir: string, halves: Uint16Array, vocab: string[]): Promise<void> {
	await mkdir(cacheDir, { recursive: true });
	const binView = new Uint8Array(halves.length * 2);
	const binDataView = new DataView(binView.buffer);
	for (let i = 0; i < halves.length; i++) {
		binDataView.setUint16(i * 2, halves[i], true);
	}
	await Promise.all([
		writeFileAtomic(join(cacheDir, F16_CACHE_FILENAME), binView),
		writeFileAtomic(join(cacheDir, VOCAB_CACHE_FILENAME), new TextEncoder().encode(JSON.stringify(vocab))),
	]);
}

async function writeFileAtomic(filePath: string, data: Uint8Array): Promise<void> {
	const tmpPath = `${filePath}.tmp`;
	await writeFile(tmpPath, data);
	await rename(tmpPath, filePath);
}
