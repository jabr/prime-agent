import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { Bm25Index, tokenize } from "./bm25.js";
import type { EmbeddingTable } from "./embeddings.js";
import { rrfFuse } from "./rrf.js";

export { BM25_B, BM25_K1, Bm25Index, type Bm25SearchHit, tokenize } from "./bm25.js";
export {
	convertSafetensorsToFp16,
	createEmbeddingTable,
	decodeFp16,
	type EmbeddingTable,
	encodeFp16,
	f16BitsToFloat,
	float32ToF16Bits,
	loadEmbeddingTable,
	POTION_DIM,
	POTION_VOCAB_SIZE,
	tokenizeWithVocab,
} from "./embeddings.js";
export { RRF_DEFAULT_K, rrfFuse } from "./rrf.js";

const MAX_CHUNK_CHARS = 2000;
const MAX_SNIPPET_CHARS = 400;
const MAX_FUSION_POOL = 200;

export type HistorySearchScope = "self" | "family";

export interface HistorySearchChunk {
	chunkId: string; // `${sessionId}:${entryId ?? index}:${chunkIndex}`
	sessionId: string; // session file basename without .jsonl
	sessionPath: string; // absolute path of the session file
	sessionName?: string;
	entryId?: string;
	role: string; // user | assistant | toolResult | custom | bashExecution | ...
	timestamp?: number;
	text: string; // chunk text, bounded
}

export interface HistorySearchMatch {
	sessionId: string;
	sessionPath: string;
	sessionName?: string;
	entryId?: string;
	role: string;
	timestamp?: number;
	snippet: string; // bounded excerpt around best region, max 400 chars
	truncated: boolean;
	score: number; // RRF score
	bm25Rank?: number; // 1-based rank in the BM25-only ranking
	semanticRank?: number; // 1-based rank in the semantic-only ranking
}

export interface HistorySearchResult {
	query: string;
	limit: number;
	matches: HistorySearchMatch[];
	indexedSessions: number;
	indexedChunks: number;
	semanticAvailable: boolean;
}

export interface HistorySearchIndexOptions {
	embeddingTable?: EmbeddingTable;
}

export interface HistorySearchIndex {
	addSession(sessionId: string, chunks: HistorySearchChunk[]): void;
	removeSession(sessionId: string): void;
	search(query: string, limit: number, filter?: (chunk: HistorySearchChunk) => boolean): HistorySearchResult;
	readonly indexedSessions: number;
	readonly indexedChunks: number;
}

export function createHistorySearchIndex(options?: HistorySearchIndexOptions): HistorySearchIndex {
	const embeddingTable = options?.embeddingTable;
	const chunksById = new Map<string, HistorySearchChunk>();
	const embeddingsByChunk = new Map<string, Float32Array>();
	const chunkIdsBySession = new Map<string, string[]>();
	const bm25 = new Bm25Index();

	function removeSession(sessionId: string): void {
		const chunkIds = chunkIdsBySession.get(sessionId);
		if (!chunkIds) {
			return;
		}
		for (const chunkId of chunkIds) {
			chunksById.delete(chunkId);
			embeddingsByChunk.delete(chunkId);
			bm25.removeDocument(chunkId);
		}
		chunkIdsBySession.delete(sessionId);
	}

	return {
		removeSession,
		addSession(sessionId: string, chunks: HistorySearchChunk[]): void {
			removeSession(sessionId);
			const chunkIds: string[] = [];
			for (const chunk of chunks) {
				chunksById.set(chunk.chunkId, chunk);
				chunkIds.push(chunk.chunkId);
				bm25.addDocument(chunk.chunkId, tokenize(chunk.text));
				if (embeddingTable) {
					const vector = embeddingTable.embed(chunk.text);
					if (vector) {
						embeddingsByChunk.set(chunk.chunkId, vector);
					}
				}
			}
			chunkIdsBySession.set(sessionId, chunkIds);
		},
		search(query: string, limit: number, filter?: (chunk: HistorySearchChunk) => boolean): HistorySearchResult {
			const allowed = new Set<string>();
			for (const [chunkId, chunk] of chunksById) {
				if (!filter || filter(chunk)) {
					allowed.add(chunkId);
				}
			}
			const queryTokens = tokenize(query);
			const bm25Ranking = queryTokens.length > 0 ? bm25.search(queryTokens, MAX_FUSION_POOL, allowed) : [];
			const bm25RankById = new Map(bm25Ranking.map((hit, i) => [hit.docId, i + 1]));

			let semanticAvailable = false;
			let semanticRanking: string[] = [];
			if (embeddingTable) {
				const queryVector = embeddingTable.embed(query);
				if (queryVector) {
					semanticAvailable = true;
					const scored: { chunkId: string; score: number }[] = [];
					for (const chunkId of allowed) {
						const vector = embeddingsByChunk.get(chunkId);
						if (vector) {
							scored.push({ chunkId, score: cosine(queryVector, vector) });
						}
					}
					scored.sort((a, b) => b.score - a.score);
					semanticRanking = scored.slice(0, MAX_FUSION_POOL).map((entry) => entry.chunkId);
				}
			}
			const semanticRankById = new Map(semanticRanking.map((chunkId, i) => [chunkId, i + 1]));

			const fused = rrfFuse([bm25Ranking.map((hit) => hit.docId), semanticRanking]);
			const ranked = [...fused.entries()].sort((a, b) => b[1] - a[1]).slice(0, Math.max(0, limit));

			const matches: HistorySearchMatch[] = ranked.map(([chunkId, score]) => {
				const chunk = chunksById.get(chunkId);
				if (!chunk) {
					throw new Error(`missing chunk ${chunkId}`);
				}
				const snippet = buildSnippet(chunk.text, queryTokens);
				const bm25Rank = bm25RankById.get(chunkId);
				const semanticRank = semanticRankById.get(chunkId);
				return {
					sessionId: chunk.sessionId,
					sessionPath: chunk.sessionPath,
					...(chunk.sessionName !== undefined ? { sessionName: chunk.sessionName } : {}),
					...(chunk.entryId !== undefined ? { entryId: chunk.entryId } : {}),
					role: chunk.role,
					...(chunk.timestamp !== undefined ? { timestamp: chunk.timestamp } : {}),
					snippet: snippet.text,
					truncated: snippet.truncated,
					score,
					...(bm25Rank !== undefined ? { bm25Rank } : {}),
					...(semanticRank !== undefined ? { semanticRank } : {}),
				};
			});

			return {
				query,
				limit,
				matches,
				indexedSessions: chunkIdsBySession.size,
				indexedChunks: chunksById.size,
				semanticAvailable,
			};
		},
		get indexedSessions(): number {
			return chunkIdsBySession.size;
		},
		get indexedChunks(): number {
			return chunksById.size;
		},
	};
}

function cosine(a: Float32Array, b: Float32Array): number {
	let dot = 0;
	let normA = 0;
	let normB = 0;
	const length = Math.min(a.length, b.length);
	for (let i = 0; i < length; i++) {
		dot += a[i] * b[i];
		normA += a[i] * a[i];
		normB += b[i] * b[i];
	}
	if (normA === 0 || normB === 0) {
		return 0;
	}
	return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

function buildSnippet(text: string, queryTokens: string[]): { text: string; truncated: boolean } {
	if (text.length <= MAX_SNIPPET_CHARS) {
		return { text, truncated: false };
	}
	const lower = text.toLowerCase();
	let best = -1;
	for (const token of queryTokens) {
		const index = lower.indexOf(token);
		if (index !== -1 && (best === -1 || index < best)) {
			best = index;
		}
	}
	if (best === -1) {
		best = 0;
	}
	let start = Math.max(0, best - MAX_SNIPPET_CHARS / 2);
	const end = Math.min(text.length, start + MAX_SNIPPET_CHARS);
	start = Math.max(0, end - MAX_SNIPPET_CHARS);
	return { text: text.slice(start, end), truncated: start > 0 || end < text.length };
}

/**
 * One chunk per message; texts longer than ~2000 chars are split at whitespace
 * boundaries. Message text extraction mirrors src/core/agent-observe.ts.
 */
export function chunksFromMessages(
	messages: readonly AgentMessage[],
	sessionId: string,
	sessionPath: string,
	sessionName?: string,
): HistorySearchChunk[] {
	const chunks: HistorySearchChunk[] = [];
	messages.forEach((message, index) => {
		const text = messageText(message);
		if (text.trim().length === 0) {
			return;
		}
		splitText(text, MAX_CHUNK_CHARS).forEach((piece, chunkIndex) => {
			chunks.push({
				chunkId: `${sessionId}:${index}:${chunkIndex}`,
				sessionId,
				sessionPath,
				...(sessionName !== undefined ? { sessionName } : {}),
				role: message.role,
				timestamp: message.timestamp,
				text: piece,
			});
		});
	});
	return chunks;
}

function splitText(text: string, maxChars: number): string[] {
	if (text.length <= maxChars) {
		return [text];
	}
	const pieces: string[] = [];
	let start = 0;
	while (start < text.length) {
		let end = Math.min(start + maxChars, text.length);
		if (end < text.length) {
			const window = text.slice(start, end);
			let cut = -1;
			for (let i = window.length - 1; i > 0; i--) {
				if (/\s/.test(window[i])) {
					cut = i;
					break;
				}
			}
			if (cut > 0) {
				end = start + cut;
			}
		}
		const piece = text.slice(start, end).trim();
		if (piece.length > 0) {
			pieces.push(piece);
		}
		start = end;
		while (start < text.length && /\s/.test(text[start])) {
			start++;
		}
	}
	return pieces.length > 0 ? pieces : [text];
}

function messageText(message: AgentMessage): string {
	switch (message.role) {
		case "user":
		case "assistant":
			return contentText(message.content);
		case "toolResult":
			return contentText(message.content);
		case "bashExecution":
			return [message.command, message.output].filter(Boolean).join("\n");
		case "custom":
			return typeof message.content === "string" ? message.content : contentText(message.content);
		case "branchSummary":
			return message.summary;
		case "compactionSummary":
			return message.summary;
		default: {
			const exhaustive: never = message;
			return JSON.stringify(exhaustive);
		}
	}
}

function contentText(content: unknown): string {
	if (typeof content === "string") {
		return content;
	}
	if (!Array.isArray(content)) {
		return "";
	}
	return content
		.map((block) => {
			if (!block || typeof block !== "object" || !("type" in block)) {
				return "";
			}
			if (block.type === "text" && "text" in block && typeof block.text === "string") {
				return block.text;
			}
			if (block.type === "thinking" && "thinking" in block && typeof block.thinking === "string") {
				return block.thinking;
			}
			if (block.type === "image") {
				return "[image]";
			}
			if (block.type === "toolCall" && "name" in block && typeof block.name === "string") {
				return `[tool_call:${block.name}]`;
			}
			return "";
		})
		.filter(Boolean)
		.join("\n");
}
