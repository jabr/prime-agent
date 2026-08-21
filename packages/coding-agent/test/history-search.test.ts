import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { mkdtemp, writeFile } from "fs/promises";
import { tmpdir } from "os";
import { join } from "path";
import { describe, expect, it } from "vitest";
import {
	Bm25Index,
	chunksFromMessages,
	convertSafetensorsToFp16,
	createEmbeddingTable,
	createHistorySearchIndex,
	decodeFp16,
	encodeFp16,
	f16BitsToFloat,
	float32ToF16Bits,
	type HistorySearchChunk,
	loadEmbeddingTable,
	rrfFuse,
	tokenize,
	tokenizeWithVocab,
} from "../src/core/history-search/index.js";

function chunk(sessionId: string, index: number, text: string, role = "user"): HistorySearchChunk {
	return {
		chunkId: `${sessionId}:${index}:0`,
		sessionId,
		sessionPath: `/tmp/sessions/${sessionId}.jsonl`,
		role,
		timestamp: 1000 + index,
		text,
	};
}

describe("bm25", () => {
	it("ranks documents matching query terms above non-matching ones", () => {
		const bm25 = new Bm25Index();
		bm25.addDocument("a", tokenize("the quick brown fox jumps over the lazy dog"));
		bm25.addDocument("b", tokenize("the lazy dog sleeps all day long in the sun"));
		bm25.addDocument("c", tokenize("something entirely different about rockets"));

		const hits = bm25.search(tokenize("quick fox"), 10);
		expect(hits[0]?.docId).toBe("a");
		expect(hits.map((hit) => hit.docId)).not.toContain("c");
	});

	it("prefers higher term frequency and shorter documents", () => {
		const bm25 = new Bm25Index();
		bm25.addDocument("dense", tokenize("rust rust rust rust plus a little filler"));
		bm25.addDocument(
			"sparse",
			tokenize(
				"rust and then many many other unrelated words follow here to make this document much longer than the dense one",
			),
		);
		const hits = bm25.search(tokenize("rust"), 2);
		expect(hits[0]?.docId).toBe("dense");
	});

	it("supports incremental add and remove per document", () => {
		const bm25 = new Bm25Index();
		bm25.addDocument("a", tokenize("alpha beta"));
		bm25.addDocument("b", tokenize("alpha gamma"));
		expect(bm25.docCount).toBe(2);
		bm25.removeDocument("a");
		expect(bm25.docCount).toBe(1);
		const hits = bm25.search(tokenize("beta"), 10);
		expect(hits).toEqual([]);
		const alphaHits = bm25.search(tokenize("alpha"), 10);
		expect(alphaHits.map((hit) => hit.docId)).toEqual(["b"]);
	});
});

describe("rrf fusion", () => {
	it("computes score(d) = sum of 1/(k+rank)", () => {
		const scores = rrfFuse(
			[
				["a", "b"],
				["b", "c"],
			],
			60,
		);
		const k = 60;
		expect(scores.get("a")).toBeCloseTo(1 / (k + 1), 12);
		expect(scores.get("b")).toBeCloseTo(1 / (k + 2) + 1 / (k + 1), 12);
		expect(scores.get("c")).toBeCloseTo(1 / (k + 2), 12);
	});

	it("favors documents appearing high in multiple rankings", () => {
		const scores = rrfFuse(
			[
				["a", "b", "c"],
				["b", "a", "c"],
			],
			60,
		);
		const ordered = [...scores.entries()].sort((x, y) => y[1] - x[1]).map(([id]) => id);
		expect(ordered).toEqual(["a", "b", "c"]);
	});

	it("defaults k to 60", () => {
		const scores = rrfFuse([["x"]]);
		expect(scores.get("x")).toBeCloseTo(1 / 61, 12);
	});
});

describe("fp16 conversion", () => {
	it("round-trips values within half precision", () => {
		const values = [0, -0, 1, -1, 0.5, 2.5, -3.75, 0.1, 100.25, 65504, 1e-4, 1234.5];
		for (const value of values) {
			const bits = float32ToF16Bits(value);
			const decoded = f16BitsToFloat(bits);
			if (value === 0) {
				expect(Math.abs(decoded)).toBe(0);
				continue;
			}
			const relativeError = Math.abs(decoded - value) / Math.abs(value);
			expect(relativeError).toBeLessThan(0.001);
		}
	});

	it("encodes overflow to infinity and preserves sign", () => {
		expect(f16BitsToFloat(float32ToF16Bits(1e6))).toBe(Infinity);
		expect(f16BitsToFloat(float32ToF16Bits(-1e6))).toBe(-Infinity);
		expect(f16BitsToFloat(float32ToF16Bits(-2.5))).toBeCloseTo(-2.5, 5);
	});

	it("encodeFp16/decodeFp16 round-trip arrays", () => {
		const values = new Float32Array([1.5, -0.125, 42.75, 0.001]);
		const decoded = decodeFp16(encodeFp16(values));
		expect(decoded.length).toBe(values.length);
		for (let i = 0; i < values.length; i++) {
			expect(Math.abs(decoded[i] - values[i])).toBeLessThan(0.002 * Math.max(1, Math.abs(values[i])));
		}
	});
});

describe("safetensors conversion", () => {
	function buildSafetensors(rows: number[][]): Uint8Array {
		const vocabSize = rows.length;
		const dim = rows[0].length;
		const floats = new Float32Array(rows.flat());
		const header = JSON.stringify({
			embeddings: { dtype: "F32", shape: [vocabSize, dim], data_offsets: [0, floats.byteLength] },
		});
		const headerBytes = new TextEncoder().encode(header);
		const buffer = new Uint8Array(8 + headerBytes.length + floats.byteLength);
		const view = new DataView(buffer.buffer);
		view.setBigUint64(0, BigInt(headerBytes.length), true);
		buffer.set(headerBytes, 8);
		buffer.set(new Uint8Array(floats.buffer), 8 + headerBytes.length);
		return buffer;
	}

	it("converts an F32 embeddings tensor to fp16", () => {
		const data = buildSafetensors([
			[1, -2],
			[0.5, 4],
		]);
		const converted = convertSafetensorsToFp16(data);
		expect(converted.vocabSize).toBe(2);
		expect(converted.dim).toBe(2);
		const decoded = decodeFp16(converted.fp16);
		expect(decoded[0]).toBeCloseTo(1, 5);
		expect(decoded[1]).toBeCloseTo(-2, 5);
		expect(decoded[2]).toBeCloseTo(0.5, 5);
		expect(decoded[3]).toBeCloseTo(4, 5);
	});

	it("rejects buffers without an embeddings tensor", () => {
		const header = JSON.stringify({ other: { dtype: "F32", shape: [1, 1], data_offsets: [0, 4] } });
		const headerBytes = new TextEncoder().encode(header);
		const buffer = new Uint8Array(8 + headerBytes.length + 4);
		const view = new DataView(buffer.buffer);
		view.setBigUint64(0, BigInt(headerBytes.length), true);
		buffer.set(headerBytes, 8);
		expect(() => convertSafetensorsToFp16(buffer)).toThrow(/embeddings/);
	});
});

describe("embedding table tokenizer and embedder", () => {
	function syntheticTable() {
		const vocab = ["the", "Ġcat", "Ġdog", "cat", "dog", "runs"];
		const rows = new Float32Array([
			// the
			...normalize([1, 1]),
			// " cat"
			...normalize([1, 0]),
			// " dog"
			...normalize([0, 1]),
			// cat
			...normalize([1, 0]),
			// dog
			...normalize([0, 1]),
			// runs
			...normalize([0.7, 0.7]),
		]);
		return createEmbeddingTable(vocab, rows, 2);
	}

	it("greedy longest-match tokenization handles space markers", () => {
		const tokens = tokenizeWithVocab("The cat runs", syntheticTable().vocab);
		expect(tokens).toEqual(["the", " cat", "runs"]);
	});

	it("prefers the longest vocab match at each position", () => {
		const table = createEmbeddingTable(["ab", "abc", "abcd"], new Float32Array(9), 3);
		expect(tokenizeWithVocab("abcd", table.vocab)).toEqual(["abcd"]);
	});

	it("mean-pools matched vectors and L2-normalizes", () => {
		const table = syntheticTable();
		const catVector = table.embed("cat");
		expect(catVector).toBeDefined();
		expect(catVector?.[0]).toBeCloseTo(1, 5);
		expect(catVector?.[1]).toBeCloseTo(0, 5);

		const mixed = table.embed("cat dog");
		expect(mixed).toBeDefined();
		expect(mixed?.[0]).toBeCloseTo(mixed?.[1] ?? 0, 5);
		let norm = 0;
		for (const value of mixed ?? []) {
			norm += value * value;
		}
		expect(Math.sqrt(norm)).toBeCloseTo(1, 5);
	});

	it("returns undefined when no token matches", () => {
		const table = syntheticTable();
		expect(table.embed("zzz qqq")).toBeUndefined();
		expect(table.vectorFor("missing")).toBeUndefined();
	});
});

describe("loadEmbeddingTable cache path", () => {
	it("loads a table from a pre-populated fp16 cache without network access", async () => {
		const cacheDir = await mkdtemp(join(tmpdir(), "history-search-test-"));
		const vocab = ["hello", "Ġworld"];
		const row0 = [...normalize([3, 4]), ...new Array(254).fill(0)];
		const row1 = [...normalize([-1, 0]), ...new Array(254).fill(0)];
		const halves = encodeFp16(new Float32Array([...row0, ...row1]));
		const bin = new Uint8Array(halves.byteLength);
		const binView = new DataView(bin.buffer);
		for (let i = 0; i < halves.length; i++) {
			binView.setUint16(i * 2, halves[i], true);
		}
		await writeFile(join(cacheDir, "potion-base-8M.f16.bin"), bin);
		await writeFile(join(cacheDir, "potion-base-8M.vocab.json"), JSON.stringify(vocab));

		const table = await loadEmbeddingTable(cacheDir);
		expect(table).toBeDefined();
		expect(table?.dim).toBe(256);
		const vector = table?.embed("hello world");
		expect(vector).toBeDefined();
		expect(vector?.length).toBe(256);
	}, 10_000);

	it("returns undefined for an empty cache dir when the download fails", async () => {
		const cacheDir = await mkdtemp(join(tmpdir(), "history-search-test-"));
		const originalFetch = globalThis.fetch;
		globalThis.fetch = async () => {
			throw new Error("offline");
		};
		try {
			const table = await loadEmbeddingTable(cacheDir);
			expect(table).toBeUndefined();
		} finally {
			globalThis.fetch = originalFetch;
		}
	});
});

describe("chunksFromMessages", () => {
	it("creates one chunk per message with contract-shaped ids", () => {
		const messages: AgentMessage[] = [
			{ role: "user", content: "hello there", timestamp: 1 },
			{
				role: "assistant",
				content: [{ type: "text", text: "greetings" }],
				api: "openai-completions",
				provider: "test",
				model: "m",
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, total: 0, cacheRead: 0, cacheWrite: 0 },
				},
				stopReason: "stop",
				timestamp: 2,
			},
		];
		const chunks = chunksFromMessages(messages, "sess1", "/tmp/sess1.jsonl", "My Session");
		expect(chunks).toHaveLength(2);
		expect(chunks[0]).toMatchObject({
			chunkId: "sess1:0:0",
			sessionId: "sess1",
			sessionPath: "/tmp/sess1.jsonl",
			sessionName: "My Session",
			role: "user",
			timestamp: 1,
			text: "hello there",
		});
		expect(chunks[1]?.role).toBe("assistant");
		expect(chunks[1]?.text).toBe("greetings");
	});

	it("extracts bashExecution, custom, and summary message text locally", () => {
		const messages: AgentMessage[] = [
			{
				role: "bashExecution",
				command: "ls",
				output: "file.txt",
				exitCode: 0,
				cancelled: false,
				truncated: false,
				timestamp: 1,
			},
			{ role: "custom", customType: "note", content: "sticky note", display: true, timestamp: 2 },
			{ role: "branchSummary", summary: "branched here", fromId: "a", timestamp: 3 },
		];
		const chunks = chunksFromMessages(messages, "s", "/tmp/s.jsonl");
		expect(chunks.map((chunk) => chunk.text)).toEqual(["ls\nfile.txt", "sticky note", "branched here"]);
		expect(chunks.map((chunk) => chunk.role)).toEqual(["bashExecution", "custom", "branchSummary"]);
	});

	it("maps image content to a placeholder and skips empty messages", () => {
		const messages: AgentMessage[] = [
			{
				role: "user",
				content: [{ type: "image", mimeType: "image/png", data: "x" }],
				timestamp: 1,
			},
			{ role: "user", content: [], timestamp: 2 },
		];
		const chunks = chunksFromMessages(messages, "s", "/tmp/s.jsonl");
		expect(chunks).toHaveLength(1);
		expect(chunks[0]?.text).toBe("[image]");
	});

	it("splits long texts at whitespace boundaries into ~2000-char chunks", () => {
		const word = "word ";
		const text = word.repeat(900).trim(); // 4500 chars
		const messages: AgentMessage[] = [{ role: "user", content: text, timestamp: 1 }];
		const chunks = chunksFromMessages(messages, "long", "/tmp/long.jsonl");
		expect(chunks.length).toBeGreaterThan(1);
		for (const piece of chunks) {
			expect(piece.text.length).toBeLessThanOrEqual(2000);
		}
		const rejoined = chunks.map((piece) => piece.text).join(" ");
		expect(rejoined.split(/\s+/).filter(Boolean)).toEqual(text.split(/\s+/));
		expect(chunks.map((piece) => piece.chunkId)).toEqual(["long:0:0", "long:0:1", "long:0:2"]);
	});
});

describe("HistorySearchIndex", () => {
	function syntheticTable() {
		const vocab = ["cat", "Ġcat", "dog", "Ġdog", "the", "feline", "canine"];
		const rows = new Float32Array([
			...normalize([1, 0]), // cat
			...normalize([1, 0]), // " cat"
			...normalize([0, 1]), // dog
			...normalize([0, 1]), // " dog"
			...normalize([0.7, 0.7]), // the
			...normalize([0.95, 0.1]), // feline, close to cat
			...normalize([0.1, 0.95]), // canine, close to dog
		]);
		return createEmbeddingTable(vocab, rows, 2);
	}

	it("searches with BM25 only when no embedding table is injected", () => {
		const index = createHistorySearchIndex();
		index.addSession("s1", [
			chunk("s1", 0, "the cat sat on the mat"),
			chunk("s1", 1, "completely unrelated notes about taxes"),
		]);
		index.addSession("s2", [chunk("s2", 0, "dogs and cats living together")]);

		const result = index.search("cat", 5);
		expect(result.semanticAvailable).toBe(false);
		expect(result.indexedSessions).toBe(2);
		expect(result.indexedChunks).toBe(3);
		expect(result.matches.length).toBeGreaterThan(0);
		expect(result.matches[0]?.sessionId).toBe("s1");
		expect(result.matches[0]?.bm25Rank).toBe(1);
		expect(result.matches[0]?.semanticRank).toBeUndefined();
		expect(result.matches[0]?.snippet).toContain("cat");
		expect(result.matches[0]?.truncated).toBe(false);
	});

	it("fuses BM25 and semantic rankings with RRF", () => {
		const index = createHistorySearchIndex({ embeddingTable: syntheticTable() });
		index.addSession("s1", [chunk("s1", 0, "the cat purrs"), chunk("s1", 1, "the dog barks")]);

		const result = index.search("cat", 5);
		expect(result.semanticAvailable).toBe(true);
		expect(result.matches[0]?.snippet).toContain("cat");
		expect(result.matches[0]?.bm25Rank).toBe(1);
		expect(result.matches[0]?.semanticRank).toBe(1);
		const expectedScore = 1 / 61 + 1 / 61;
		expect(result.matches[0]?.score).toBeCloseTo(expectedScore, 10);
	});

	it("semantic ranking rescues matches that share no lexical terms", () => {
		const index = createHistorySearchIndex({ embeddingTable: syntheticTable() });
		index.addSession("s1", [chunk("s1", 0, "feline purring softly"), chunk("s1", 1, "canine barking loudly")]);
		// No lexical overlap; semantic vectors decide ("cat" -> [1,0]).
		const result = index.search("cat", 5);
		expect(result.semanticAvailable).toBe(true);
		expect(result.matches).toHaveLength(2);
		expect(result.matches[0]?.snippet).toContain("feline");
		expect(result.matches[0]?.bm25Rank).toBeUndefined();
		expect(result.matches[0]?.semanticRank).toBe(1);
	});

	it("applies the filter before ranking", () => {
		const index = createHistorySearchIndex();
		index.addSession("s1", [chunk("s1", 0, "the cat sat"), chunk("s1", 1, "another cat ran")]);
		const result = index.search("cat", 5, (candidate) => candidate.role === "assistant");
		expect(result.matches).toHaveLength(0);
		const filtered = index.search("cat", 5, (candidate) => candidate.text.includes("ran"));
		expect(filtered.matches).toHaveLength(1);
		expect(filtered.matches[0]?.snippet).toContain("ran");
	});

	it("removeSession drops its chunks from counts and results", () => {
		const index = createHistorySearchIndex();
		index.addSession("s1", [chunk("s1", 0, "unique zebra facts")]);
		index.addSession("s2", [chunk("s2", 0, "more zebra facts")]);
		expect(index.indexedChunks).toBe(2);
		index.removeSession("s1");
		expect(index.indexedSessions).toBe(1);
		expect(index.indexedChunks).toBe(1);
		const result = index.search("zebra", 5);
		expect(result.matches.map((match) => match.sessionId)).toEqual(["s2"]);
	});

	it("addSession is idempotent per session", () => {
		const index = createHistorySearchIndex();
		index.addSession("s1", [chunk("s1", 0, "first version")]);
		index.addSession("s1", [chunk("s1", 0, "second version")]);
		expect(index.indexedChunks).toBe(1);
		const result = index.search("version", 5);
		expect(result.matches).toHaveLength(1);
		expect(result.matches[0]?.snippet).toContain("second");
	});

	it("limits returned matches", () => {
		const index = createHistorySearchIndex();
		index.addSession(
			"s1",
			Array.from({ length: 10 }, (_, i) => chunk("s1", i, `cat number ${i}`)),
		);
		const result = index.search("cat", 3);
		expect(result.limit).toBe(3);
		expect(result.matches).toHaveLength(3);
	});
});

function normalize(values: number[]): number[] {
	const norm = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
	return values.map((value) => value / norm);
}
