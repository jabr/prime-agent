/**
 * Okapi BM25 over a simple inverted index with incremental add/remove.
 */
export const BM25_K1 = 1.5;
export const BM25_B = 0.75;

export interface Bm25SearchHit {
	docId: string;
	score: number;
}

/** Lowercase and split on non-alphanumeric runs. */
export function tokenize(text: string): string[] {
	return text
		.toLowerCase()
		.split(/[^a-z0-9]+/)
		.filter((token) => token.length > 0);
}

export class Bm25Index {
	private readonly postings = new Map<string, Map<string, number>>();
	private readonly docTerms = new Map<string, Map<string, number>>();
	private readonly docLengths = new Map<string, number>();
	private totalLength = 0;

	get docCount(): number {
		return this.docLengths.size;
	}

	hasDocument(docId: string): boolean {
		return this.docLengths.has(docId);
	}

	addDocument(docId: string, tokens: string[]): void {
		this.removeDocument(docId);
		if (tokens.length === 0) {
			this.docLengths.set(docId, 0);
			return;
		}
		const terms = new Map<string, number>();
		for (const token of tokens) {
			terms.set(token, (terms.get(token) ?? 0) + 1);
		}
		for (const [term, tf] of terms) {
			let posting = this.postings.get(term);
			if (!posting) {
				posting = new Map<string, number>();
				this.postings.set(term, posting);
			}
			posting.set(docId, tf);
		}
		this.docTerms.set(docId, terms);
		this.docLengths.set(docId, tokens.length);
		this.totalLength += tokens.length;
	}

	removeDocument(docId: string): void {
		const terms = this.docTerms.get(docId);
		if (terms) {
			for (const term of terms.keys()) {
				const posting = this.postings.get(term);
				if (!posting) {
					continue;
				}
				posting.delete(docId);
				if (posting.size === 0) {
					this.postings.delete(term);
				}
			}
			this.docTerms.delete(docId);
		}
		const length = this.docLengths.get(docId);
		if (length !== undefined) {
			this.totalLength -= length;
			this.docLengths.delete(docId);
		}
	}

	search(tokens: string[], limit: number, allowed?: ReadonlySet<string>): Bm25SearchHit[] {
		if (tokens.length === 0 || this.docCount === 0 || limit <= 0) {
			return [];
		}
		const avgDocLength = this.totalLength / this.docCount;
		const scores = new Map<string, number>();
		for (const token of tokens) {
			const posting = this.postings.get(token);
			if (!posting) {
				continue;
			}
			const idf = Math.log(1 + (this.docCount - posting.size + 0.5) / (posting.size + 0.5));
			for (const [docId, tf] of posting) {
				if (allowed && !allowed.has(docId)) {
					continue;
				}
				const docLength = this.docLengths.get(docId) ?? 0;
				const norm = 1 - BM25_B + BM25_B * (docLength / avgDocLength);
				const weight = (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * norm);
				scores.set(docId, (scores.get(docId) ?? 0) + idf * weight);
			}
		}
		return [...scores.entries()]
			.map(([docId, score]) => ({ docId, score }))
			.sort((a, b) => b.score - a.score)
			.slice(0, limit);
	}
}
