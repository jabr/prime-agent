export const RRF_DEFAULT_K = 60;

/**
 * Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank),
 * with 1-based ranks.
 */
export function rrfFuse(rankings: readonly (readonly string[])[], k = RRF_DEFAULT_K): Map<string, number> {
	const scores = new Map<string, number>();
	for (const ranking of rankings) {
		for (let i = 0; i < ranking.length; i++) {
			const docId = ranking[i];
			scores.set(docId, (scores.get(docId) ?? 0) + 1 / (k + i + 1));
		}
	}
	return scores;
}
