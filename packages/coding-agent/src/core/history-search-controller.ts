import type { HistorySearchResult } from "./history-search/index.js";

/**
 * Host-side controller for the bundled history-search Python skill and the
 * extension API. Resolves the requesting session and enforces family reach
 * before querying the daemon-owned HistorySearchIndex.
 */
export interface HistorySearchController {
	search(input: {
		query: string;
		limit?: number;
		scope?: "self" | "family";
		/** Explicit agent/session selectors; when present, overrides scope. */
		targets?: string[];
	}): Promise<HistorySearchResult>;
}
