---
name: history-search
description: Read-only search over agent conversation history (BM25 + semantic fusion). Use to find prior context in your own session or across your agent family without reading raw transcript files.
---

# History Search

Search past conversation history through the local daemon. Results come from an
RRF fusion of BM25 keyword ranking and static-embedding semantic ranking; when
embeddings are unavailable the daemon degrades to BM25-only. This skill is
read-only: it never mutates sessions, messages, or family state.

Call directly from the kernel:

```python
results = await history_search.search("retry backoff decision", limit=5)
for match in results["matches"]:
    print(match["sessionId"], match["role"], match["snippet"])
```

## API

- `await history_search.search(query, limit=10, scope="family", targets=None)`
  returns a result dict with `query`, `limit`, `matches`, `indexedSessions`,
  `indexedChunks`, and `semanticAvailable`. Each match includes `sessionId`,
  `sessionPath`, optional `sessionName`, optional `entryId`, `role`,
  optional `timestamp`, a bounded `snippet` (max 400 chars), `truncated`,
  `score`, and optional `bm25Rank` / `semanticRank`.
- `query` is required text.
- `limit` must be 1-50 (default 10).
- `scope` is `"family"` (default) or `"self"`.
- `targets` is an optional list of specific sessions to search, overriding
  scope. Each target is an active-session id, session id/name, or unambiguous
  suffix; every target must be family-reachable or the host rejects it.

## Scopes

- `"self"` searches only the current session's transcript.
- `"family"` also searches sessions reachable from this one: parent, siblings,
  and direct children hosted by the same worker. Reach follows the same rules
  as messaging and observation; targets outside the nuclear family are never
  returned. Deeper descendants are only visible relayed through the
  intermediate child.

## Safety

- This skill is read-only and exposes no mutation commands.
- Snippets are bounded; use `agent_observe` for bounded live-session reads.
- Prefer `history_search` over re-reading large `.jsonl` transcripts when you
  need to locate prior decisions, errors, or context.
