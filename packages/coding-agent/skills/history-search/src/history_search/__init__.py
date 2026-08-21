"""Read-only search over Prime Agent conversation history.

All indexing and ranking live in the TypeScript daemon. This module only calls
the host bridge exposed inside the Prime Agent IPython kernel.
"""

from __future__ import annotations

from typing import Any

from rlm import host_request


async def search(
    query: str,
    limit: int = 10,
    scope: str = "family",
    targets: list[str] | None = None,
) -> dict[str, Any]:
    """Search conversation history with BM25 + semantic fusion (RRF).

    Args:
        query: Search text. Required.
        limit: Maximum number of matches to return. Host validates 1-50.
        scope: "family" searches the current session plus reachable family
            sessions; "self" restricts results to this session only.
        targets: Optional list of specific sessions to search, overriding
            scope. Each target is an active-session id, session id/name, or
            unambiguous suffix; all must be family-reachable.
    """
    if not isinstance(query, str):
        raise TypeError(f"query must be str, got {type(query).__name__}")
    if not isinstance(limit, int):
        raise TypeError(f"limit must be int, got {type(limit).__name__}")
    if not isinstance(scope, str):
        raise TypeError(f"scope must be str, got {type(scope).__name__}")
    payload: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "scope": scope,
    }
    if targets is not None:
        if not isinstance(targets, list) or not all(isinstance(item, str) for item in targets):
            raise TypeError("targets must be a list of str or None")
        payload["targets"] = targets
    return await host_request("history_search.search", payload)
