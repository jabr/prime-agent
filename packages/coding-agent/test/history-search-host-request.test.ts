import { describe, expect, it } from "vitest";
import { normalizeHistorySearchParams } from "../src/core/agent-session.js";

describe("history search host request params", () => {
	it("applies defaults", () => {
		expect(normalizeHistorySearchParams({ query: "retry logic" })).toEqual({
			query: "retry logic",
			limit: 10,
			scope: "family",
		});
	});

	it("accepts explicit values", () => {
		expect(normalizeHistorySearchParams({ query: "a", limit: 50, scope: "self" })).toEqual({
			query: "a",
			limit: 50,
			scope: "self",
		});
		expect(normalizeHistorySearchParams({ query: "a", limit: 1, scope: "family" })).toEqual({
			query: "a",
			limit: 1,
			scope: "family",
		});
	});

	it("rejects a missing or non-string query", () => {
		expect(() => normalizeHistorySearchParams({})).toThrow("query must be a string");
		expect(() => normalizeHistorySearchParams({ query: 42 })).toThrow("query must be a string");
	});

	it("validates the limit bounds", () => {
		expect(() => normalizeHistorySearchParams({ query: "a", limit: 0 })).toThrow("between 1 and 50");
		expect(() => normalizeHistorySearchParams({ query: "a", limit: 51 })).toThrow("between 1 and 50");
		expect(() => normalizeHistorySearchParams({ query: "a", limit: 1.5 })).toThrow("must be an integer");
	});

	it("passes through non-empty targets and treats an empty array as unset", () => {
		expect(normalizeHistorySearchParams({ query: "a", targets: ["beta", "session-x"] })).toEqual({
			query: "a",
			limit: 10,
			scope: "family",
			targets: ["beta", "session-x"],
		});
		expect(normalizeHistorySearchParams({ query: "a", targets: [] })).toEqual({
			query: "a",
			limit: 10,
			scope: "family",
		});
	});

	it("rejects malformed targets", () => {
		expect(() => normalizeHistorySearchParams({ query: "a", targets: "beta" })).toThrow(
			"targets must be an array of strings",
		);
		expect(() => normalizeHistorySearchParams({ query: "a", targets: ["beta", ""] })).toThrow(
			"targets must be non-empty strings",
		);
		expect(() => normalizeHistorySearchParams({ query: "a", targets: [42] })).toThrow(
			"targets must be non-empty strings",
		);
	});

	it("validates the scope value", () => {
		expect(() => normalizeHistorySearchParams({ query: "a", scope: "world" })).toThrow(
			'scope must be "self" or "family"',
		);
	});
});
