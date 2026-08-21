import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { ActiveSessionState, DaemonSocketClient } from "../src/modes/daemon/active-session-state.js";
import { AgentDaemon } from "../src/modes/daemon/daemon-mode.js";
import type { DaemonCommand } from "../src/modes/daemon/daemon-protocol.js";

function makeClient(id: string): DaemonSocketClient {
	return {
		id,
		socket: { destroyed: true } as DaemonSocketClient["socket"],
		attachedActiveSessionIds: new Set(),
		detachInput: () => {},
		supportsExtensionUi: false,
		capabilities: new Set(["attach_snapshot", "event_sequence"]),
	};
}

function makeResidentState(
	activeSessionId: string,
	sessionId: string,
	messages: Array<{ role: "user" | "assistant"; content: string; timestamp: number }>,
): ActiveSessionState {
	return {
		activeSessionId,
		clients: new Set(),
		pendingAttaches: 0,
		lastEventSequence: 0,
		runtime: {
			metadata: { kind: "top-level", createdAt: 1 },
			session: {
				sessionId,
				sessionFile: `/tmp/${sessionId}.jsonl`,
				rlmDepth: 0,
				messages,
			},
		},
	} as unknown as ActiveSessionState;
}

function makeUnreachableChildState(activeSessionId: string, sessionId: string): ActiveSessionState {
	return {
		activeSessionId,
		clients: new Set(),
		pendingAttaches: 0,
		lastEventSequence: 0,
		runtime: {
			metadata: { kind: "subagent", createdAt: 1 },
			session: {
				sessionId,
				sessionFile: `/tmp/${sessionId}.jsonl`,
				rlmDepth: 1,
				parentSessionFile: "/tmp/unrelated-parent.jsonl",
				messages: [{ role: "user", content: "secret unreachable notes", timestamp: 1 }],
			},
		},
	} as unknown as ActiveSessionState;
}

function writeSavedSession(sessionsDir: string, sessionId: string, text: string): void {
	const header = { type: "session", id: sessionId, timestamp: "2026-01-01T00:00:00.000Z", cwd: "/tmp" };
	const entry = {
		type: "message",
		id: `${sessionId}-e1`,
		parentId: null,
		timestamp: "2026-01-01T00:00:01.000Z",
		message: { role: "user", content: text, timestamp: 1 },
	};
	writeFileSync(join(sessionsDir, `${sessionId}.jsonl`), `${JSON.stringify(header)}\n${JSON.stringify(entry)}\n`);
}

interface HistorySearchInternals {
	sessions: Map<string, ActiveSessionState>;
	historySearchIndexPromise?: Promise<unknown>;
	handleCommand(client: DaemonSocketClient, command: DaemonCommand): Promise<unknown>;
}

function createDaemon(sessionDir: string, agentDir: string): AgentDaemon {
	return new AgentDaemon("/tmp/unused-history-search.sock", {
		defaultSessionConfig: { agentDir, cwd: agentDir, sessionDir },
		createRuntime: async () => {
			throw new Error("unexpected runtime creation");
		},
	});
}

describe("daemon search_history handling", () => {
	it("searches family-reachable resident sessions and saved session files", async () => {
		const tempDir = mkdtempSync(join(tmpdir(), "history-search-"));
		const sessionsDir = join(tempDir, "sessions");
		mkdirSync(sessionsDir, { recursive: true });
		writeSavedSession(sessionsDir, "savedsess", "quantum flux capacitor maintenance notes");
		try {
			const daemon = createDaemon(sessionsDir, tempDir);
			const internals = daemon as unknown as HistorySearchInternals;
			const source = makeResidentState("source", "session-source", [
				{ role: "user", content: "please review the tea ceremony photos", timestamp: 1 },
			]);
			const target = makeResidentState("target", "session-target", [
				{ role: "assistant", content: "the quantum flux capacitor needs recalibration", timestamp: 2 },
			]);
			internals.sessions.set(source.activeSessionId, source);
			internals.sessions.set(target.activeSessionId, target);

			const response = (await internals.handleCommand(makeClient("client-1"), {
				type: "search_history",
				activeSessionId: source.activeSessionId,
				query: "quantum flux",
				limit: 10,
			})) as { data?: { matches: Array<{ sessionId: string; snippet: string }>; indexedSessions: number } };

			const sessionIds = response.data?.matches.map((match) => match.sessionId).sort();
			expect(sessionIds).toEqual(["savedsess", "session-target"]);
			expect(response.data?.indexedSessions).toBe(3);
			expect(response.data?.matches[0]?.snippet).toContain("quantum flux");
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("restricts scope self to the requesting session", async () => {
		const tempDir = mkdtempSync(join(tmpdir(), "history-search-"));
		try {
			const daemon = createDaemon(join(tempDir, "sessions"), tempDir);
			const internals = daemon as unknown as HistorySearchInternals;
			const source = makeResidentState("source", "session-source", [
				{ role: "user", content: "quantum flux overview", timestamp: 1 },
			]);
			const target = makeResidentState("target", "session-target", [
				{ role: "assistant", content: "quantum flux deep dive", timestamp: 2 },
			]);
			internals.sessions.set(source.activeSessionId, source);
			internals.sessions.set(target.activeSessionId, target);

			const response = (await internals.handleCommand(makeClient("client-1"), {
				type: "search_history",
				activeSessionId: source.activeSessionId,
				query: "quantum flux",
				scope: "self",
			})) as { data?: { matches: Array<{ sessionId: string }> } };

			expect(response.data?.matches.map((match) => match.sessionId)).toEqual(["session-source"]);
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});

	it("resolves explicit targets with family reach and names unknown or unreachable targets", async () => {
		const tempDir = mkdtempSync(join(tmpdir(), "history-search-"));
		try {
			const daemon = createDaemon(join(tempDir, "sessions"), tempDir);
			const internals = daemon as unknown as HistorySearchInternals;
			const source = makeResidentState("source", "session-source", [
				{ role: "user", content: "unrelated source chatter", timestamp: 1 },
			]);
			const target = makeResidentState("target", "session-target", [
				{ role: "assistant", content: "quantum flux targeting notes", timestamp: 2 },
			]);
			const child = makeUnreachableChildState("child", "session-child");
			internals.sessions.set(source.activeSessionId, source);
			internals.sessions.set(target.activeSessionId, target);
			internals.sessions.set(child.activeSessionId, child);

			const targeted = (await internals.handleCommand(makeClient("client-1"), {
				type: "search_history",
				activeSessionId: source.activeSessionId,
				query: "quantum flux",
				scope: "self",
				targets: ["session-target"],
			})) as { data?: { matches: Array<{ sessionId: string }> } };
			expect(targeted.data?.matches.map((match) => match.sessionId)).toEqual(["session-target"]);

			await expect(
				internals.handleCommand(makeClient("client-1"), {
					type: "search_history",
					activeSessionId: source.activeSessionId,
					query: "anything",
					targets: ["no-such-agent"],
				}),
			).rejects.toThrow('History search target "no-such-agent" is unknown');

			await expect(
				internals.handleCommand(makeClient("client-1"), {
					type: "search_history",
					activeSessionId: source.activeSessionId,
					query: "secret unreachable",
					targets: ["session-child"],
				}),
			).rejects.toThrow('History search target "session-child" is not reachable');
		} finally {
			rmSync(tempDir, { recursive: true, force: true });
		}
	});
});
