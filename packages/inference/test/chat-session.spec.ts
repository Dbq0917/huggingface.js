import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChatCompletionStreamOutput } from "@huggingface/tasks";

import {
	BroadcastChannelSessionBus,
	ChatStreamSession,
	ChatStreamBusyError,
	InMemorySessionBus,
	LocalStorageChatSessionStore,
	MemoryChatSessionStore,
	MemoryStorage,
	MutexWriterLock,
	PrefixMismatchError,
	ResumableTextChannel,
	WebLocksWriterLock,
	accumulateToolCallDeltas,
	alignRestartedText,
	createInMemoryCoordination,
	parseToolCallArguments,
} from "../src/lib/chatSession/index.js";
import type {
	ChatStreamDriver,
	ChatSessionRequest,
	ChatStreamSessionOptions,
	ChatSessionCheckpoint,
	ChatStreamHandle,
} from "../src/lib/chatSession/index.js";

const immediateSleep = async (): Promise<void> => {};

function textChunk(content: string, responseId = "resp-1", choiceIndex = 0): ChatCompletionStreamOutput {
	return {
		id: responseId,
		created: 0,
		model: "test-model",
		choices: [
			{
				index: choiceIndex,
				delta: { role: "assistant", content },
			},
		],
	} as ChatCompletionStreamOutput;
}

function toolChunk(
	index: number,
	functionPatch: { name?: string; arguments?: string },
	extra: { id?: string; type?: string; finish?: string } = {},
): ChatCompletionStreamOutput {
	return {
		id: "resp-tool",
		created: 0,
		model: "test-model",
		choices: [
			{
				index: 0,
				finish_reason: extra.finish,
				delta: {
					role: "assistant",
					tool_calls: [
						{
							index,
							id: extra.id ?? `call-${index}`,
							type: extra.type ?? "function",
							function: { name: functionPatch.name, arguments: functionPatch.arguments },
						},
					],
				},
			},
		],
	} as ChatCompletionStreamOutput;
}

async function* scriptedStream(chunks: ChatCompletionStreamOutput[]): AsyncGenerator<ChatCompletionStreamOutput> {
	for (const chunk of chunks) {
		yield chunk;
	}
}

interface AttemptScript {
	chunks?: ChatCompletionStreamOutput[];
	error?: Error;
	delayMs?: number;
}

function scriptedDriver(scripts: AttemptScript[], onCall?: (attempt: number) => void): ChatStreamDriver {
	return async function* driver(_request, context) {
		onCall?.(context.attempt);
		const script = scripts[Math.min(context.attempt - 1, scripts.length - 1)];
		if (script?.delayMs) {
			await new Promise((resolve) => setTimeout(resolve, script.delayMs));
		}
		for (const chunk of script?.chunks ?? []) {
			yield chunk;
		}
		if (script?.error) {
			throw script.error;
		}
	};
}

function networkError(): Error {
	return new TypeError("fetch failed");
}

function busyError(status = 503): Error {
	const error = new Error("provider busy") as Error & {
		httpResponse: { status: number; headers: { get: (name: string) => string | null } };
	};
	error.httpResponse = { status, headers: { get: () => null } };
	return error;
}

function baseRequest(overrides: Partial<ChatSessionRequest> = {}): ChatSessionRequest {
	return {
		sessionId: "session-1",
		messageId: "turn-1",
		args: { model: "test-org/test-model", messages: [{ role: "user", content: "你好" }] },
		retry: { maxAttempts: 2, baseDelayMs: 1, maxDelayMs: 10, jitter: false },
		...overrides,
	};
}

function createSession(overrides: ChatStreamSessionOptions = {}): ChatStreamSession {
	return new ChatStreamSession({ sleep: immediateSleep, ...overrides });
}

type CollectResult = { ok: true; checkpoint: ChatSessionCheckpoint } | { ok: false; error: unknown };

interface CollectedStream {
	handle: ChatStreamHandle;
	texts: string[];
	toolUpdates: Array<{ index: number; arguments: string }>;
	statuses: string[];
	errors: unknown[];
	result: CollectResult;
}

async function collectStream(session: ChatStreamSession, request: ChatSessionRequest): Promise<CollectedStream> {
	const texts: string[] = [];
	const toolUpdates: Array<{ index: number; arguments: string }> = [];
	const statuses: string[] = [];
	const errors: unknown[] = [];
	const handle = session.stream(request, {
		onText: (text) => texts.push(text),
		onToolCall: (toolCall) => toolUpdates.push({ index: toolCall.index, arguments: toolCall.arguments }),
		onStatusChange: (status) => statuses.push(status),
		onError: (error) => errors.push(error),
	});
	const result = await handle.done.then(
		(checkpoint) => ({ ok: true as const, checkpoint }),
		(error: unknown) => ({ ok: false as const, error }),
	);
	return { handle, texts, toolUpdates, statuses, errors, result };
}

function expectSuccess(result: CollectResult): ChatSessionCheckpoint {
	expect(result.ok).toBe(true);
	if (!result.ok) {
		throw new Error("expected stream to succeed");
	}
	return result.checkpoint;
}

function expectFailure(result: CollectResult): unknown {
	expect(result.ok).toBe(false);
	if (result.ok) {
		throw new Error("expected stream to fail");
	}
	return result.error;
}

describe("PrefixAlignmentGate / ResumableTextChannel", () => {
	it("streams a fresh answer straight through without buffering", () => {
		const channel = new ResumableTextChannel("", "align");
		const pieces = ["您好", "，", "请问", "有什么可以帮您"];
		const emitted = pieces.map((piece) => channel.push(piece));
		expect(emitted.join("")).toBe(pieces.join(""));
		expect(channel.attemptText).toBe(pieces.join(""));
	});

	it("skips the replayed committed prefix on reconnect and releases only the suffix", () => {
		const committed = "您好，请问有什么可以帮您";
		const channel = new ResumableTextChannel(committed, "align", { sessionId: "s", messageId: "m" });
		// The restarted stream re-emits the half-sentence from chunk zero, char by char.
		const replayPieces = ["您", "好", "，", "请", "问", "有", "什", "么", "可", "以", "帮", "您"];
		const held = replayPieces.map((piece) => channel.push(piece));
		expect(held.join("")).toBe("");
		// Then it continues with new text.
		expect(channel.push("？我来")).toBe("？我来");
		expect(channel.push("帮您查订单")).toBe("帮您查订单");
		expect(channel.attemptText).toBe(`${committed}？我来帮您查订单`);
	});

	it("aligns a replay that arrives as one big cumulative chunk", () => {
		const committed = "前面已经显示的半句话";
		const { accepted, skippedPrefixLength } = alignRestartedText(committed, `${committed}，这是新的结尾`);
		expect(skippedPrefixLength).toBe(committed.length);
		expect(accepted).toBe("，这是新的结尾");
	});

	it("throws PrefixMismatchError at the divergence when a provider rephrases the prefix", () => {
		const committed = "您好，请问有什么可以帮您处理订单";
		const incoming = "您好，请问有什么可以帮你处理订单";
		expect(() => alignRestartedText(committed, incoming, { sessionId: "s", messageId: "m" })).toThrow(
			PrefixMismatchError,
		);
		try {
			alignRestartedText(committed, incoming);
			throw new Error("should have thrown");
		} catch (error) {
			expect(error).toBeInstanceOf(PrefixMismatchError);
			const mismatch = error as PrefixMismatchError;
			expect(mismatch.mismatchIndex).toBe(11);
			expect(mismatch.committedPrefix.endsWith("您")).toBe(true);
			expect(mismatch.incomingPrefix.endsWith("你")).toBe(true);
		}
	});

	it("passes continuation chunks through in cursor resume mode", () => {
		const channel = new ResumableTextChannel("旧的半句", "passthrough");
		expect(channel.push("新的")).toBe("新的");
		expect(channel.push("内容")).toBe("内容");
	});

	it("appends incremental JSON fragments exactly once and aligns a replayed argument prefix", () => {
		const channel = new ResumableTextChannel("", "align");
		expect(channel.push('{"orderId":')).toBe('{"orderId":');
		expect(channel.push('"A-1001"}')).toBe('"A-1001"}');
		expect(channel.attemptText).toBe('{"orderId":"A-1001"}');
		const parsed = parseToolCallArguments(channel.attemptText);
		expect(parsed.ok).toBe(true);
		if (parsed.ok) {
			expect(parsed.value).toEqual({ orderId: "A-1001" });
		}

		// A reopened stream replays the already-committed argument prefix; only
		// the continuation is released, so the JSON never grows an extra half.
		const replay = new ResumableTextChannel('{"items":[', "align", { sessionId: "s", messageId: "m" });
		expect(replay.push('{"items":[')).toBe("");
		expect(replay.push("1,2]}")).toBe("1,2]}");
		expect(replay.attemptText).toBe('{"items":[1,2]}');
		expect(parseToolCallArguments(replay.attemptText).ok).toBe(true);
	});
});

describe("tool call delta accumulation", () => {
	it("merges split argument fragments by index into valid JSON", () => {
		const calls = accumulateToolCallDeltas([
			toolChunk(0, { name: "getOrder", arguments: '{"orderId":' }, { id: "call-1" }),
			toolChunk(0, { arguments: '"A-1001"}' }),
			toolChunk(0, { arguments: "" }, { finish: "tool_calls" }),
		]);
		expect(calls).toHaveLength(1);
		expect(calls[0]?.name).toBe("getOrder");
		expect(calls[0]?.id).toBe("call-1");
		expect(calls[0]?.arguments).toBe('{"orderId":"A-1001"}');
		expect(calls[0]?.argumentsComplete).toBe(true);
		expect(calls[0]?.parsedArguments).toEqual({ orderId: "A-1001" });
	});

	it("assembles many tiny argument fragments into one valid JSON payload", () => {
		const calls = accumulateToolCallDeltas([
			toolChunk(0, { arguments: "{" }),
			toolChunk(0, { arguments: '"city"' }),
			toolChunk(0, { arguments: ":" }),
			toolChunk(0, { arguments: '"北京"' }),
			toolChunk(0, { arguments: "}" }),
		]);
		expect(calls[0]?.arguments).toBe('{"city":"北京"}');
		expect(calls[0]?.parsedArguments).toEqual({ city: "北京" });
	});

	it("keeps parallel tool calls on distinct indexes separate", () => {
		const parallelChunk = {
			id: "resp-parallel",
			created: 0,
			model: "test-model",
			choices: [
				{
					index: 0,
					delta: {
						role: "assistant",
						tool_calls: [
							{ index: 0, id: "call-1", type: "function", function: { name: "a", arguments: '{"x":1}' } },
							{ index: 1, id: "call-2", type: "function", function: { name: "b", arguments: '{"y":2}' } },
						],
					},
				},
			],
		} as ChatCompletionStreamOutput;
		const calls = accumulateToolCallDeltas([parallelChunk]);
		expect(calls.map((call) => call.index)).toEqual([0, 1]);
		expect(calls[0]?.arguments).toBe('{"x":1}');
		expect(calls[1]?.arguments).toBe('{"y":2}');
	});
});

describe("ChatStreamSession end-to-end contracts", () => {
	it("streams a fresh answer and persists a completed checkpoint", async () => {
		const store = new MemoryChatSessionStore();
		const session = createSession({ store });
		const chunks = ["您好", "，", "我是客服", "，很高兴为您服务"];
		const driver = scriptedDriver([{ chunks: chunks.map((piece) => textChunk(piece)) }]);
		const { texts, result, errors } = await collectStream(session, baseRequest({ driver }));
		expect(errors).toHaveLength(0);
		expect(result.ok).toBe(true);
		expect(texts.join("")).toBe(chunks.join(""));
		const saved = await store.load("session-1", "turn-1");
		expect(saved?.status).toBe("completed");
		expect(saved?.committedText).toBe(chunks.join(""));
		expect(saved?.textLength).toBe(chunks.join("").length);
	});

	it("resumes after a signal drop without re-emitting the shown prefix", async () => {
		const store = new MemoryChatSessionStore();
		const session = createSession({ store });
		const shownPrefix = "您好，请问有什么可以帮您";
		const fullAnswer = `${shownPrefix}？我帮您查一下订单进度。`;
		const reconnects: number[] = [];
		const driver = scriptedDriver(
			[
				{ chunks: [textChunk("您好，"), textChunk("请问有什么"), textChunk("可以帮您")], error: networkError() },
				// New stream (new response id) replays the whole answer from chunk zero.
				{
					chunks: [
						textChunk("您好，", "resp-2"),
						textChunk("请问有什么", "resp-2"),
						textChunk("可以帮您", "resp-2"),
						textChunk("？我帮您", "resp-2"),
						textChunk("查一下订单进度。", "resp-2"),
					],
				},
			],
			(attempt) => reconnects.push(attempt),
		);
		const { texts, result, handle } = await collectStream(
			session,
			baseRequest({
				driver,
				retry: { maxAttempts: 3, baseDelayMs: 1, maxDelayMs: 10, jitter: false },
			}),
		);
		expect(reconnects).toEqual([1, 2]);
		expect(result.ok).toBe(true);
		// The user-visible stream is the full answer exactly once.
		expect(texts.join("")).toBe(fullAnswer);
		expect(texts.join("")).not.toContain(`${shownPrefix}${shownPrefix}`);
		const saved = await store.load("session-1", "turn-1");
		expect(saved?.committedText).toBe(fullAnswer);
		expect(handle.checkpoint?.committedText).toBe(fullAnswer);
	});

	it("recovers progress after pull-to-refresh from the persisted checkpoint", async () => {
		const storage = new MemoryStorage();
		const store = new LocalStorageChatSessionStore(storage);
		const bus = new InMemorySessionBus();
		const lock = new MutexWriterLock();
		const first = createSession({ store, bus, lock });
		const prefix = "下拉刷新前已经显示的半句话";
		const firstDriver = scriptedDriver([
			{ chunks: [textChunk("下拉刷新前"), textChunk("已经显示的"), textChunk("半句话")], error: networkError() },
		]);
		const firstRun = await collectStream(
			first,
			baseRequest({
				driver: firstDriver,
				retry: { maxAttempts: 1, baseDelayMs: 1, maxDelayMs: 10, jitter: false },
			}),
		);
		expect(firstRun.result.ok).toBe(false);
		const restored = await first.restore("session-1", "turn-1");
		expect(restored?.committedText).toBe(prefix);
		expect(restored?.status).toBe("failed");

		// Simulate a fresh page/tab after refresh: new session objects, same durable storage.
		const reloaded = createSession({
			store,
			bus: new InMemorySessionBus(),
			lock: new MutexWriterLock(),
		});
		const resumedDriver = scriptedDriver([
			{
				chunks: [
					textChunk("下拉刷新前"),
					textChunk("已经显示的"),
					textChunk("半句话"),
					textChunk("，刷新后接着显示的新内容"),
				],
			},
		]);
		const secondRun = await collectStream(reloaded, baseRequest({ driver: resumedDriver }));
		expect(secondRun.result.ok).toBe(true);
		// After refresh the prefix is restored from the checkpoint (onCheckpoint);
		// the resumed stream only emits the genuinely new suffix.
		expect(secondRun.texts.join("")).toBe("，刷新后接着显示的新内容");
		if (secondRun.result.ok) {
			expect(secondRun.result.checkpoint.committedText).toBe(`${prefix}，刷新后接着显示的新内容`);
		}
	});

	it("aligns a provider failover prefix and continues when the new provider matches", async () => {
		const store = new MemoryChatSessionStore();
		const session = createSession({ store });
		const oldPrefix = "您好，请问有什么可以帮您";
		const driver = scriptedDriver([
			{ chunks: [textChunk("您好，请问"), textChunk("有什么可以帮您")], error: networkError() },
			// Failover to another provider: identical prefix text, different response id/model.
			{
				chunks: [
					textChunk("您好，请问", "provider-b-1", 0),
					textChunk("有什么可以帮您", "provider-b-1", 0),
					textChunk("？请说", "provider-b-1", 0),
				],
			},
		]);
		const { texts, result } = await collectStream(
			session,
			baseRequest({ driver, retry: { maxAttempts: 2, baseDelayMs: 1, jitter: false } }),
		);
		expect(result.ok).toBe(true);
		expect(texts.join("")).toBe(`${oldPrefix}？请说`);
	});

	it("stops at the breakpoint on provider prefix mismatch and never splices a fake answer", async () => {
		const store = new MemoryChatSessionStore();
		const session = createSession({ store });
		const breakpoint = "您好，请问有什么可以帮您处理订单";
		const driver = scriptedDriver([
			{ chunks: [textChunk("您好，请问有什么"), textChunk("可以帮您处理订单")], error: networkError() },
			// Different provider rephrases the opening (您 -> 你 at the divergence).
			{
				chunks: [
					textChunk("您好，请问有什么", "provider-c"),
					textChunk("可以帮你处理订单", "provider-c"),
					textChunk("，马上为您转接", "provider-c"),
				],
			},
		]);
		const { texts, errors, result, statuses } = await collectStream(
			session,
			baseRequest({ driver, retry: { maxAttempts: 2, baseDelayMs: 1, jitter: false } }),
		);
		const mismatchError = expectFailure(result);
		expect(mismatchError).toBeInstanceOf(PrefixMismatchError);
		const mismatch = mismatchError as PrefixMismatchError;
		expect(mismatch.mismatchIndex).toBe(11);
		// Only the already-shown breakpoint text was ever emitted.
		expect(texts.join("")).toBe(breakpoint);
		expect(texts.join("")).not.toContain("你");
		expect(statuses).toContain("paused");
		expect(errors.some((error) => error instanceof PrefixMismatchError)).toBe(true);
		const saved = await store.load("session-1", "turn-1");
		expect(saved?.status).toBe("paused");
		expect(saved?.committedText).toBe(breakpoint);
	});

	it("keeps tool-call JSON intact across a reconnect replay", async () => {
		const store = new MemoryChatSessionStore();
		const session = createSession({ store });
		const driver = scriptedDriver([
			{
				chunks: [toolChunk(0, { name: "createTicket", arguments: '{"items":[' }, { id: "call-ticket" })],
				error: networkError(),
			},
			{
				chunks: [
					toolChunk(0, { arguments: '{"items":[' }, { id: "call-ticket" }),
					toolChunk(0, { arguments: "1,2]}" }),
					toolChunk(0, { arguments: "" }, { finish: "tool_calls" }),
				],
			},
		]);
		const { result, toolUpdates } = await collectStream(
			session,
			baseRequest({ driver, retry: { maxAttempts: 2, baseDelayMs: 1, jitter: false } }),
		);
		const checkpoint = expectSuccess(result);
		expect(checkpoint.toolCalls).toHaveLength(1);
		const toolCall = checkpoint.toolCalls[0];
		expect(toolCall?.name).toBe("createTicket");
		expect(toolCall?.arguments).toBe('{"items":[1,2]}');
		expect(toolCall?.parsedArguments).toEqual({ items: [1, 2] });
		// The final accumulated arguments are the single valid JSON payload;
		// intermediate updates are partial fragments and need not parse yet.
		expect(toolUpdates.length).toBeGreaterThan(0);
		expect(parseToolCallArguments(checkpoint.toolCalls[0]?.arguments ?? "").ok).toBe(true);
	});

	it("fails terminally when the provider keeps returning busy instead of spinning forever", async () => {
		const session = createSession();
		const driver = scriptedDriver([{ error: busyError(503) }]);
		const startedAt = Date.now();
		const { result, statuses, errors } = await collectStream(
			session,
			baseRequest({ driver, retry: { maxAttempts: 3, baseDelayMs: 1, maxDelayMs: 5, jitter: false } }),
		);
		expect(Date.now() - startedAt).toBeLessThan(5_000);
		const failureError = expectFailure(result);
		expect(failureError).toBeInstanceOf(ChatStreamBusyError);
		const busy = failureError as ChatStreamBusyError;
		expect(busy.attempts).toBe(3);
		expect(busy.status).toBe(503);
		expect(statuses).toContain("failed");
		expect(errors).toHaveLength(1);
	});

	it("coordinates two tabs on one session: only one writer drives, the other reads", async () => {
		const coordination = createInMemoryCoordination();
		const tabA = createSession({
			store: coordination.store,
			bus: coordination.bus,
			lock: coordination.lock,
			ownerId: "tab-A",
		});
		const tabB = createSession({
			store: coordination.store,
			bus: coordination.bus,
			lock: coordination.lock,
			ownerId: "tab-B",
		});

		let upstreamCalls = 0;
		const sharedDriver: ChatStreamDriver = async function* (_request, context) {
			upstreamCalls += 1;
			expect(context.signal).toBeDefined();
			yield* scriptedStream([textChunk("同一个"), textChunk("会话"), textChunk("只由一个"), textChunk("写者生成")]);
		};
		const request = baseRequest({ driver: sharedDriver });

		const textsA: string[] = [];
		const textsB: string[] = [];
		const handleA = tabA.stream(request, { onText: (text) => textsA.push(text) });
		const handleB = tabB.stream(request, { onText: (text) => textsB.push(text) });

		const [resultA, resultB] = await Promise.allSettled([handleA.done, handleB.done]);
		expect(resultA.status).toBe("fulfilled");
		expect(resultB.status).toBe("fulfilled");
		expect(upstreamCalls).toBe(1);
		expect(textsA.join("")).toBe("同一个会话只由一个写者生成");
		expect(textsB.join("")).toBe("同一个会话只由一个写者生成");
		expect(handleA.role).toBe("writer");
		expect(handleB.role).toBe("reader");

		const saved = await coordination.store.load("session-1", "turn-1");
		expect(saved?.status).toBe("completed");
		expect(saved?.committedText).toBe("同一个会话只由一个写者生成");

		// The lease is released after completion: the other tab can write the next turn.
		const nextRequest = baseRequest({ messageId: "turn-2", driver: sharedDriver });
		const nextRun = await collectStream(tabB, nextRequest);
		expect(nextRun.result.ok).toBe(true);
		expect(upstreamCalls).toBe(2);
		expect(handleB.role).toBe("reader");
	});

	it("lets a waiting tab acquire the lease after the writer releases it", async () => {
		const lock = new MutexWriterLock();
		const order: string[] = [];
		let releaseFirst: (() => void) | undefined;
		const firstHeld = lock.withWriteLock(
			"conv",
			async () => {
				order.push("first-start");
				await new Promise<void>((resolve) => {
					releaseFirst = resolve;
				});
				order.push("first-end");
			},
			{ ownerId: "A" },
		);
		await vi.waitFor(() => expect(lock.isHeld("conv")).toBe(true));

		const nonBlocking = await lock.withWriteLock("conv", async () => ({ ok: true }), { ownerId: "B" });
		expect(nonBlocking.acquired).toBe(false);

		const second = lock.withWriteLock(
			"conv",
			async () => {
				order.push("second-start");
				return "second-value";
			},
			{ wait: true, ownerId: "B" },
		);
		await Promise.resolve();
		await Promise.resolve();
		expect(order).toEqual(["first-start"]);

		releaseFirst?.();
		const [firstResult, secondResult] = await Promise.all([firstHeld, second]);
		expect(firstResult.acquired).toBe(true);
		expect(secondResult.acquired).toBe(true);
		if (secondResult.acquired) {
			expect(secondResult.value).toBe("second-value");
		}
		expect(order).toEqual(["first-start", "first-end", "second-start"]);
		expect(lock.isHeld("conv")).toBe(false);
	});

	it("aborts a queued lock wait and then allows a new writer", async () => {
		const lock = new MutexWriterLock();
		let releaseHolder: (() => void) | undefined;
		const holder = lock.withWriteLock(
			"conv",
			async () => {
				await new Promise<void>((resolve) => {
					releaseHolder = resolve;
				});
			},
			{ ownerId: "A" },
		);
		await vi.waitFor(() => expect(lock.isHeld("conv")).toBe(true));

		const controller = new AbortController();
		const waiting = lock.withWriteLock("conv", async () => undefined, { wait: true, signal: controller.signal });
		controller.abort();
		await expect(waiting).rejects.toThrow(/aborted/i);

		releaseHolder?.();
		await holder;
		const after = await lock.withWriteLock("conv", async () => "ok", { ownerId: "C" });
		expect(after.acquired).toBe(true);
	});
});

describe("stores and buses", () => {
	it("MemoryChatSessionStore keeps the latest turn index", async () => {
		const store = new MemoryChatSessionStore();
		const checkpoint = (messageId: string, updatedAt: number) => ({
			version: 1 as const,
			sessionId: "s",
			messageId,
			status: "streaming" as const,
			committedText: messageId,
			textLength: messageId.length,
			sequence: 1,
			toolCalls: [],
			createdAt: 0,
			updatedAt,
		});
		await store.save(checkpoint("m1", 1));
		await store.save(checkpoint("m2", 2));
		await store.save(checkpoint("m1", 3));
		const latest = await store.loadLatest("s");
		expect(latest?.messageId).toBe("m1");
		expect(latest?.updatedAt).toBe(3);
		await store.remove("s", "m2");
		expect(await store.load("s", "m2")).toBeNull();
	});

	it("LocalStorageChatSessionStore round-trips and ignores corrupt entries", async () => {
		const storage = new MemoryStorage();
		const store = new LocalStorageChatSessionStore(storage);
		await store.save({
			version: 1,
			sessionId: "s",
			messageId: "m",
			status: "completed",
			committedText: "完整内容",
			textLength: 4,
			sequence: 9,
			toolCalls: [],
			createdAt: 1,
			updatedAt: 2,
		});
		const loaded = await store.load("s", "m");
		expect(loaded?.committedText).toBe("完整内容");
		storage.setItem("hf-inference:chat-session:v1:cp:s:m", "{not-json");
		expect(await store.load("s", "m")).toBeNull();
	});

	it("InMemorySessionBus fans out to subscribers and unsubscribes", () => {
		const bus = new InMemorySessionBus();
		const received: string[] = [];
		const unsubscribe = bus.subscribe("s", (message) => received.push(message.checkpoint.messageId));
		bus.publish({ kind: "checkpoint", sessionId: "s", ownerId: "a", checkpoint: { messageId: "m1" } as never });
		unsubscribe();
		bus.publish({ kind: "checkpoint", sessionId: "s", ownerId: "a", checkpoint: { messageId: "m2" } as never });
		expect(received).toEqual(["m1"]);
	});

	it("BroadcastChannelSessionBus dispatches channel messages to session listeners", () => {
		const listeners = new Set<(event: { data: unknown }) => void>();
		const fakeChannel = {
			postMessage: vi.fn(),
			addEventListener: (_type: string, listener: (event: { data: unknown }) => void) => listeners.add(listener),
			removeEventListener: vi.fn(),
			close: vi.fn(),
		};
		const factory = vi.fn(function factory(this: unknown) {
			return fakeChannel;
		});
		const bus = new BroadcastChannelSessionBus(
			factory as unknown as ConstructorParameters<typeof BroadcastChannelSessionBus>[0],
		);
		const received: unknown[] = [];
		bus.subscribe("s", (message) => received.push(message));
		for (const listener of listeners) {
			listener({
				data: { kind: "checkpoint", sessionId: "s", ownerId: "a", checkpoint: { messageId: "m" } },
			});
		}
		expect(received).toHaveLength(1);
		expect((received[0] as { checkpoint: { messageId: string } }).checkpoint.messageId).toBe("m");
	});

	it("WebLocksWriterLock uses ifAvailable for non-blocking acquisition", async () => {
		const held = new Set<string>();
		let releaseFirst: (() => void) | undefined;
		const fakeLocks = {
			request: vi.fn(
				async (name: string, options: { ifAvailable?: boolean }, callback: (lock: unknown) => Promise<void>) => {
					const key = name.replace("hf-inference-chat-session:", "");
					if (options.ifAvailable && held.has(key)) {
						await callback(null);
						return;
					}
					held.add(key);
					try {
						await callback({});
					} finally {
						held.delete(key);
					}
				},
			),
		};
		const lock = new WebLocksWriterLock(fakeLocks as unknown as ConstructorParameters<typeof WebLocksWriterLock>[0]);
		expect(lock.isAvailable()).toBe(true);

		const first = lock.withWriteLock(
			"k",
			async () => {
				await new Promise<void>((resolve) => {
					releaseFirst = resolve;
				});
				return "first";
			},
			{ ownerId: "A" },
		);
		await vi.waitFor(() => expect(held.has("k")).toBe(true));
		// While the first callback is in flight, a non-blocking attempt loses.
		const second = await lock.withWriteLock("k", async () => "second", { ownerId: "B" });
		expect(second.acquired).toBe(false);
		releaseFirst?.();
		const firstResult = await first;
		expect(firstResult.acquired).toBe(true);
	});

	it("is exported from the package entry point", async () => {
		const entry = await import("../src/index.js");
		expect(entry.ChatStreamSession).toBeTypeOf("function");
		expect(entry.PrefixMismatchError).toBeTypeOf("function");
		expect(entry.MutexWriterLock).toBeTypeOf("function");
	});
});

describe("ChatStreamSession over the real chatCompletionStream SSE stack", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	function sseData(chunk: ChatCompletionStreamOutput): Uint8Array {
		return new TextEncoder().encode(`data: ${JSON.stringify(chunk)}\n\n`);
	}

	function doneFrame(): Uint8Array {
		return new TextEncoder().encode("data: [DONE]\n\n");
	}

	it("reconnects through the SSE parser and skips the replayed prefix end to end", async () => {
		const shownPrefix = "您好，请问有什么可以帮您";
		const fullAnswer = `${shownPrefix}？我帮您查一下。`;
		let fetchCalls = 0;
		const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
			fetchCalls += 1;
			expect(init?.method).toBe("POST");
			if (fetchCalls === 1) {
				// First stream delivers part of the answer then the connection drops mid-body.
				const stream = new ReadableStream<Uint8Array>({
					start(controller) {
						controller.enqueue(sseData(textChunk("您好，请问")));
						controller.enqueue(sseData(textChunk("有什么可以帮您")));
						controller.error(new TypeError("network connection lost"));
					},
				});
				return new Response(stream, {
					status: 200,
					headers: { "content-type": "text/event-stream" },
				});
			}
			// Reopened stream replays from chunk zero (new response id) and continues.
			const frames = [
				sseData(textChunk("您好，请问", "resp-b")),
				sseData(textChunk("有什么可以帮您", "resp-b")),
				sseData(textChunk("？我帮您查一下。", "resp-b")),
				doneFrame(),
			];
			const stream = new ReadableStream<Uint8Array>({
				start(controller) {
					for (const frame of frames) {
						controller.enqueue(frame);
					}
					controller.close();
				},
			});
			return new Response(stream, {
				status: 200,
				headers: { "content-type": "text/event-stream" },
			});
		});
		vi.stubGlobal("fetch", fetchMock);

		const session = createSession({
			store: new MemoryChatSessionStore(),
			bus: new InMemorySessionBus(),
			lock: new MutexWriterLock(),
		});
		const texts: string[] = [];
		const handle = session.stream(
			baseRequest({
				args: {
					accessToken: "hf_test_token",
					model: "test-org/test-model",
					messages: [{ role: "user", content: "你好" }],
				},
				options: { max_retries: 0 },
				retry: { maxAttempts: 2, baseDelayMs: 1, maxDelayMs: 5, jitter: false },
			}),
			{ onText: (text) => texts.push(text) },
		);
		const checkpoint = await handle.done;

		expect(fetchCalls).toBe(2);
		expect(texts.join("")).toBe(fullAnswer);
		expect(checkpoint.committedText).toBe(fullAnswer);
		expect(checkpoint.status).toBe("completed");
	});
});
