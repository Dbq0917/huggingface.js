import type { ChatCompletionStreamOutput } from "@huggingface/tasks";
import { chatCompletionStream } from "../../tasks/nlp/chatCompletionStream.js";
import { getLogger } from "../logger.js";
import { assertToolCallArguments, ResumableTextChannel } from "./alignment.js";
import { createDefaultCoordination } from "./coordination.js";
import {
	backoffDelayMs,
	defaultSleep,
	isAbortError,
	isRetryableAttemptError,
	readHttpDetails,
	toBusyError,
} from "./retry.js";
import {
	ChatStreamAbortedError,
	ChatStreamBusyError,
	PrefixMismatchError,
	ToolCallArgumentsError,
	checkpointErrorSnapshot,
	resolveRetryPolicy,
} from "./types.js";
import type {
	AccumulatedToolCall,
	ChatSessionCheckpoint,
	ChatSessionError,
	ChatSessionRequest,
	ChatSessionStatus,
	ChatStreamDriver,
	ChatStreamHandle,
	ChatStreamHandlers,
	ChatStreamSessionOptions,
} from "./types.js";

const TERMINAL_STATUSES: ReadonlySet<ChatSessionStatus> = new Set<ChatSessionStatus>([
	"completed",
	"failed",
	"paused",
	"aborted",
]);

interface MutableChatStreamHandle extends ChatStreamHandle {
	role: "writer" | "reader";
	checkpoint: ChatSessionCheckpoint | null;
	messageId: string;
}

interface ChunkReductionContext {
	checkpoint: ChatSessionCheckpoint;
	contentChannel: ResumableTextChannel;
	toolChannels: Map<number, ResumableTextChannel>;
	resumeMode: "restart" | "cursor";
	handlers: ChatStreamHandlers;
}

/** Default driver: the library's own chat-completion SSE generator. */
const defaultChatStreamDriver: ChatStreamDriver = (request, context) =>
	chatCompletionStream(request.args as Parameters<typeof chatCompletionStream>[0], {
		...request.options,
		signal: context.signal,
	});

/**
 * Resilient, single-writer chat streaming session.
 *
 * It turns raw `chatCompletionStream` chunks into a checkpointed,
 * de-duplicated transcript that survives signal drops, provider failover and
 * page refreshes, and coordinates concurrent tabs so that only one context
 * writes a session while the others read or wait.
 */
export class ChatStreamSession {
	private readonly store;
	private readonly bus;
	private readonly lock;
	private readonly ownerId: string;
	private readonly now: () => number;
	private readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
	private readonly defaultRetry;

	constructor(options: ChatStreamSessionOptions = {}) {
		const coordination = createDefaultCoordination({
			store: options.store,
			bus: options.bus,
			lock: options.lock,
			ownerId: options.ownerId,
		});
		this.store = coordination.store;
		this.bus = coordination.bus;
		this.lock = coordination.lock;
		this.ownerId = options.ownerId ?? coordination.ownerId;
		this.now = options.now ?? (() => Date.now());
		this.sleep = options.sleep ?? defaultSleep;
		this.defaultRetry = resolveRetryPolicy(options.retry);
	}

	/** Load the persisted checkpoint for one turn, or the latest turn of a session. */
	async restore(sessionId: string, messageId?: string): Promise<ChatSessionCheckpoint | null> {
		if (messageId) {
			return this.store.load(sessionId, messageId);
		}
		return this.store.loadLatest(sessionId);
	}

	/** Subscribe to checkpoint commits for a session (including other tabs). */
	subscribe(sessionId: string, listener: (checkpoint: ChatSessionCheckpoint) => void): () => void {
		return this.bus.subscribe(sessionId, (message) => {
			listener(message.checkpoint);
		});
	}

	/**
	 * Start or resume one assistant turn. The returned handle is available
	 * immediately; `done` settles when the turn reaches a terminal state.
	 */
	stream(request: ChatSessionRequest, handlers: ChatStreamHandlers = {}): ChatStreamHandle {
		const sessionId = request.sessionId;
		const messageId = request.messageId ?? this.newMessageId();
		const ownerId = request.ownerId ?? this.ownerId;
		const abortController = new AbortController();

		const onExternalAbort = (): void => {
			abortController.abort(request.signal?.reason ?? new ChatStreamAbortedError("External signal aborted the stream"));
		};
		request.signal?.addEventListener("abort", onExternalAbort, { once: true });
		if (request.signal?.aborted) {
			abortController.abort(request.signal.reason ?? new ChatStreamAbortedError());
		}

		let resolveDone: (checkpoint: ChatSessionCheckpoint) => void = () => {};
		let rejectDone: (error: ChatSessionError) => void = () => {};
		const done = new Promise<ChatSessionCheckpoint>((resolve, reject) => {
			resolveDone = resolve;
			rejectDone = reject;
		});

		const handle: MutableChatStreamHandle = {
			sessionId,
			messageId,
			role: "reader",
			checkpoint: null,
			done,
			abort: (reason?: unknown) => {
				if (!abortController.signal.aborted) {
					abortController.abort(reason ?? new ChatStreamAbortedError());
				}
			},
		};

		void this.run({
			request,
			handlers,
			handle,
			abortSignal: abortController.signal,
			ownerId,
			resolveDone,
			rejectDone,
		}).catch((error: unknown) => {
			// Safety net: coordination/runtime failures must still settle the handle.
			const sessionError =
				error instanceof Error ? (error as ChatSessionError) : new ChatStreamBusyError(String(error), { attempts: 0 });
			if (!abortController.signal.aborted) {
				abortController.abort(sessionError);
			}
			handlers.onError?.(sessionError, handle.checkpoint ?? undefined);
			rejectDone(sessionError);
		});

		return handle;
	}

	private newMessageId(): string {
		return `msg-${this.now().toString(36)}-${Math.floor(Math.random() * 1e9).toString(36)}`;
	}

	private newCheckpoint(request: ChatSessionRequest, messageId: string): ChatSessionCheckpoint {
		const now = this.now();
		return {
			version: 1,
			sessionId: request.sessionId,
			messageId,
			status: "idle",
			committedText: "",
			textLength: 0,
			sequence: 0,
			toolCalls: [],
			provider: request.args.provider,
			model: typeof request.args.model === "string" ? request.args.model : undefined,
			createdAt: now,
			updatedAt: now,
		};
	}

	private async run(params: {
		request: ChatSessionRequest;
		handlers: ChatStreamHandlers;
		handle: MutableChatStreamHandle;
		abortSignal: AbortSignal;
		ownerId: string;
		resolveDone: (checkpoint: ChatSessionCheckpoint) => void;
		rejectDone: (error: ChatSessionError) => void;
	}): Promise<void> {
		const { request, handlers, handle, abortSignal, ownerId, resolveDone, rejectDone } = params;
		const messageId = handle.messageId;

		let targetMessageId = messageId;
		if (!request.messageId) {
			// Without an explicit turn id, join the session's in-flight turn if
			// one exists (e.g. a second tab opening the same conversation).
			const latest = await this.store.loadLatest(request.sessionId);
			if (latest && !TERMINAL_STATUSES.has(latest.status)) {
				targetMessageId = latest.messageId;
			}
		}

		let checkpoint = await this.store.load(request.sessionId, targetMessageId);
		if (checkpoint) {
			checkpoint = cloneCheckpoint(checkpoint);
		} else {
			checkpoint = this.newCheckpoint(request, targetMessageId);
			await this.store.save(checkpoint);
		}
		handle.messageId = targetMessageId;
		handle.checkpoint = checkpoint;
		handlers.onCheckpoint?.(checkpoint);

		// A completed turn is idempotent: re-opening it must not re-request.
		if (checkpoint.status === "completed") {
			handle.role = "reader";
			handlers.onStatusChange?.("completed", checkpoint);
			resolveDone(checkpoint);
			return;
		}

		const lockKey = `chat-session:${request.sessionId}`;
		const lockResult = await this.lock.withWriteLock(
			lockKey,
			() =>
				this.driveWriter({
					request,
					handlers,
					handle,
					checkpoint,
					abortSignal,
					resolveDone,
					rejectDone,
				}),
			{ wait: request.waitForWriter ?? false, signal: abortSignal, ownerId },
		);

		if (lockResult.acquired) {
			return;
		}

		// Another tab/context owns the writer lease: read and follow shared state.
		handle.role = "reader";
		await this.followReader({
			request,
			handlers,
			handle,
			abortSignal,
			resolveDone,
			rejectDone,
			followMessageId: targetMessageId,
		});
	}

	private async driveWriter(params: {
		request: ChatSessionRequest;
		handlers: ChatStreamHandlers;
		handle: MutableChatStreamHandle;
		checkpoint: ChatSessionCheckpoint;
		abortSignal: AbortSignal;
		resolveDone: (checkpoint: ChatSessionCheckpoint) => void;
		rejectDone: (error: ChatSessionError) => void;
	}): Promise<void> {
		const { request, handlers, handle, checkpoint, abortSignal, resolveDone, rejectDone } = params;
		handle.role = "writer";
		const policy = resolveRetryPolicy(request.retry ?? this.defaultRetry);
		const driver: ChatStreamDriver = request.driver ?? defaultChatStreamDriver;
		const resumeMode = request.resumeMode ?? "restart";
		let attempt = 0;

		const commit = async (status?: ChatSessionStatus): Promise<void> => {
			if (status) {
				checkpoint.status = status;
			}
			checkpoint.updatedAt = this.now();
			handle.checkpoint = checkpoint;
			await this.store.save(checkpoint);
			this.bus.publish({ kind: "checkpoint", sessionId: checkpoint.sessionId, checkpoint, ownerId: this.ownerId });
			handlers.onCheckpoint?.(checkpoint);
			if (status) {
				handlers.onStatusChange?.(status, checkpoint);
			}
		};

		const finishAborted = async (): Promise<void> => {
			const error = new ChatStreamAbortedError();
			checkpoint.error = checkpointErrorSnapshot(error);
			await commit("aborted");
			handlers.onError?.(error, checkpoint);
			rejectDone(error);
		};

		await commit("connecting");

		while (attempt < policy.maxAttempts) {
			if (abortSignal.aborted) {
				await finishAborted();
				return;
			}
			attempt += 1;

			// Gates are per attempt but seeded from the committed checkpoint, so a
			// replayed prefix is aligned against everything already shown.
			const contentChannel = new ResumableTextChannel(
				checkpoint.committedText,
				resumeMode === "cursor" ? "passthrough" : "align",
				{ sessionId: checkpoint.sessionId, messageId: checkpoint.messageId },
			);
			const toolChannels = new Map<number, ResumableTextChannel>();

			try {
				const stream = driver(request, { checkpoint, attempt, signal: abortSignal });
				for await (const chunk of stream) {
					if (abortSignal.aborted) {
						throw new ChatStreamAbortedError();
					}
					await this.reduceChunk(chunk, { checkpoint, contentChannel, toolChannels, resumeMode, handlers }, commit);
				}

				assertToolCallArguments(checkpoint.toolCalls);
				checkpoint.error = undefined;
				await commit("completed");
				resolveDone(checkpoint);
				return;
			} catch (error) {
				if (abortSignal.aborted || isAbortError(error) || error instanceof ChatStreamAbortedError) {
					await finishAborted();
					return;
				}

				if (error instanceof PrefixMismatchError) {
					// Contract: stop at the breakpoint; never splice mismatched prefixes.
					checkpoint.error = checkpointErrorSnapshot(error);
					await commit("paused");
					handlers.onError?.(error, checkpoint);
					rejectDone(error);
					return;
				}

				if (error instanceof ToolCallArgumentsError) {
					checkpoint.error = checkpointErrorSnapshot(error);
					await commit("paused");
					handlers.onError?.(error, checkpoint);
					rejectDone(error);
					return;
				}

				if (attempt >= policy.maxAttempts || !isRetryableAttemptError(error, abortSignal)) {
					const busyError = toBusyError(error, attempt);
					checkpoint.error = checkpointErrorSnapshot(busyError);
					await commit("failed");
					handlers.onError?.(busyError, checkpoint);
					rejectDone(busyError);
					return;
				}

				const { retryAfterMs } = readHttpDetails(error);
				const delayMs = backoffDelayMs(attempt, policy, retryAfterMs);
				await commit("connecting");
				try {
					await this.sleep(delayMs, abortSignal);
				} catch {
					// Abort during backoff; the top-of-loop check finalizes it.
				}
			}
		}

		// Defensive: loop exited without a terminal return.
		const busyError = new ChatStreamBusyError(`Provider remained busy after ${policy.maxAttempts} attempts`, {
			attempts: policy.maxAttempts,
		});
		checkpoint.error = checkpointErrorSnapshot(busyError);
		await commit("failed");
		handlers.onError?.(busyError, checkpoint);
		rejectDone(busyError);
	}

	private async reduceChunk(
		chunk: ChatCompletionStreamOutput,
		context: ChunkReductionContext,
		commit: (status?: ChatSessionStatus) => Promise<void>,
	): Promise<void> {
		const { checkpoint, contentChannel, toolChannels, resumeMode, handlers } = context;
		checkpoint.sequence += 1;

		const choice = chunk.choices?.[0];
		const delta = choice?.delta;

		if (typeof delta?.content === "string" && delta.content.length > 0) {
			const acceptedText = contentChannel.push(delta.content);
			if (acceptedText.length > 0) {
				checkpoint.committedText += acceptedText;
				checkpoint.textLength = checkpoint.committedText.length;
				handlers.onText?.(acceptedText, checkpoint);
			}
		}

		if (delta?.tool_calls) {
			for (const deltaToolCall of delta.tool_calls) {
				const index = deltaToolCall.index ?? choice?.index ?? 0;
				let record = checkpoint.toolCalls.find((toolCall) => toolCall.index === index);
				if (!record) {
					record = { index, arguments: "", argumentsComplete: false };
					checkpoint.toolCalls.push(record);
					checkpoint.toolCalls.sort((a, b) => a.index - b.index);
				}
				if (deltaToolCall.id && !record.id) {
					record.id = deltaToolCall.id;
				}
				if (deltaToolCall.type && !record.type) {
					record.type = deltaToolCall.type;
				}
				if (deltaToolCall.function?.name && !record.name) {
					record.name = deltaToolCall.function.name;
				}
				const fragment = deltaToolCall.function?.arguments;
				if (fragment) {
					let channel = toolChannels.get(index);
					if (!channel) {
						channel = new ResumableTextChannel(record.arguments, resumeMode === "cursor" ? "passthrough" : "align", {
							sessionId: checkpoint.sessionId,
							messageId: checkpoint.messageId,
						});
						toolChannels.set(index, channel);
					}
					const acceptedArguments = channel.push(fragment);
					if (acceptedArguments.length > 0) {
						record.arguments += acceptedArguments;
						handlers.onToolCall?.({ ...record }, checkpoint);
					}
				}
				if (choice?.finish_reason === "tool_calls") {
					record.argumentsComplete = true;
				}
			}
		}

		await commit();
	}

	private async followReader(params: {
		request: ChatSessionRequest;
		handlers: ChatStreamHandlers;
		handle: MutableChatStreamHandle;
		abortSignal: AbortSignal;
		resolveDone: (checkpoint: ChatSessionCheckpoint) => void;
		rejectDone: (error: ChatSessionError) => void;
		followMessageId: string;
	}): Promise<void> {
		const { request, handlers, handle, abortSignal, resolveDone, rejectDone } = params;
		const { sessionId } = request;
		let followMessageId = params.followMessageId;

		return new Promise<void>((resolvePromise) => {
			let finished = false;
			let lastTextLength = 0;
			const lastToolSignature = new Map<number, string>();

			const finish = (checkpoint: ChatSessionCheckpoint | null, error?: ChatSessionError): void => {
				if (finished) {
					return;
				}
				finished = true;
				unsubscribe();
				abortSignal.removeEventListener("abort", onAbort);
				if (error) {
					rejectDone(error);
				} else if (checkpoint) {
					resolveDone(checkpoint);
				} else {
					rejectDone(new ChatStreamAbortedError("Reader stopped before the session reached a terminal state"));
				}
				resolvePromise();
			};

			const onAbort = (): void => {
				const error = new ChatStreamAbortedError();
				handlers.onError?.(error, handle.checkpoint ?? undefined);
				finish(handle.checkpoint, error);
			};
			abortSignal.addEventListener("abort", onAbort, { once: true });

			const applyCheckpoint = (checkpoint: ChatSessionCheckpoint): void => {
				if (checkpoint.messageId !== followMessageId) {
					return;
				}
				handle.checkpoint = checkpoint;
				handle.messageId = checkpoint.messageId;
				handlers.onCheckpoint?.(checkpoint);

				const newText = checkpoint.committedText.slice(lastTextLength);
				if (newText.length > 0) {
					lastTextLength = checkpoint.committedText.length;
					handlers.onText?.(newText, checkpoint);
				}
				for (const toolCall of checkpoint.toolCalls) {
					const signature = `${toolCall.arguments.length}:${toolCall.name ?? ""}:${toolCall.id ?? ""}`;
					if (lastToolSignature.get(toolCall.index) !== signature) {
						lastToolSignature.set(toolCall.index, signature);
						handlers.onToolCall?.({ ...toolCall }, checkpoint);
					}
				}

				if (checkpoint.status === "completed") {
					finish(checkpoint);
					return;
				}
				if (checkpoint.status === "failed" || checkpoint.status === "paused" || checkpoint.status === "aborted") {
					const snapshot = checkpoint.error;
					let error: ChatSessionError;
					if (checkpoint.status === "paused" && snapshot?.name === "PrefixMismatchError") {
						error = new PrefixMismatchError({
							sessionId: checkpoint.sessionId,
							messageId: checkpoint.messageId,
							mismatchIndex: snapshot.mismatchIndex ?? 0,
							committedPrefix: "",
							incomingPrefix: "",
						});
					} else if (checkpoint.status === "aborted") {
						error = new ChatStreamAbortedError(snapshot?.message ?? "Chat stream aborted");
					} else {
						error = new ChatStreamBusyError(snapshot?.message ?? `Session ended with status ${checkpoint.status}`, {
							attempts: 0,
							status: snapshot?.status,
							retryAfterMs: snapshot?.retryAfterMs,
						});
					}
					handlers.onError?.(error, checkpoint);
					finish(checkpoint, error);
				}
			};

			const unsubscribe = this.bus.subscribe(sessionId, (message) => {
				// A reader without a fixed turn adopts the writer's active turn.
				if (!request.messageId && message.checkpoint.status !== "completed") {
					followMessageId = message.checkpoint.messageId;
					handle.messageId = followMessageId;
				}
				applyCheckpoint(message.checkpoint);
			});

			// Re-read after subscribing so a commit between load and subscribe is not missed.
			void Promise.resolve(this.store.load(sessionId, followMessageId))
				.then((latest) => {
					void Promise.resolve(this.store.loadLatest(sessionId))
						.then((latestTurn) => {
							const candidate = latest ?? latestTurn;
							if (candidate && !finished) {
								followMessageId = candidate.messageId;
								handle.messageId = candidate.messageId;
								lastTextLength = candidate.committedText.length;
								handlers.onStatusChange?.("following", candidate);
								applyCheckpoint(candidate);
							} else if (!candidate) {
								handlers.onStatusChange?.("following", handle.checkpoint as ChatSessionCheckpoint);
							}
						})
						.catch((error: unknown) => {
							// The bus subscription keeps delivering live commits; a storage read
							// failure must not tear down the reader.
							getLogger().warn(`Chat session reader failed to reload the latest checkpoint: ${String(error)}`);
						});
				})
				.catch((error: unknown) => {
					getLogger().warn(`Chat session reader failed to load the checkpoint: ${String(error)}`);
				});
		});
	}
}

function cloneCheckpoint(checkpoint: ChatSessionCheckpoint): ChatSessionCheckpoint {
	return {
		...checkpoint,
		toolCalls: checkpoint.toolCalls.map((toolCall: AccumulatedToolCall) => ({ ...toolCall })),
		error: checkpoint.error ? { ...checkpoint.error } : undefined,
	};
}
