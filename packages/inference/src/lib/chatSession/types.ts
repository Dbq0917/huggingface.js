import type { ChatCompletionInput, ChatCompletionStreamOutput } from "@huggingface/tasks";
import type { Options } from "../../types.js";

/**
 * Lifecycle status of a resumable chat turn.
 *
 * - `idle`: checkpoint exists but no stream has been driven yet.
 * - `connecting`: opening (or reopening) the upstream stream.
 * - `streaming`: upstream chunks are being reduced and committed.
 * - `following`: this context is a reader; another tab/context owns the writer lease.
 * - `paused`: alignment could not be reconciled; the turn is stopped at its checkpoint.
 * - `completed`: the upstream stream finished and the checkpoint is final.
 * - `failed`: every retryable attempt was exhausted (e.g. provider keeps returning busy).
 * - `aborted`: the consumer cancelled the turn.
 */
export type ChatSessionStatus =
	| "idle"
	| "connecting"
	| "streaming"
	| "following"
	| "paused"
	| "completed"
	| "failed"
	| "aborted";

/**
 * A single accumulated tool call, keyed by the streaming `tool_calls[].index`.
 * `arguments` is the de-duplicated, aligned JSON-argument string committed so far.
 */
export interface AccumulatedToolCall {
	index: number;
	id?: string;
	type?: string;
	name?: string;
	arguments: string;
	argumentsComplete: boolean;
	/** Parsed arguments when `arguments` is valid JSON. */
	parsedArguments?: unknown;
}

/**
 * Durable checkpoint for one assistant turn. It is the "resumable position"
 * (位点): `committedText` is exactly what has already been shown to the user,
 * `textLength` is its character cursor and `sequence` counts accepted chunks.
 */
export interface ChatSessionCheckpoint {
	version: 1;
	sessionId: string;
	messageId: string;
	status: ChatSessionStatus;
	committedText: string;
	textLength: number;
	sequence: number;
	toolCalls: AccumulatedToolCall[];
	/** Last SSE `id` seen, when the upstream exposes one. */
	lastEventId?: string;
	provider?: string;
	model?: string;
	createdAt: number;
	updatedAt: number;
	/** Terminal failure detail (serializable) when status is `failed`/`paused`. */
	error?: ChatSessionErrorSnapshot;
}

export interface ChatSessionErrorSnapshot {
	name: string;
	message: string;
	code?: string;
	status?: number;
	retryAfterMs?: number;
	mismatchIndex?: number;
}

/**
 * Persistence boundary for checkpoints. Implementations may be synchronous or
 * asynchronous (localStorage, IndexedDB, a server-side session store, ...).
 */
export interface ChatSessionStore {
	load(sessionId: string, messageId: string): MaybePromise<ChatSessionCheckpoint | null>;
	loadLatest(sessionId: string): MaybePromise<ChatSessionCheckpoint | null>;
	save(checkpoint: ChatSessionCheckpoint): MaybePromise<void>;
	remove(sessionId: string, messageId: string): MaybePromise<void>;
}

export type MaybePromise<T> = T | Promise<T>;

/** A small storage shape compatible with the browser `Storage` interface. */
export interface KeyValueStorage {
	getItem(key: string): string | null;
	setItem(key: string, value: string): void;
	removeItem(key: string): void;
}

/** Fan-out bus used to publish checkpoint commits to other tabs/contexts. */
export interface SessionBus {
	publish(message: SessionBusMessage): void;
	subscribe(sessionId: string, listener: (message: SessionBusMessage) => void): () => void;
}

export interface SessionBusMessage {
	kind: "checkpoint";
	sessionId: string;
	checkpoint: ChatSessionCheckpoint;
	ownerId: string;
}

/** Exclusive-writer lease returned by a {@link WriterLock}. */
export interface WriterLease {
	ownerId: string;
	release(): MaybePromise<void>;
}

/**
 * Coordination primitive that guarantees at most one writer for a session at a
 * time. `withWriteLock` runs `task` while holding the exclusive key. When
 * `wait` is false and the key is taken, it resolves `{ acquired: false }`
 * without running the task; callers then become readers.
 */
export interface WriterLock {
	withWriteLock<T>(
		key: string,
		task: (lease: WriterLease) => Promise<T>,
		options?: { wait?: boolean; signal?: AbortSignal; ownerId?: string },
	): Promise<{ acquired: true; value: T } | { acquired: false }>;
}

/**
 * Drives one upstream stream attempt. The default driver wraps
 * {@link chatCompletionStream}; tests inject scripted drivers.
 */
export type ChatStreamDriver = (
	request: ChatSessionRequest,
	context: ChatStreamAttemptContext,
) => AsyncIterable<ChatCompletionStreamOutput>;

export interface ChatStreamAttemptContext {
	checkpoint: ChatSessionCheckpoint;
	attempt: number;
	signal: AbortSignal;
}

/** Resume strategy for a (re)opened upstream stream. */
export type ChatResumeMode =
	/**
	 * The upstream replays the whole answer from its first chunk (signal drop,
	 * provider failover). The new prefix is aligned against `committedText`;
	 * the matched prefix is skipped and only the aligned suffix is appended.
	 */
	| "restart"
	/**
	 * The backend honors the cursor and only sends text after the checkpoint.
	 * Chunks are appended directly.
	 */
	| "cursor";

export interface ChatSessionRetryPolicy {
	/** Total upstream attempts (initial attempt included). */
	maxAttempts: number;
	baseDelayMs: number;
	maxDelayMs: number;
	jitter: boolean;
}

export interface ChatSessionRequest {
	/** Conversation/session id; also the writer-lock and storage scope. */
	sessionId: string;
	/**
	 * Assistant turn id. Generated when omitted and exposed on the handle so
	 * the UI can reuse it across reconnects and refreshes.
	 */
	messageId?: string;
	/** Chat completion arguments passed to the upstream client. */
	args: ChatCompletionInput & { provider?: string };
	/** Options for the inference client (fetch, signal, retry_on_error, ...). */
	options?: Options;
	/** Prefix-alignment strategy for reopened streams. Defaults to `"restart"`. */
	resumeMode?: ChatResumeMode;
	/** Explicit cursor carried to the driver/backend for cursor resume. */
	cursor?: { textLength?: number; sequence?: number; lastEventId?: string };
	/** Reconnect/backoff policy for dropped or busy upstream attempts. */
	retry?: Partial<ChatSessionRetryPolicy>;
	/** Custom stream factory (tests and custom transports). */
	driver?: ChatStreamDriver;
	/** Stable owner id for this tab/context; generated when omitted. */
	ownerId?: string;
	/**
	 * When another tab holds the writer lease, queue until it is released
	 * instead of immediately becoming a reader. While waiting, live state is
	 * still followed as a reader.
	 */
	waitForWriter?: boolean;
	/** External abort signal; aborting it stops the turn locally. */
	signal?: AbortSignal;
}

export interface ChatStreamHandlers {
	/** Called with text that is genuinely new relative to the checkpoint. */
	onText?: (text: string, checkpoint: ChatSessionCheckpoint) => void;
	/** Called whenever an accumulated tool call changes. */
	onToolCall?: (toolCall: AccumulatedToolCall, checkpoint: ChatSessionCheckpoint) => void;
	/** Called after every persisted checkpoint commit (including follower updates). */
	onCheckpoint?: (checkpoint: ChatSessionCheckpoint) => void;
	onStatusChange?: (status: ChatSessionStatus, checkpoint: ChatSessionCheckpoint) => void;
	onError?: (error: ChatSessionError, checkpoint?: ChatSessionCheckpoint) => void;
}

export interface ChatStreamHandle {
	readonly sessionId: string;
	readonly messageId: string;
	/** `writer` drives the upstream; `reader` follows another tab's state. */
	readonly role: "writer" | "reader";
	readonly checkpoint: ChatSessionCheckpoint | null;
	/** Resolves with the final checkpoint; rejects with the terminal session error. */
	readonly done: Promise<ChatSessionCheckpoint>;
	abort(reason?: unknown): void;
}

export interface ChatStreamSessionOptions {
	store?: ChatSessionStore;
	bus?: SessionBus;
	lock?: WriterLock;
	ownerId?: string;
	retry?: Partial<ChatSessionRetryPolicy>;
	/** Clock for timestamps and id generation (tests). */
	now?: () => number;
	/** Sleep implementation for backoff (tests use an immediate/ fake one). */
	sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

/**
 * Error thrown when a reopened stream's prefix cannot be aligned with the
 * committed checkpoint. Per the contract the turn stops at the breakpoint
 * instead of concatenating incompatible text into a fake answer.
 */
export class PrefixMismatchError extends Error {
	override readonly name = "PrefixMismatchError";
	readonly sessionId: string;
	readonly messageId: string;
	readonly mismatchIndex: number;
	readonly committedPrefix: string;
	readonly incomingPrefix: string;

	constructor(details: {
		sessionId: string;
		messageId: string;
		mismatchIndex: number;
		committedPrefix: string;
		incomingPrefix: string;
	}) {
		super(
			`Stream prefix does not match the committed checkpoint at offset ${details.mismatchIndex}; ` +
				`stopping at the breakpoint instead of concatenating mismatched content`,
		);
		this.sessionId = details.sessionId;
		this.messageId = details.messageId;
		this.mismatchIndex = details.mismatchIndex;
		this.committedPrefix = details.committedPrefix;
		this.incomingPrefix = details.incomingPrefix;
	}
}

/** Thrown when accumulated tool-call arguments cannot be parsed as JSON. */
export class ToolCallArgumentsError extends Error {
	override readonly name = "ToolCallArgumentsError";
	readonly toolCallIndex: number;
	readonly rawArguments: string;

	constructor(toolCallIndex: number, rawArguments: string, cause?: unknown) {
		super(`Tool call ${toolCallIndex} arguments are not valid JSON after stream accumulation`);
		this.toolCallIndex = toolCallIndex;
		this.rawArguments = rawArguments;
		if (cause instanceof Error) {
			this.cause = cause;
		}
	}
}

/** Terminal busy/network failure after the reconnect policy is exhausted. */
export class ChatStreamBusyError extends Error {
	override readonly name = "ChatStreamBusyError";
	readonly status?: number;
	readonly retryAfterMs?: number;
	readonly attempts: number;

	constructor(message: string, details: { attempts: number; status?: number; retryAfterMs?: number; cause?: unknown }) {
		super(message);
		this.attempts = details.attempts;
		this.status = details.status;
		this.retryAfterMs = details.retryAfterMs;
		if (details.cause !== undefined) {
			this.cause = details.cause;
		}
	}
}

/** Thrown when the turn is aborted by the consumer or an external signal. */
export class ChatStreamAbortedError extends Error {
	override readonly name = "ChatStreamAbortedError";
	constructor(message = "Chat stream aborted") {
		super(message);
	}
}

/** Union of session-level errors surfaced to handlers and `handle.done`. */
export type ChatSessionError =
	| PrefixMismatchError
	| ToolCallArgumentsError
	| ChatStreamBusyError
	| ChatStreamAbortedError
	| Error;

export function checkpointErrorSnapshot(error: unknown): ChatSessionErrorSnapshot {
	if (error instanceof Error) {
		const snapshot: ChatSessionErrorSnapshot = { name: error.name, message: error.message };
		const maybe = error as Error & {
			code?: string;
			status?: number;
			retryAfterMs?: number;
			mismatchIndex?: number;
		};
		if (maybe.code !== undefined) {
			snapshot.code = maybe.code;
		}
		if (maybe.status !== undefined) {
			snapshot.status = maybe.status;
		}
		if (maybe.retryAfterMs !== undefined) {
			snapshot.retryAfterMs = maybe.retryAfterMs;
		}
		if (maybe.mismatchIndex !== undefined) {
			snapshot.mismatchIndex = maybe.mismatchIndex;
		}
		return snapshot;
	}
	return { name: "Error", message: String(error) };
}

/** Backoff policy defaults: a handful of attempts with capped exponential delay. */
export const DEFAULT_CHAT_SESSION_RETRY: Required<ChatSessionRetryPolicy> = {
	maxAttempts: 4,
	baseDelayMs: 250,
	maxDelayMs: 4_000,
	jitter: true,
};

export function resolveRetryPolicy(policy?: Partial<ChatSessionRetryPolicy>): Required<ChatSessionRetryPolicy> {
	return { ...DEFAULT_CHAT_SESSION_RETRY, ...policy };
}

export function createOwnerId(random: () => number = Math.random): string {
	return `tab-${Date.now().toString(36)}-${Math.floor(random() * 1e9).toString(36)}`;
}

export function createMessageId(random: () => number = Math.random): string {
	return `msg-${Date.now().toString(36)}-${Math.floor(random() * 1e9).toString(36)}`;
}

export function createSessionId(random: () => number = Math.random): string {
	return `session-${Date.now().toString(36)}-${Math.floor(random() * 1e9).toString(36)}`;
}

/** Re-exported chunk type for convenience of consumers writing drivers. */
export type { ChatCompletionStreamOutput };
