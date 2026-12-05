import { delay } from "../../utils/delay.js";
import { ChatStreamBusyError, ChatStreamAbortedError, resolveRetryPolicy } from "./types.js";
import type { ChatSessionRetryPolicy } from "./types.js";

/**
 * Exponential backoff with jitter and optional `Retry-After` floor.
 * `attempt` is the failed attempt number (1-based).
 */
export function backoffDelayMs(
	attempt: number,
	policy: Required<ChatSessionRetryPolicy>,
	retryAfterMs?: number,
	random: () => number = Math.random,
): number {
	const exponential = Math.min(policy.maxDelayMs, policy.baseDelayMs * 2 ** Math.max(0, attempt - 1));
	const jittered = policy.jitter ? exponential * (0.5 + random() * 0.5) : exponential;
	return Math.max(jittered, retryAfterMs ?? 0);
}

/** Parse an HTTP `Retry-After` header value (seconds or HTTP date) into ms. */
export function parseRetryAfter(value: string | null | undefined, now: number = Date.now()): number | undefined {
	if (!value) {
		return undefined;
	}
	const seconds = Number(value.trim());
	if (Number.isFinite(seconds) && seconds >= 0) {
		return Math.round(seconds * 1000);
	}
	const date = Date.parse(value);
	if (Number.isFinite(date)) {
		return Math.max(0, date - now);
	}
	return undefined;
}

interface HttpErrorLike {
	httpResponse?: { status?: number; headers?: { get?: (name: string) => string | null } };
	status?: number;
}

/** Extract HTTP status / Retry-After from the library's provider errors. */
export function readHttpDetails(error: unknown): { status?: number; retryAfterMs?: number } {
	if (!error || typeof error !== "object") {
		return {};
	}
	const maybeHttp = error as HttpErrorLike;
	const status = maybeHttp.httpResponse?.status ?? maybeHttp.status;
	const retryAfterHeader = maybeHttp.httpResponse?.headers?.get?.("retry-after");
	const retryAfterMs = parseRetryAfter(retryAfterHeader);
	return { status, retryAfterMs };
}

/** Busy / rate-limit / gateway statuses worth reconnecting with backoff. */
export function isBusyStatus(status: number | undefined): boolean {
	return status === 408 || status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
}

/**
 * Whether a failed upstream attempt is worth another reconnect: network
 * failures and busy/rate-limit/gateway responses. Aborts and alignment /
 * JSON errors are terminal.
 */
export function isRetryableAttemptError(error: unknown, signal?: AbortSignal): boolean {
	if (signal?.aborted || isAbortError(error)) {
		return false;
	}
	if (error instanceof ChatStreamAbortedError) {
		return false;
	}
	const { status } = readHttpDetails(error);
	if (status !== undefined) {
		return isBusyStatus(status);
	}
	// fetch rejects with a TypeError on connection loss / DNS / reset.
	if (error instanceof TypeError) {
		return true;
	}
	if (error instanceof Error) {
		const name = error.name;
		return (
			name === "NetworkError" ||
			name === "FetchError" ||
			/network|fetch|failed to fetch|socket|connection/i.test(error.message)
		);
	}
	return false;
}

export function isAbortError(error: unknown): boolean {
	if (error instanceof DOMException && error.name === "AbortError") {
		return true;
	}
	if (error instanceof Error && error.name === "AbortError") {
		return true;
	}
	return false;
}

/** Map a terminal exhaustion error to a user-facing busy error. */
export function toBusyError(error: unknown, attempts: number): ChatStreamBusyError {
	const { status, retryAfterMs } = readHttpDetails(error);
	const busy = status === undefined ? true : isBusyStatus(status);
	const message = busy
		? `Provider is busy or unreachable after ${attempts} attempt(s); stopping the spinner with a recoverable error`
		: `Stream failed after ${attempts} attempt(s): ${error instanceof Error ? error.message : String(error)}`;
	return new ChatStreamBusyError(message, {
		attempts,
		status,
		retryAfterMs,
		cause: error,
	});
}

/** Default sleep uses the shared abort-aware delay helper. */
export function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
	return delay(ms, signal);
}

export { resolveRetryPolicy };
