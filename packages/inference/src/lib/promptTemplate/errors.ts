/**
 * Typed errors for the chunked prompt-template pipeline.
 *
 * The pipeline is fail-closed: a missing chunk or an include cycle rejects the
 * whole render. Callers must not send a partially assembled prompt to the model.
 */

import type { PromptTemplateErrorCode } from "./types.js";

export interface PromptTemplateErrorDetails {
	readonly code: PromptTemplateErrorCode;
	readonly message: string;
	/** Chunk name that was missing or invalid. */
	readonly chunkName?: string;
	/** Name of the chunk that referenced the problem name. */
	readonly referencedBy?: string;
	/** Cycle path, e.g. `["a", "b", "a"]`. */
	readonly cyclePath?: readonly string[];
	/** Plan name being rendered. */
	readonly planName?: string;
	readonly cause?: unknown;
}

/** Error thrown when a template round cannot be assembled atomically. */
export class PromptTemplateError extends Error {
	readonly code: PromptTemplateErrorCode;
	readonly details: PromptTemplateErrorDetails;

	constructor(details: PromptTemplateErrorDetails) {
		super(details.message);
		this.name = "PromptTemplateError";
		this.code = details.code;
		this.details = details;
	}
}

/** Build the error for a chunk name that cannot be resolved. */
export function missingChunkError(options: {
	readonly name: string;
	readonly referencedBy?: string;
	readonly planName?: string;
}): PromptTemplateError {
	const { name, referencedBy, planName } = options;
	const where = referencedBy ? ` referenced by chunk "${referencedBy}"` : ` in plan "${planName ?? "<unknown>"}"`;
	return new PromptTemplateError({
		code: "CHUNK_NOT_FOUND",
		chunkName: name,
		referencedBy,
		planName,
		message: `Prompt template chunk "${name}" was not found${where}; rejecting the whole round instead of returning a partial prompt.`,
	});
}

/** Build the error for an include cycle. */
export function cycleError(cyclePath: readonly string[], planName?: string): PromptTemplateError {
	return new PromptTemplateError({
		code: "CIRCULAR_REFERENCE",
		cyclePath,
		planName,
		message: `Circular chunk include detected: ${cyclePath.join(" -> ")}; rejecting the whole round instead of recursing forever.`,
	});
}

/** Build the error for a syntactically invalid chunk name. */
export function invalidChunkNameError(name: string, planName?: string): PromptTemplateError {
	return new PromptTemplateError({
		code: "INVALID_CHUNK_NAME",
		chunkName: name,
		planName,
		message: `Invalid prompt template chunk name "${name}": use letters, numbers, "_", "-" or "." (no path separators).`,
	});
}

/** Wrap a storage read failure. */
export function chunkReadError(name: string, cause: unknown): PromptTemplateError {
	return new PromptTemplateError({
		code: "CHUNK_READ_FAILED",
		chunkName: name,
		message: `Failed to read prompt template chunk "${name}": ${errorMessage(cause)}`,
		cause,
	});
}

/** Build the error when the cross-process lock cannot be acquired in time. */
export function lockTimeoutError(key: string): PromptTemplateError {
	return new PromptTemplateError({
		code: "LOCK_TIMEOUT",
		message: `Timed out waiting for the cross-process template cache lock for key ${key}.`,
	});
}

/** Extract a human-readable message from an unknown thrown value. */
export function errorMessage(error: unknown): string {
	if (error instanceof Error) {
		return error.message;
	}
	return String(error);
}
