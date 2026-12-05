import type { AccumulatedToolCall, PrefixMismatchError } from "./types.js";
import { PrefixMismatchError as PrefixMismatchErrorClass, ToolCallArgumentsError } from "./types.js";

/**
 * Append-only accumulator for one streaming channel.
 *
 * Per the chat-completion streaming protocol, each `delta.content` and each
 * `tool_calls[].function.arguments` fragment is an incremental piece of the
 * field, so the correct merge is a single ordered concatenation grouped by
 * `tool_calls[].index`. Re-delivery of an earlier prefix after a reconnect or
 * provider failover is handled by {@link PrefixAlignmentGate}, which compares
 * the reopened attempt against the committed checkpoint and skips the replayed
 * prefix instead of concatenating it again.
 */
export class CumulativeTextAccumulator {
	private value_ = "";

	get value(): string {
		return this.value_;
	}

	/** Append one incremental fragment and return it (empty for empty input). */
	push(fragment: string | undefined | null): string {
		const next = fragment ?? "";
		if (next.length === 0) {
			return "";
		}
		this.value_ += next;
		return next;
	}
}

export type PrefixGateMode = "align" | "passthrough";

/**
 * Streaming prefix gate for a reopened stream.
 *
 * `committed` is the text already shown and checkpointed before this attempt.
 * `observe(attemptText)` is fed the canonical cumulative text produced by the
 * current attempt. While the incoming stream re-emits the committed prefix
 * from offset 0, the gate releases nothing (the user has already seen it).
 * Once the whole committed prefix matches, only the aligned suffix is released
 * as new text. If the incoming stream diverges before covering the committed
 * prefix (for example a different provider rephrasing the opening), the gate
 * throws {@link PrefixMismatchError} at the divergence point so the caller can
 * stop at the breakpoint instead of concatenating incompatible text.
 *
 * In `"passthrough"` mode (backend honors a cursor and sends only the
 * continuation), every growth of `attemptText` is released directly.
 */
export class PrefixAlignmentGate {
	private matched = 0;
	private releasedLength = 0;
	private mismatch: PrefixMismatchError | null = null;

	constructor(
		private readonly committed: string,
		private readonly mode: PrefixGateMode = "align",
		private readonly context: { sessionId?: string; messageId?: string } = {},
	) {}

	observe(attemptText: string): string {
		if (this.mode === "passthrough") {
			const addition = attemptText.slice(this.releasedLength);
			this.releasedLength = attemptText.length;
			return addition;
		}
		if (this.mismatch) {
			throw this.mismatch;
		}

		while (
			this.matched < attemptText.length &&
			this.matched < this.committed.length &&
			attemptText[this.matched] === this.committed[this.matched]
		) {
			this.matched += 1;
		}

		if (this.matched < this.committed.length && this.matched < attemptText.length) {
			this.mismatch = new PrefixMismatchErrorClass({
				sessionId: this.context.sessionId ?? "unknown",
				messageId: this.context.messageId ?? "unknown",
				mismatchIndex: this.matched,
				committedPrefix: this.committed.slice(0, this.matched + 1),
				incomingPrefix: attemptText.slice(0, this.matched + 1),
			});
			throw this.mismatch;
		}

		if (this.matched === this.committed.length) {
			// The committed prefix is fully replayed (or there was no committed
			// text): release only the suffix beyond it.
			const releaseStart = Math.max(this.releasedLength, this.committed.length);
			const release = attemptText.slice(releaseStart);
			this.releasedLength = attemptText.length;
			return release;
		}

		// The incoming text is still a prefix of the committed text: hold it.
		return "";
	}

	/** Number of leading characters confirmed equal to the committed prefix. */
	get matchedLength(): number {
		return this.matched;
	}
}

/**
 * One resumable text channel (assistant content or a tool-call argument):
 * normalizes delta fragments (incremental vs cumulative) and then gates the
 * canonical attempt text against the committed string for reconnect /
 * provider-failover alignment.
 */
export class ResumableTextChannel {
	private readonly accumulator = new CumulativeTextAccumulator();
	private readonly gate: PrefixAlignmentGate;

	constructor(committedArguments: string, mode: PrefixGateMode, context?: { sessionId?: string; messageId?: string }) {
		this.gate = new PrefixAlignmentGate(committedArguments, mode, context);
	}

	/** Feed one raw delta fragment; return the committed-new characters. */
	push(fragment: string | undefined | null): string {
		this.accumulator.push(fragment);
		return this.gate.observe(this.accumulator.value);
	}

	get attemptArguments(): string {
		return this.accumulator.value;
	}

	get attemptText(): string {
		return this.accumulator.value;
	}
}

/** @deprecated Use {@link ResumableTextChannel}; retained as a descriptive alias. */
export class ToolCallArgumentChannel extends ResumableTextChannel {}

export interface ToolCallDeltaFragment {
	index?: number;
	id?: string | null;
	type?: string | null;
	function?: {
		name?: string | null;
		arguments?: string | null;
	} | null;
}

/**
 * Merge the `tool_calls` deltas of one complete stream attempt into ordered
 * accumulated tool calls. Deltas are grouped by `index` (the protocol key),
 * `id`/`type`/`name` are recorded once, and argument fragments are concatenated
 * exactly once with cumulative-snapshot normalization.
 */
export function accumulateToolCallDeltas(
	chunks: Iterable<{ choices?: Array<{ index?: number; delta?: { tool_calls?: ToolCallDeltaFragment[] } }> }>,
): AccumulatedToolCall[] {
	const records = new Map<number, AccumulatedToolCall>();
	const accumulators = new Map<number, CumulativeTextAccumulator>();

	for (const chunk of chunks) {
		for (const choice of chunk.choices ?? []) {
			for (const deltaToolCall of choice.delta?.tool_calls ?? []) {
				const index = deltaToolCall.index ?? choice.index ?? 0;
				let record = records.get(index);
				if (!record) {
					record = { index, arguments: "", argumentsComplete: false };
					records.set(index, record);
					accumulators.set(index, new CumulativeTextAccumulator());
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
				const accumulator = accumulators.get(index);
				if (accumulator) {
					accumulator.push(deltaToolCall.function?.arguments);
					record.arguments = accumulator.value;
				}
			}
		}
	}

	return [...records.values()]
		.sort((a, b) => a.index - b.index)
		.map((record) => {
			const parsed = parseToolCallArguments(record.arguments);
			if (parsed.ok) {
				record.parsedArguments = parsed.value;
				record.argumentsComplete = true;
			}
			return record;
		});
}

export type ToolCallArgumentsParseResult = { ok: true; value: unknown } | { ok: false; error: SyntaxError };

/** Parse accumulated tool-call arguments, reporting malformed JSON instead of executing it. */
export function parseToolCallArguments(rawArguments: string): ToolCallArgumentsParseResult {
	const trimmed = rawArguments.trim();
	if (trimmed.length === 0) {
		return { ok: true, value: {} };
	}
	try {
		return { ok: true, value: JSON.parse(trimmed) as unknown };
	} catch (error) {
		return { ok: false, error: error instanceof SyntaxError ? error : new SyntaxError(String(error)) };
	}
}

/**
 * Validate every accumulated tool call after a stream ends. Throws
 * {@link ToolCallArgumentsError} on the first index whose arguments are not
 * valid JSON, so a doubled/half JSON payload is never handed to a tool.
 */
export function assertToolCallArguments(toolCalls: AccumulatedToolCall[]): void {
	for (const toolCall of toolCalls) {
		const result = parseToolCallArguments(toolCall.arguments);
		if (!result.ok) {
			throw new ToolCallArgumentsError(toolCall.index, toolCall.arguments, result.error);
		}
		if (result.ok) {
			toolCall.parsedArguments = result.value;
			toolCall.argumentsComplete = true;
		}
	}
}

/**
 * One-shot alignment of a complete restarted stream against committed text.
 * Returns the suffix that is genuinely new; throws {@link PrefixMismatchError}
 * when the prefixes cannot be reconciled. Convenience for tests and adapters.
 */
export function alignRestartedText(
	committedText: string,
	incomingText: string,
	context?: { sessionId?: string; messageId?: string },
): { accepted: string; skippedPrefixLength: number } {
	const gate = new PrefixAlignmentGate(committedText, "align", context);
	const accepted = gate.observe(incomingText);
	return { accepted, skippedPrefixLength: gate.matchedLength };
}
