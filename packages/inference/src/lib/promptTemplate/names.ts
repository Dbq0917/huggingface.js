/**
 * Name validation, marker parsing, variable substitution and stable hashing.
 */

import { createHash } from "node:crypto";
import type { IncludeMarker, PromptTemplateVariables } from "./types.js";

/** Chunk names may contain Unicode letters/numbers plus safe filename chars. */
const CHUNK_NAME_PATTERN = /^[\p{L}\p{N}_.-]+$/u;

/** `{{include:chunk-name}}`, with optional whitespace around the name. */
const INCLUDE_MARKER_PATTERN = /\{\{\s*include:\s*([\p{L}\p{N}_.-]+)\s*\}\}/gu;

/** `{{variableName}}` placeholders; never matches `{{include:...}}`. */
const VARIABLE_PATTERN = /\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}/g;

/** Maximum accepted chunk name length. */
export const MAX_CHUNK_NAME_LENGTH = 128;

/** Return whether `name` is a safe, resolvable chunk name. */
export function isValidChunkName(name: string): boolean {
	if (!name || name.length > MAX_CHUNK_NAME_LENGTH) {
		return false;
	}
	if (name === "." || name === "..") {
		return false;
	}
	return CHUNK_NAME_PATTERN.test(name);
}

/** Extract every well-formed include marker from a chunk body. */
export function extractIncludeMarkers(body: string): IncludeMarker[] {
	const markers: IncludeMarker[] = [];
	for (const match of body.matchAll(INCLUDE_MARKER_PATTERN)) {
		const name = match[1];
		if (!name) {
			continue;
		}
		markers.push({ name, index: match.index ?? 0, raw: match[0] });
	}
	return markers;
}

/** Substitute `{{variable}}` markers; unknown markers are left untouched. */
export function applyVariables(body: string, variables: PromptTemplateVariables | undefined): string {
	if (!variables) {
		return body;
	}
	return body.replace(VARIABLE_PATTERN, (marker, key: string) => {
		if (!Object.prototype.hasOwnProperty.call(variables, key)) {
			return marker;
		}
		const value = variables[key];
		return value === null || value === undefined ? "" : String(value);
	});
}

/** sha256 hex digest of a UTF-8 string. */
export function sha256Hex(input: string): string {
	return createHash("sha256").update(input, "utf8").digest("hex");
}

/**
 * Deterministic JSON serialization: object keys are sorted recursively while
 * array order is preserved, so fingerprints/checksums are stable across
 * processes and insertion orders.
 */
export function canonicalJson(value: unknown): string {
	return JSON.stringify(sortCanonical(value));
}

function sortCanonical(value: unknown): unknown {
	if (Array.isArray(value)) {
		return value.map((item) => sortCanonical(item));
	}
	if (value !== null && typeof value === "object") {
		const record = value as Record<string, unknown>;
		const sorted: Record<string, unknown> = {};
		for (const key of Object.keys(record).sort()) {
			sorted[key] = sortCanonical(record[key]);
		}
		return sorted;
	}
	return value;
}
