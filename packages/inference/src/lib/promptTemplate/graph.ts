/**
 * Dependency graph validation and deterministic expansion.
 *
 * The whole reachable graph is validated (missing names and cycles) before any
 * text is assembled, so a bad chunk name or an include cycle rejects the full
 * round instead of producing a half-built prompt.
 */

import { cycleError, missingChunkError } from "./errors.js";
import { applyVariables, canonicalJson, sha256Hex } from "./names.js";
import type { CompiledChunk, PromptTemplatePlan, PromptTemplateRenderPart, PromptTemplateVariables } from "./types.js";

/** A fully validated, ready-to-expand chunk graph. */
export interface ValidatedGraph {
	readonly plan: PromptTemplatePlan;
	/** Every reachable compiled chunk keyed by name. */
	readonly chunks: Map<string, CompiledChunk>;
	/** Direct reference adjacency (marker order preserved). */
	readonly adjacency: Map<string, readonly string[]>;
}

/** The assembled (includes resolved, variables not yet applied) template. */
export interface AssembledTemplate {
	readonly fingerprint: string;
	readonly separator: string;
	readonly text: string;
	readonly parts: AssembledPart[];
	readonly usedChunks: string[];
}

/** One expanded root part before variable substitution. */
export interface AssembledPart {
	readonly name: string;
	readonly text: string;
	readonly tree: string[];
	readonly rootIndex: number;
}

/** Content descriptor used for fingerprints and cache keys. */
export interface ChunkHashDescriptor {
	readonly name: string;
	readonly hash: string;
}

/**
 * Compute the stable fingerprint of a plan plus every reachable chunk hash.
 *
 * The fingerprint changes iff the plan, its root order, the separator or any
 * reachable chunk body changes, which is exactly the cache invalidation key.
 */
export function fingerprintFromParts(
	planName: string,
	roots: readonly string[],
	separator: string,
	chunks: readonly ChunkHashDescriptor[],
): string {
	const sortedChunks = [...chunks]
		.map((chunk) => [chunk.name, chunk.hash] as const)
		.sort((left, right) => (left[0] < right[0] ? -1 : left[0] > right[0] ? 1 : 0));
	const payload = {
		format: "hf-prompt-template-fingerprint",
		version: 1,
		plan: planName,
		roots: [...roots],
		separator,
		chunks: sortedChunks,
	};
	return sha256Hex(canonicalJson(payload));
}

/** Build the reference adjacency map from compiled chunks. */
export function buildAdjacency(chunks: ReadonlyMap<string, CompiledChunk>): Map<string, readonly string[]> {
	const adjacency = new Map<string, readonly string[]>();
	for (const [name, chunk] of chunks) {
		adjacency.set(name, [...chunk.references]);
	}
	return adjacency;
}

/**
 * Iterative-color DFS cycle detection.
 *
 * Returns the cycle path with the start node repeated at the end
 * (e.g. `["a", "b", "a"]`), or `null` when the graph is acyclic.
 */
export function findCyclePath(adjacency: ReadonlyMap<string, readonly string[]>): string[] | null {
	const color = new Map<string, 0 | 1 | 2>();
	const stack: string[] = [];
	const stackIndex = new Map<string, number>();

	const visit = (node: string): string[] | null => {
		color.set(node, 1);
		stackIndex.set(node, stack.length);
		stack.push(node);
		for (const next of adjacency.get(node) ?? []) {
			const state = color.get(next) ?? 0;
			if (state === 0) {
				const cycle = visit(next);
				if (cycle) {
					return cycle;
				}
			} else if (state === 1) {
				const index = stackIndex.get(next) ?? 0;
				return [...stack.slice(index), next];
			}
		}
		stack.pop();
		stackIndex.delete(node);
		color.set(node, 2);
		return null;
	};

	for (const node of adjacency.keys()) {
		if ((color.get(node) ?? 0) === 0) {
			const cycle = visit(node);
			if (cycle) {
				return cycle;
			}
		}
	}
	return null;
}

/** Validate a loaded graph: every reference resolves and the graph is acyclic. */
export function validateGraph(graph: ValidatedGraph): void {
	for (const [name, references] of graph.adjacency) {
		for (const reference of references) {
			if (!graph.chunks.has(reference)) {
				throw missingChunkError({ name: reference, referencedBy: name, planName: graph.plan.name });
			}
		}
	}
	const cycle = findCyclePath(graph.adjacency);
	if (cycle) {
		throw cycleError(cycle, graph.plan.name);
	}
}

/**
 * Expand a validated graph into the final assembled template.
 *
 * Validation has already run, so this cannot hit a missing chunk or cycle;
 * the in-expansion path check is defense in depth against direct callers.
 */
export function assembleGraph(graph: ValidatedGraph, separator: string): AssembledTemplate {
	const parts: AssembledPart[] = graph.plan.chunks.map((rootName, rootIndex) => {
		const tree: string[] = [];
		const text = expandChunk(rootName, graph.chunks, [], tree);
		return { name: rootName, text, tree, rootIndex };
	});
	const usedChunks: string[] = [];
	for (const part of parts) {
		for (const name of part.tree) {
			if (!usedChunks.includes(name)) {
				usedChunks.push(name);
			}
		}
	}
	const fingerprint = fingerprintFromParts(
		graph.plan.name,
		graph.plan.chunks,
		separator,
		[...graph.chunks.values()].map((chunk) => ({ name: chunk.name, hash: chunk.contentHash })),
	);
	return {
		fingerprint,
		separator,
		text: parts.map((part) => part.text).join(separator),
		parts,
		usedChunks,
	};
}

/** Apply per-round variables to an assembled template's text and parts. */
export function applyVariablesToTemplate(
	template: AssembledTemplate,
	variables: PromptTemplateVariables | undefined,
): { text: string; parts: PromptTemplateRenderPart[] } {
	return {
		text: applyVariables(template.text, variables),
		parts: template.parts.map((part) => ({
			name: part.name,
			text: applyVariables(part.text, variables),
			tree: [...part.tree],
			rootIndex: part.rootIndex,
		})),
	};
}

function expandChunk(
	name: string,
	chunks: ReadonlyMap<string, CompiledChunk>,
	path: readonly string[],
	tree: string[],
): string {
	if (path.includes(name)) {
		throw cycleError([...path, name]);
	}
	const chunk = chunks.get(name);
	if (!chunk) {
		throw missingChunkError({ name });
	}
	tree.push(name);
	const nextPath = [...path, name];
	let output = "";
	let cursor = 0;
	for (const marker of chunk.includeMarkers) {
		output += chunk.body.slice(cursor, marker.index);
		output += expandChunk(marker.name, chunks, nextPath, tree);
		cursor = marker.index + marker.raw.length;
	}
	output += chunk.body.slice(cursor);
	return output;
}
