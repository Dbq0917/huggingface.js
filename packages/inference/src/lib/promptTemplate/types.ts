/**
 * Public types for the chunked customer-service prompt template pipeline.
 *
 * A chat prompt is split into purpose-made chunks (system prompt, tool guide,
 * per-round key points, ...) that are addressed by name and assembled in plan
 * order. Chunks may include other chunks through `{{include:name}}` markers.
 */

import type { PromptTemplateError } from "./errors.js";

/** Codes used by {@link PromptTemplateError}. */
export type PromptTemplateErrorCode =
	| "CHUNK_NOT_FOUND"
	| "CIRCULAR_REFERENCE"
	| "INVALID_CHUNK_NAME"
	| "CHUNK_READ_FAILED"
	| "LOCK_TIMEOUT"
	| "ASSEMBLY_FAILED";

/** A chunk as stored by a {@link TemplateChunkStore}. */
export interface TemplateChunkSource {
	/** Stable chunk name used in plans and include markers. */
	readonly name: string;
	/** Raw template body, possibly containing include and variable markers. */
	readonly body: string;
	/** Optional opaque revision (for stores that track versions). */
	readonly revision?: string;
}

/** A direct include marker found inside a chunk body. */
export interface IncludeMarker {
	/** Name of the referenced chunk. */
	readonly name: string;
	/** Character offset of the marker start in the raw body. */
	readonly index: number;
	/** Full matched marker text. */
	readonly raw: string;
}

/** A chunk after its own incremental compilation (parse + content hash). */
export interface CompiledChunk {
	readonly name: string;
	/** sha256 of the raw body this compilation was produced from. */
	readonly contentHash: string;
	/** The unchanged raw body. */
	readonly body: string;
	/** Directly referenced chunk names in marker order. */
	readonly references: readonly string[];
	/** Parsed include markers with locations. */
	readonly includeMarkers: readonly IncludeMarker[];
	/** Monotonic sequence number, incremented only when the chunk is recompiled. */
	readonly compileSeq: number;
	readonly compiledAt: number;
}

/** Ordered assembly recipe for one chat template (e.g. the customer-service plan). */
export interface PromptTemplatePlan {
	/** Plan identifier, also part of the cache fingerprint. */
	readonly name: string;
	/** Root chunk names assembled in order. */
	readonly chunks: readonly string[];
	/** Separator inserted between expanded root chunks. Defaults to two newlines. */
	readonly separator?: string;
}

/** Per-round variables substituted after assembly (`{{name}}` markers). */
export type PromptTemplateVariables = Readonly<Record<string, string | number | boolean | null | undefined>>;

/** Options for a single render. */
export interface RenderPromptTemplateOptions {
	/** Values for `{{variable}}` placeholders. */
	readonly variables?: PromptTemplateVariables;
	/** Override the plan separator for this render. */
	readonly separator?: string;
}

/** One expanded root part of a rendered prompt. */
export interface PromptTemplateRenderPart {
	readonly name: string;
	/** Expanded text of this root subtree with includes inlined and variables applied. */
	readonly text: string;
	/** Chunk names visited while expanding this root, in preorder traversal. */
	readonly tree: readonly string[];
	/** Position of the root in the plan (0-based). */
	readonly rootIndex: number;
}

/** Cache behavior observed for one render. */
export interface PromptTemplateCacheReport {
	/** Whether the assembled result came from a cache rather than a fresh build. */
	readonly hit: boolean;
	/** Where the result was served from. */
	readonly source: "memory" | "disk" | "built";
	/** Number of corrupt cache entries healed during this render. */
	readonly healed: number;
}

/** Fully assembled prompt returned by {@link TemplateRenderer.render}. */
export interface PromptTemplateRenderResult {
	/** The complete prompt ready for the model call. Never partial on success. */
	readonly text: string;
	/** Expanded root parts in plan order. */
	readonly parts: readonly PromptTemplateRenderPart[];
	/** Stable fingerprint of the whole reachable chunk graph. */
	readonly fingerprint: string;
	/** Every chunk used, in first-seen expansion order. */
	readonly usedChunks: readonly string[];
	/** Chunk names recompiled during this render because their content changed. */
	readonly recompiled: readonly string[];
	/** Cache outcome for this render. */
	readonly cache: PromptTemplateCacheReport;
}

/** Event emitted whenever a chunk compilation is attempted. */
export interface CompileChunkEvent {
	readonly name: string;
	readonly contentHash: string;
	/** True only when the chunk body changed and the chunk was recompiled. */
	readonly recompiled: boolean;
	readonly compileSeq: number;
}

/** Event emitted on a cache hit. */
export interface CacheKeyEvent {
	readonly key: string;
	readonly source: "memory" | "disk";
}

/** Event emitted when a fresh assembly is built and written to the shared cache. */
export interface CacheBuildEvent {
	readonly key: string;
	readonly pid: number;
}

/** Event emitted when a corrupt shared cache entry is discarded and rebuilt. */
export interface CacheHealEvent {
	readonly key: string;
	readonly file: string;
	readonly reason: "invalid-json" | "bad-checksum" | "schema-mismatch" | "key-mismatch" | "unreadable";
}

/** Observability hooks for compilation and cache behavior. */
export interface PromptTemplateMetrics {
	readonly onCompileChunk?: (event: CompileChunkEvent) => void;
	readonly onCacheHit?: (event: CacheKeyEvent) => void;
	readonly onCacheBuild?: (event: CacheBuildEvent) => void;
	readonly onCacheHeal?: (event: CacheHealEvent) => void;
}

/** Result of the non-throwing {@link TemplateRenderer.tryRender}. */
export type TryRenderResult =
	| { readonly ok: true; readonly result: PromptTemplateRenderResult }
	| { readonly ok: false; readonly error: PromptTemplateError };
