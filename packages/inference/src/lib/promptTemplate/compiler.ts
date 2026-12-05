/**
 * Per-chunk incremental compiler.
 *
 * Compilation of one chunk is just parsing its include markers and hashing its
 * body. Compiled entries are memoized by content hash: an unchanged chunk is
 * served from the cache and only the edited chunk is recompiled.
 */

import { extractIncludeMarkers, sha256Hex } from "./names.js";
import type { CompileChunkEvent, CompiledChunk, PromptTemplateMetrics, TemplateChunkSource } from "./types.js";

/** Listener shape used by the compiler for compile observability. */
export type ChunkCompilerMetrics = Pick<PromptTemplateMetrics, "onCompileChunk">;

/** Memoizing compiler for individual template chunks. */
export class ChunkCompiler {
	private readonly entries = new Map<string, CompiledChunk>();
	private compileCounter = 0;

	constructor(private readonly metrics?: ChunkCompilerMetrics) {}

	/** Number of chunks currently held in the in-memory compiled cache. */
	get size(): number {
		return this.entries.size;
	}

	/** Return the cached compilation for a name, if present. */
	get(name: string): CompiledChunk | undefined {
		return this.entries.get(name);
	}

	/** Drop all cached compilations (useful in tests). */
	reset(): void {
		this.entries.clear();
		this.compileCounter = 0;
	}

	/**
	 * Compile a chunk source.
	 *
	 * When the body hash matches the cached entry, the cached compilation is
	 * returned and no parsing happens. Otherwise only this chunk is recompiled
	 * and its entry is replaced.
	 */
	compile(source: TemplateChunkSource): CompiledChunk {
		const contentHash = sha256Hex(source.body);
		const previous = this.entries.get(source.name);
		if (previous && previous.contentHash === contentHash) {
			const event: CompileChunkEvent = {
				name: source.name,
				contentHash,
				recompiled: false,
				compileSeq: previous.compileSeq,
			};
			this.metrics?.onCompileChunk?.(event);
			return previous;
		}

		const includeMarkers = extractIncludeMarkers(source.body);
		const compiled: CompiledChunk = {
			name: source.name,
			contentHash,
			body: source.body,
			references: includeMarkers.map((marker) => marker.name),
			includeMarkers,
			compileSeq: (this.compileCounter += 1),
			compiledAt: Date.now(),
		};
		this.entries.set(source.name, compiled);
		const event: CompileChunkEvent = {
			name: source.name,
			contentHash,
			recompiled: true,
			compileSeq: compiled.compileSeq,
		};
		this.metrics?.onCompileChunk?.(event);
		return compiled;
	}
}
