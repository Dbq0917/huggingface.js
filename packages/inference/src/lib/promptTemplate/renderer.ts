/**
 * TemplateRenderer: the orchestration entry point for chunked chat prompts.
 *
 * Each render:
 * 1. Loads the reachable chunk graph through the store and compiles only chunks
 *    whose content hash changed (incremental per-chunk compilation).
 * 2. Validates the whole graph up front (missing names, cycles) and rejects the
 *    entire round on any problem — no partial prompt is ever returned.
 * 3. Computes the graph fingerprint and reuses the shared cross-process assembly
 *    cache (with self-healing validation) or builds the assembly once.
 * 4. Applies per-round variables and returns the complete prompt.
 *
 * File-backed stores pick up edited chunk files on the next render because change
 * detection is content-hash based; no process restart or watcher is required.
 */

import { ChunkCompiler } from "./compiler.js";
import {
	assembleGraph,
	buildAdjacency,
	fingerprintFromParts,
	applyVariablesToTemplate,
	validateGraph,
	type ValidatedGraph,
} from "./graph.js";
import { isValidChunkName } from "./names.js";
import { MemoryAssemblyCache, SharedAssemblyCache, type AssemblyCache } from "./cache.js";
import type { FileLockOptions } from "./lock.js";
import { FileChunkStore } from "./store.js";
import type { TemplateChunkStore } from "./store.js";
import type {
	CompiledChunk,
	PromptTemplateMetrics,
	PromptTemplatePlan,
	PromptTemplateRenderResult,
	RenderPromptTemplateOptions,
	TryRenderResult,
} from "./types.js";
import { invalidChunkNameError, missingChunkError, PromptTemplateError } from "./errors.js";

/** The canonical customer-service template plan: system prompt, tool guide, round points. */
export const CUSTOMER_SERVICE_PLAN: PromptTemplatePlan = {
	name: "customer-service",
	chunks: ["system", "tool-guide", "round-points"],
	separator: "\n\n",
};

/** Options for constructing a {@link TemplateRenderer}. */
export interface TemplateRendererOptions {
	/** Source of chunk raw bodies. */
	readonly store: TemplateChunkStore;
	/**
	 * Directory for the shared cross-process assembly cache. When omitted the
	 * renderer uses a process-local in-memory cache.
	 */
	readonly cacheDir?: string;
	/** Inject a custom cache (overrides `cacheDir`). */
	readonly cache?: AssemblyCache;
	/** Inject a custom chunk compiler (e.g. to share state across renderers). */
	readonly compiler?: ChunkCompiler;
	/** Observability hooks. */
	readonly metrics?: PromptTemplateMetrics;
	/** Default separator between root chunks. Defaults to two newlines. */
	readonly separator?: string;
	/** Lock tuning for the shared disk cache. */
	readonly lock?: FileLockOptions;
}

/** Render chunked prompt templates with incremental compilation and shared caching. */
export class TemplateRenderer {
	private readonly store: TemplateChunkStore;
	private readonly compiler: ChunkCompiler;
	private readonly cache: AssemblyCache;
	private readonly defaultSeparator: string;

	constructor(options: TemplateRendererOptions) {
		this.store = options.store;
		this.compiler = options.compiler ?? new ChunkCompiler(options.metrics);
		this.cache =
			options.cache ??
			(options.cacheDir
				? new SharedAssemblyCache(options.cacheDir, options.metrics, options.lock)
				: new MemoryAssemblyCache());
		this.defaultSeparator = options.separator ?? "\n\n";
	}

	/** The underlying per-chunk compiler (for inspection/tests). */
	get chunkCompiler(): ChunkCompiler {
		return this.compiler;
	}

	/**
	 * Render a plan into a complete prompt.
	 *
	 * Throws {@link PromptTemplateError} with code `CHUNK_NOT_FOUND` or
	 * `CIRCULAR_REFERENCE` (among others) and never returns a partial string.
	 */
	async render(
		plan: PromptTemplatePlan,
		options: RenderPromptTemplateOptions = {},
	): Promise<PromptTemplateRenderResult> {
		const separator = options.separator ?? plan.separator ?? this.defaultSeparator;
		const { graph, recompiled } = await this.loadGraph(plan);

		const chunkDescriptors = [...graph.chunks.values()].map((chunk) => ({
			name: chunk.name,
			hash: chunk.contentHash,
		}));
		const fingerprint = fingerprintFromParts(plan.name, plan.chunks, separator, chunkDescriptors);
		const cacheResult = await this.cache.getOrBuild(
			fingerprint,
			{ planName: plan.name, roots: [...plan.chunks], separator, chunks: chunkDescriptors },
			() => assembleGraph(graph, separator),
		);

		const assembled = cacheResult.entry.assembly;
		const withVariables = applyVariablesToTemplate(assembled, options.variables);
		return {
			text: withVariables.text,
			parts: withVariables.parts,
			fingerprint,
			usedChunks: assembled.usedChunks,
			recompiled,
			cache: {
				hit: cacheResult.source !== "built",
				source: cacheResult.source,
				healed: cacheResult.healed,
			},
		};
	}

	/**
	 * Non-throwing variant: returns a tagged result so callers can branch on
	 * validation failures without try/catch around the model call.
	 */
	async tryRender(plan: PromptTemplatePlan, options: RenderPromptTemplateOptions = {}): Promise<TryRenderResult> {
		try {
			return { ok: true, result: await this.render(plan, options) };
		} catch (error) {
			if (error instanceof PromptTemplateError) {
				return { ok: false, error };
			}
			throw error;
		}
	}

	/** Load every reachable chunk, compile changed ones and validate the graph. */
	private async loadGraph(plan: PromptTemplatePlan): Promise<{ graph: ValidatedGraph; recompiled: string[] }> {
		const chunks = new Map<string, CompiledChunk>();
		const recompiled: string[] = [];
		const queue: Array<{ name: string; referencedBy?: string }> = plan.chunks.map((name) => ({ name }));
		const queued = new Set<string>();
		for (const root of plan.chunks) {
			queued.add(root);
		}

		while (queue.length > 0) {
			const item = queue.shift();
			if (!item) {
				break;
			}
			const { name, referencedBy } = item;
			if (chunks.has(name)) {
				continue;
			}
			if (!isValidChunkName(name)) {
				throw invalidChunkNameError(name, plan.name);
			}

			const source = await this.store.read(name);
			if (!source) {
				throw missingChunkError({ name, referencedBy, planName: plan.name });
			}

			const previousSeq = this.compiler.get(name)?.compileSeq ?? 0;
			const compiled = this.compiler.compile(source);
			if (compiled.compileSeq !== previousSeq) {
				recompiled.push(name);
			}
			chunks.set(name, compiled);

			for (const reference of compiled.references) {
				if (!queued.has(reference) && !chunks.has(reference)) {
					queued.add(reference);
					queue.push({ name: reference, referencedBy: name });
				}
			}
		}

		const graph: ValidatedGraph = { plan, chunks, adjacency: buildAdjacency(chunks) };
		validateGraph(graph);
		return { graph, recompiled };
	}
}
/**
 * Build a renderer for the canonical customer-service chunk directory.
 *
 * The directory is expected to contain `system.md`, `tool-guide.md` and
 * `round-points.md` (plus any chunks they include by name).
 */
export function createCustomerServiceRenderer(options: {
	readonly templatesDir: string;
	readonly cacheDir?: string;
	readonly cache?: AssemblyCache;
	readonly compiler?: ChunkCompiler;
	readonly metrics?: PromptTemplateMetrics;
	readonly separator?: string;
	readonly lock?: FileLockOptions;
}): TemplateRenderer {
	const store = new FileChunkStore(options.templatesDir);
	return new TemplateRenderer({
		store,
		cacheDir: options.cacheDir,
		cache: options.cache,
		compiler: options.compiler,
		metrics: options.metrics,
		separator: options.separator,
		lock: options.lock,
	});
}
