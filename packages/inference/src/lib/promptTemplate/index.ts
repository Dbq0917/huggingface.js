/**
 * Chunked customer-service prompt templates.
 *
 * Split a chat prompt into named chunks (system prompt, tool guide, per-round
 * key points, ...), reference chunks with `{{include:name}}` and render the plan
 * with {@link TemplateRenderer}. The pipeline provides incremental per-chunk
 * recompilation, next-render hot reload, fail-closed missing/cycle rejection,
 * self-healing shared disk cache and cross-process result reuse.
 */

export {
	PromptTemplateError,
	missingChunkError,
	cycleError,
	invalidChunkNameError,
	chunkReadError,
	lockTimeoutError,
	errorMessage,
} from "./errors.js";
export type { PromptTemplateErrorDetails } from "./errors.js";
export {
	isValidChunkName,
	extractIncludeMarkers,
	applyVariables,
	sha256Hex,
	canonicalJson,
	MAX_CHUNK_NAME_LENGTH,
} from "./names.js";
export { MemoryChunkStore, FileChunkStore } from "./store.js";
export type { TemplateChunkStore, FileChunkStoreOptions } from "./store.js";
export { ChunkCompiler } from "./compiler.js";
export type { ChunkCompilerMetrics } from "./compiler.js";
export {
	fingerprintFromParts,
	buildAdjacency,
	findCyclePath,
	validateGraph,
	assembleGraph,
	applyVariablesToTemplate,
} from "./graph.js";
export type { ValidatedGraph, AssembledTemplate, AssembledPart, ChunkHashDescriptor } from "./graph.js";
export { SharedAssemblyCache, MemoryAssemblyCache, CACHE_FORMAT, CACHE_VERSION } from "./cache.js";
export type { AssemblyCache, AssemblyCacheEntry, CacheEntryMeta, GetOrBuildCacheResult } from "./cache.js";
export { FileLock } from "./lock.js";
export type { FileLockOptions } from "./lock.js";
export { TemplateRenderer, CUSTOMER_SERVICE_PLAN, createCustomerServiceRenderer } from "./renderer.js";
export type { TemplateRendererOptions } from "./renderer.js";
export type {
	PromptTemplatePlan,
	PromptTemplateVariables,
	RenderPromptTemplateOptions,
	PromptTemplateRenderResult,
	PromptTemplateRenderPart,
	PromptTemplateCacheReport,
	CompiledChunk,
	IncludeMarker,
	TemplateChunkSource,
	PromptTemplateMetrics,
	CompileChunkEvent,
	CacheKeyEvent,
	CacheBuildEvent,
	CacheHealEvent,
	TryRenderResult,
	PromptTemplateErrorCode,
} from "./types.js";
