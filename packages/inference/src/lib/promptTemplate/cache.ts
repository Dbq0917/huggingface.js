/**
 * Cross-process shared assembly cache.
 *
 * Each cache key is the graph fingerprint and maps to one JSON envelope file
 * written atomically (temp file + rename). Every read validates the envelope
 * shape, a checksum over the entry and the fingerprint; corrupt entries are
 * discarded (self-heal) and rebuilt by the caller. A per-key file lock makes
 * concurrent processes build the same key exactly once; double-checked reads
 * after acquiring the lock let waiting processes reuse the winner's result.
 */

import { randomBytes } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { FileLock, type FileLockOptions } from "./lock.js";
import { canonicalJson, sha256Hex } from "./names.js";
import type { AssembledTemplate, ChunkHashDescriptor } from "./graph.js";
import type { CacheHealEvent, PromptTemplateMetrics } from "./types.js";

/** Envelope format identifier. */
export const CACHE_FORMAT = "hf-prompt-template-assembly";
/** Envelope schema version. */
export const CACHE_VERSION = 1;

/** Serializable cache entry payload. */
export interface AssemblyCacheEntry {
	/** Fingerprint/key this entry belongs to. */
	readonly fingerprint: string;
	readonly planName: string;
	readonly roots: readonly string[];
	readonly separator: string;
	readonly chunks: readonly ChunkHashDescriptor[];
	/** The assembled template (includes resolved, variables not applied). */
	readonly assembly: AssembledTemplate;
	readonly createdAt: string;
	readonly builtByPid: number;
}

/** Metadata needed to validate and build an entry. */
export interface CacheEntryMeta {
	readonly planName: string;
	readonly roots: readonly string[];
	readonly separator: string;
	readonly chunks: readonly ChunkHashDescriptor[];
}

/** Result of a cache lookup-or-build. */
export interface GetOrBuildCacheResult {
	readonly entry: AssemblyCacheEntry;
	/** Where the entry came from. */
	readonly source: "memory" | "disk" | "built";
	/** Corrupt disk entries healed while serving this call. */
	readonly healed: number;
}

/** Cache abstraction implemented by the disk and in-memory stores. */
export interface AssemblyCache {
	getOrBuild(key: string, meta: CacheEntryMeta, build: () => AssembledTemplate): Promise<GetOrBuildCacheResult>;
}

interface CacheEnvelope {
	readonly format: string;
	readonly version: number;
	readonly key: string;
	readonly checksum: string;
	readonly entry: AssemblyCacheEntry;
}

interface DiskReadResult {
	readonly entry: AssemblyCacheEntry | null;
	readonly healed: number;
}

const RENAME_RETRY_CODES = new Set(["EPERM", "EBUSY", "EACCES"]);

/** File-backed shared cache with validation, self-healing and cross-process locks. */
export class SharedAssemblyCache implements AssemblyCache {
	private readonly memory = new Map<string, AssemblyCacheEntry>();

	constructor(
		private readonly cacheDir: string,
		private readonly metrics?: PromptTemplateMetrics,
		private readonly lockOptions: FileLockOptions = {},
	) {}

	/** Absolute cache directory. */
	get directory(): string {
		return this.cacheDir;
	}

	/** Path of the envelope file for a key. */
	entryPath(key: string): string {
		return join(this.cacheDir, `${key}.json`);
	}

	/** Clear the in-process L1 map (disk entries are untouched). */
	clearMemory(): void {
		this.memory.clear();
	}

	/** Look up or build the assembly for `key`. */
	async getOrBuild(key: string, meta: CacheEntryMeta, build: () => AssembledTemplate): Promise<GetOrBuildCacheResult> {
		const remembered = this.memory.get(key);
		if (remembered) {
			return { entry: remembered, source: "memory", healed: 0 };
		}

		const fastDisk = await this.readDisk(key);
		if (fastDisk.entry) {
			this.memory.set(key, fastDisk.entry);
			this.metrics?.onCacheHit?.({ key, source: "disk" });
			return { entry: fastDisk.entry, source: "disk", healed: fastDisk.healed };
		}

		let healed = fastDisk.healed;
		let lock: FileLock | null = null;
		try {
			lock = await FileLock.acquire(join(this.cacheDir, "locks"), key, this.lockOptions);
		} catch (error) {
			// Lock contention timeout must not break the round: build and write
			// atomically anyway; the rename is safe and content is deterministic.
			if (!(error instanceof Error) || error.name !== "PromptTemplateError") {
				throw error;
			}
		}

		try {
			if (lock) {
				const rememberedAgain = this.memory.get(key);
				if (rememberedAgain) {
					return { entry: rememberedAgain, source: "memory", healed };
				}
				const lockedDisk = await this.readDisk(key);
				healed += lockedDisk.healed;
				if (lockedDisk.entry) {
					this.memory.set(key, lockedDisk.entry);
					this.metrics?.onCacheHit?.({ key, source: "disk" });
					return { entry: lockedDisk.entry, source: "disk", healed };
				}
			}

			const assembly = build();
			const entry: AssemblyCacheEntry = {
				fingerprint: key,
				planName: meta.planName,
				roots: [...meta.roots],
				separator: meta.separator,
				chunks: meta.chunks.map((chunk) => ({ ...chunk })),
				assembly,
				createdAt: new Date().toISOString(),
				builtByPid: process.pid,
			};
			await this.writeEnvelope(key, entry);
			this.memory.set(key, entry);
			this.metrics?.onCacheBuild?.({ key, pid: process.pid });
			return { entry, source: "built", healed };
		} finally {
			await lock?.release();
		}
	}

	/** Read and validate one envelope; corrupt files are removed and counted as healed. */
	private async readDisk(key: string): Promise<DiskReadResult> {
		const file = this.entryPath(key);
		let raw: string;
		try {
			raw = await readFile(file, "utf8");
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "ENOENT") {
				return { entry: null, healed: 0 };
			}
			return this.heal(key, file, "unreadable");
		}

		let parsed: unknown;
		try {
			parsed = JSON.parse(raw);
		} catch {
			return this.heal(key, file, "invalid-json");
		}

		const envelope = parsed as Partial<CacheEnvelope> | null;
		if (
			!envelope ||
			typeof envelope !== "object" ||
			envelope.format !== CACHE_FORMAT ||
			envelope.version !== CACHE_VERSION ||
			typeof envelope.key !== "string" ||
			typeof envelope.checksum !== "string" ||
			!envelope.entry ||
			typeof envelope.entry !== "object"
		) {
			return this.heal(key, file, "schema-mismatch");
		}

		const entry = envelope.entry as AssemblyCacheEntry;
		const expectedChecksum = sha256Hex(canonicalJson(entry));
		if (envelope.checksum !== expectedChecksum) {
			return this.heal(key, file, "bad-checksum");
		}
		if (envelope.key !== key || entry.fingerprint !== key) {
			return this.heal(key, file, "key-mismatch");
		}

		return { entry, healed: 0 };
	}

	/** Report a corrupt entry, delete it so the next round starts clean, and count a heal. */
	private async heal(key: string, file: string, reason: CacheHealEvent["reason"]): Promise<DiskReadResult> {
		const event: CacheHealEvent = { key, file, reason };
		this.metrics?.onCacheHeal?.(event);
		await rm(file, { force: true }).catch(() => undefined);
		return { entry: null, healed: 1 };
	}

	/** Write the envelope via temp file + atomic rename with Windows-style retry. */
	private async writeEnvelope(key: string, entry: AssemblyCacheEntry): Promise<void> {
		await mkdir(this.cacheDir, { recursive: true });
		const envelope: CacheEnvelope = {
			format: CACHE_FORMAT,
			version: CACHE_VERSION,
			key,
			checksum: sha256Hex(canonicalJson(entry)),
			entry,
		};
		const target = this.entryPath(key);
		const temp = join(this.cacheDir, `.${key}.json.tmp-${process.pid}-${Date.now()}-${randomBytes(4).toString("hex")}`);
		await writeFile(temp, `${JSON.stringify(envelope, null, 2)}\n`, { mode: 0o600 });
		for (let attempt = 1; ; attempt += 1) {
			try {
				await rename(temp, target);
				return;
			} catch (error) {
				const code = (error as NodeJS.ErrnoException).code;
				if (!code || !RENAME_RETRY_CODES.has(code) || attempt >= 5) {
					await rm(temp, { force: true }).catch(() => undefined);
					throw error;
				}
				await new Promise<void>((resolve) => setTimeout(resolve, 120 * attempt));
			}
		}
	}
}

/** Process-local cache used when no shared cache directory is configured. */
export class MemoryAssemblyCache implements AssemblyCache {
	private readonly entries = new Map<string, AssemblyCacheEntry>();

	/** Look up or build in memory only. */
	async getOrBuild(key: string, meta: CacheEntryMeta, build: () => AssembledTemplate): Promise<GetOrBuildCacheResult> {
		const remembered = this.entries.get(key);
		if (remembered) {
			return { entry: remembered, source: "memory", healed: 0 };
		}
		const assembly = build();
		const entry: AssemblyCacheEntry = {
			fingerprint: key,
			planName: meta.planName,
			roots: [...meta.roots],
			separator: meta.separator,
			chunks: meta.chunks.map((chunk) => ({ ...chunk })),
			assembly,
			createdAt: new Date().toISOString(),
			builtByPid: process.pid,
		};
		this.entries.set(key, entry);
		return { entry, source: "built", healed: 0 };
	}
}
