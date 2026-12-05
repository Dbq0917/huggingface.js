/**
 * Chunk source stores.
 *
 * `MemoryChunkStore` is the programmatic/in-test source of truth.
 * `FileChunkStore` reads one UTF-8 file per chunk (`<name><extension>`,
 * default `.md`), so editing a chunk file is picked up on the next render via
 * content hashing without restarting the process.
 */

import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { chunkReadError, invalidChunkNameError } from "./errors.js";
import { isValidChunkName } from "./names.js";
import type { TemplateChunkSource } from "./types.js";

/** Something that can resolve a chunk name to its current raw body. */
export interface TemplateChunkStore {
	/** Return the current chunk, or `null` when no chunk with that name exists. */
	read(name: string): Promise<TemplateChunkSource | null>;
}

/** In-memory chunk store with explicit set/delete for tests and embedders. */
export class MemoryChunkStore implements TemplateChunkStore {
	private readonly bodies = new Map<string, string>();
	private readonly revisions = new Map<string, number>();

	/** Insert or replace a chunk body and bump its revision. */
	set(name: string, body: string): this {
		if (!isValidChunkName(name)) {
			throw invalidChunkNameError(name);
		}
		this.bodies.set(name, body);
		this.revisions.set(name, (this.revisions.get(name) ?? 0) + 1);
		return this;
	}

	/** Remove a chunk; returns whether it existed. */
	delete(name: string): boolean {
		this.revisions.delete(name);
		return this.bodies.delete(name);
	}

	/** Whether a chunk with the given name is currently stored. */
	has(name: string): boolean {
		return this.bodies.has(name);
	}

	/** All stored chunk names in insertion order. */
	names(): string[] {
		return [...this.bodies.keys()];
	}

	/** Read the current chunk as a source record. */
	async read(name: string): Promise<TemplateChunkSource | null> {
		const body = this.bodies.get(name);
		if (body === undefined) {
			return null;
		}
		return { name, body, revision: String(this.revisions.get(name) ?? 1) };
	}
}

/** Options for {@link FileChunkStore}. */
export interface FileChunkStoreOptions {
	/** File extension appended to chunk names. Defaults to `.md`. */
	readonly extension?: string;
}

/**
 * File-backed chunk store: chunk `name` maps to `<rootDir>/<name><extension>`.
 *
 * Reads happen on every render, and the compiler compares content hashes, so a
 * file edit takes effect on the next render with no watcher and no restart.
 */
export class FileChunkStore implements TemplateChunkStore {
	private readonly extension: string;

	constructor(
		private readonly rootDir: string,
		options: FileChunkStoreOptions = {},
	) {
		const extension = options.extension ?? ".md";
		this.extension = extension.startsWith(".") ? extension : `.${extension}`;
	}

	/** Directory containing the chunk files. */
	get directory(): string {
		return this.rootDir;
	}

	/** Resolve the absolute file path for a chunk name. */
	resolveFile(name: string): string {
		return join(this.rootDir, `${name}${this.extension}`);
	}

	/** Read a chunk file; missing files resolve to `null`. */
	async read(name: string): Promise<TemplateChunkSource | null> {
		if (!isValidChunkName(name)) {
			throw invalidChunkNameError(name);
		}
		const file = this.resolveFile(name);
		try {
			const body = await readFile(file, "utf8");
			return { name, body };
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "ENOENT") {
				return null;
			}
			throw chunkReadError(name, error);
		}
	}
}
