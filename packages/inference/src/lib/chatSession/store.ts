import type { ChatSessionCheckpoint, ChatSessionStore, KeyValueStorage } from "./types.js";

const STORAGE_PREFIX = "hf-inference:chat-session:v1:";
const INDEX_PREFIX = `${STORAGE_PREFIX}index:`;

function checkpointKey(sessionId: string, messageId: string): string {
	return `${STORAGE_PREFIX}cp:${sessionId}:${messageId}`;
}

function indexKey(sessionId: string): string {
	return `${INDEX_PREFIX}${sessionId}`;
}

/** In-memory store used by Node, SSR and tests. Shared instances simulate tabs. */
export class MemoryChatSessionStore implements ChatSessionStore {
	private readonly checkpoints = new Map<string, ChatSessionCheckpoint>();
	private readonly indexes = new Map<string, string[]>();

	private key(sessionId: string, messageId: string): string {
		return `${sessionId}\u0000${messageId}`;
	}

	async load(sessionId: string, messageId: string): Promise<ChatSessionCheckpoint | null> {
		return this.checkpoints.get(this.key(sessionId, messageId)) ?? null;
	}

	async loadLatest(sessionId: string): Promise<ChatSessionCheckpoint | null> {
		const messageIds = this.indexes.get(sessionId) ?? [];
		let latest: ChatSessionCheckpoint | null = null;
		for (const messageId of messageIds) {
			const checkpoint = this.checkpoints.get(this.key(sessionId, messageId));
			if (checkpoint && (!latest || checkpoint.updatedAt >= latest.updatedAt)) {
				latest = checkpoint;
			}
		}
		return latest;
	}

	async save(checkpoint: ChatSessionCheckpoint): Promise<void> {
		this.checkpoints.set(this.key(checkpoint.sessionId, checkpoint.messageId), structuredCloneSafe(checkpoint));
		const messageIds = this.indexes.get(checkpoint.sessionId) ?? [];
		if (!messageIds.includes(checkpoint.messageId)) {
			messageIds.push(checkpoint.messageId);
			this.indexes.set(checkpoint.sessionId, messageIds);
		}
	}

	async remove(sessionId: string, messageId: string): Promise<void> {
		this.checkpoints.delete(this.key(sessionId, messageId));
		const messageIds = (this.indexes.get(sessionId) ?? []).filter((id) => id !== messageId);
		this.indexes.set(sessionId, messageIds);
	}

	/** Test/debug helper: number of stored checkpoints. */
	size(): number {
		return this.checkpoints.size;
	}
}

function structuredCloneSafe<T>(value: T): T {
	if (typeof structuredClone === "function") {
		return structuredClone(value);
	}
	return JSON.parse(JSON.stringify(value)) as T;
}

/**
 * Persistent store backed by a `localStorage`-like key/value storage.
 * Checkpoints are versioned JSON and validated on read; a corrupted entry is
 * treated as absent rather than crashing the session (a half-written refresh
 * must not take down the chat).
 */
export class LocalStorageChatSessionStore implements ChatSessionStore {
	constructor(private readonly storage: KeyValueStorage | undefined = getDefaultStorage()) {}

	private requireStorage(): KeyValueStorage {
		if (!this.storage) {
			throw new Error("LocalStorageChatSessionStore requires a localStorage-compatible storage");
		}
		return this.storage;
	}

	async load(sessionId: string, messageId: string): Promise<ChatSessionCheckpoint | null> {
		const raw = this.requireStorage().getItem(checkpointKey(sessionId, messageId));
		return parseCheckpoint(raw);
	}

	async loadLatest(sessionId: string): Promise<ChatSessionCheckpoint | null> {
		const rawIndex = this.requireStorage().getItem(indexKey(sessionId));
		const messageIds = parseStringArray(rawIndex);
		let latest: ChatSessionCheckpoint | null = null;
		for (const messageId of messageIds) {
			const checkpoint = await this.load(sessionId, messageId);
			if (checkpoint && (!latest || checkpoint.updatedAt >= latest.updatedAt)) {
				latest = checkpoint;
			}
		}
		return latest;
	}

	async save(checkpoint: ChatSessionCheckpoint): Promise<void> {
		const storage = this.requireStorage();
		storage.setItem(checkpointKey(checkpoint.sessionId, checkpoint.messageId), JSON.stringify(checkpoint));
		const messageIds = parseStringArray(storage.getItem(indexKey(checkpoint.sessionId)));
		if (!messageIds.includes(checkpoint.messageId)) {
			messageIds.push(checkpoint.messageId);
			storage.setItem(indexKey(checkpoint.sessionId), JSON.stringify(messageIds));
		}
	}

	async remove(sessionId: string, messageId: string): Promise<void> {
		const storage = this.requireStorage();
		storage.removeItem(checkpointKey(sessionId, messageId));
		const messageIds = parseStringArray(storage.getItem(indexKey(sessionId))).filter((id) => id !== messageId);
		storage.setItem(indexKey(sessionId), JSON.stringify(messageIds));
	}
}

/** In-memory `Storage` shim useful for tests and non-browser runtimes. */
export class MemoryStorage implements KeyValueStorage {
	private readonly items = new Map<string, string>();

	getItem(key: string): string | null {
		return this.items.has(key) ? (this.items.get(key) as string) : null;
	}

	setItem(key: string, value: string): void {
		this.items.set(key, String(value));
	}

	removeItem(key: string): void {
		this.items.delete(key);
	}

	clear(): void {
		this.items.clear();
	}
}

function getDefaultStorage(): KeyValueStorage | undefined {
	if (typeof globalThis !== "undefined" && "localStorage" in globalThis) {
		return globalThis.localStorage as unknown as KeyValueStorage;
	}
	return undefined;
}

function parseStringArray(raw: string | null): string[] {
	if (!raw) {
		return [];
	}
	try {
		const parsed: unknown = JSON.parse(raw);
		return Array.isArray(parsed) ? parsed.filter((value): value is string => typeof value === "string") : [];
	} catch {
		return [];
	}
}

function parseCheckpoint(raw: string | null): ChatSessionCheckpoint | null {
	if (!raw) {
		return null;
	}
	try {
		const parsed = JSON.parse(raw) as Partial<ChatSessionCheckpoint>;
		if (parsed.version !== 1 || typeof parsed.sessionId !== "string" || typeof parsed.messageId !== "string") {
			return null;
		}
		if (typeof parsed.committedText !== "string" || !Array.isArray(parsed.toolCalls)) {
			return null;
		}
		return parsed as ChatSessionCheckpoint;
	} catch {
		return null;
	}
}
