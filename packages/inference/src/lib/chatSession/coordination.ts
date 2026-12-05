import { createOwnerId } from "./types.js";
import type { ChatSessionStore, SessionBus, SessionBusMessage, WriterLease, WriterLock } from "./types.js";
import { LocalStorageChatSessionStore, MemoryChatSessionStore } from "./store.js";

/**
 * In-process exclusive writer lock with a FIFO wait queue. Coordinates
 * multiple sessions in one JS realm (tests, Node, SSR) and is the fallback
 * when the Web Locks API is unavailable.
 */
export class MutexWriterLock implements WriterLock {
	private readonly heldKeys = new Set<string>();
	private readonly waitQueues = new Map<string, Array<() => void>>();

	async withWriteLock<T>(
		key: string,
		task: (lease: WriterLease) => Promise<T>,
		options?: { wait?: boolean; signal?: AbortSignal; ownerId?: string },
	): Promise<{ acquired: true; value: T } | { acquired: false }> {
		const ownerId = options?.ownerId ?? createOwnerId();

		if (this.heldKeys.has(key)) {
			if (!options?.wait) {
				return { acquired: false };
			}
			await new Promise<void>((resolve, reject) => {
				const queue = this.waitQueues.get(key) ?? [];
				const onAbort = () => {
					const current = this.waitQueues.get(key) ?? [];
					const index = current.indexOf(grant);
					if (index >= 0) {
						current.splice(index, 1);
					}
					reject(new DOMException("Writer lock wait aborted", "AbortError"));
				};
				const grant = () => {
					options?.signal?.removeEventListener("abort", onAbort);
					resolve();
				};
				queue.push(grant);
				this.waitQueues.set(key, queue);
				if (options?.signal?.aborted) {
					onAbort();
					return;
				}
				options?.signal?.addEventListener("abort", onAbort, { once: true });
			});
		}

		this.heldKeys.add(key);
		const lease: WriterLease = {
			ownerId,
			release: () => this.release(key),
		};
		try {
			const value = await task(lease);
			return { acquired: true, value };
		} finally {
			lease.release();
		}
	}

	private release(key: string): void {
		const queue = this.waitQueues.get(key);
		const nextGrant = queue?.shift();
		if (nextGrant) {
			// Transfer ownership to the queued waiter: keep the key marked held
			// until the grantee's task releases it, so a non-blocking caller
			// cannot slip in between hand-off and the waiter's continuation.
			nextGrant();
			return;
		}
		this.heldKeys.delete(key);
	}

	/** Test helper: whether a key is currently held. */
	isHeld(key: string): boolean {
		return this.heldKeys.has(key);
	}
}

interface LocksRequestOptions {
	ifAvailable?: boolean;
	signal?: AbortSignal;
}

interface LocksLike {
	request(name: string, options: LocksRequestOptions, callback: (lock: unknown) => Promise<void>): Promise<unknown>;
}

function getWebLocks(): LocksLike | undefined {
	const navigatorWithLocks = globalThis.navigator as { locks?: LocksLike } | undefined;
	return navigatorWithLocks?.locks;
}

/**
 * Cross-tab writer lock backed by the Web Locks API. The exclusive lock is
 * held for the duration of `task` (the streaming drive loop); a non-blocking
 * attempt returns `{ acquired: false }` when another tab owns the session.
 */
export class WebLocksWriterLock implements WriterLock {
	constructor(private readonly locks: LocksLike | undefined = getWebLocks()) {}

	isAvailable(): boolean {
		return this.locks !== undefined;
	}

	async withWriteLock<T>(
		key: string,
		task: (lease: WriterLease) => Promise<T>,
		options?: { wait?: boolean; signal?: AbortSignal; ownerId?: string },
	): Promise<{ acquired: true; value: T } | { acquired: false }> {
		if (!this.locks) {
			throw new Error("Web Locks API is not available in this runtime");
		}
		const lockName = `hf-inference-chat-session:${key}`;
		const ownerId = options?.ownerId ?? createOwnerId();
		let outcome: { acquired: true; value: T } | { acquired: false } | undefined;

		await this.locks.request(
			lockName,
			options?.wait ? { signal: options.signal } : { ifAvailable: true },
			async (lock) => {
				if (!lock) {
					outcome = { acquired: false };
					return;
				}
				const lease: WriterLease = {
					ownerId,
					// The Web Lock is released automatically when this callback settles.
					release: async () => {},
				};
				const value = await task(lease);
				outcome = { acquired: true, value };
			},
		);

		return outcome ?? { acquired: false };
	}
}

/** In-realm pub/sub bus; share one instance across simulated tabs/tests. */
export class InMemorySessionBus implements SessionBus {
	private readonly listeners = new Map<string, Set<(message: SessionBusMessage) => void>>();

	publish(message: SessionBusMessage): void {
		const set = this.listeners.get(message.sessionId);
		if (!set) {
			return;
		}
		for (const listener of [...set]) {
			listener(message);
		}
	}

	subscribe(sessionId: string, listener: (message: SessionBusMessage) => void): () => void {
		const set = this.listeners.get(sessionId) ?? new Set();
		set.add(listener);
		this.listeners.set(sessionId, set);
		return () => {
			set.delete(listener);
		};
	}

	/** Test helper: number of subscribers for a session. */
	subscriberCount(sessionId: string): number {
		return this.listeners.get(sessionId)?.size ?? 0;
	}
}

interface BroadcastChannelLike {
	postMessage(message: unknown): void;
	addEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
	removeEventListener(type: "message", listener: (event: { data: unknown }) => void): void;
	close(): void;
}

function getBroadcastChannel(): (new (name: string) => BroadcastChannelLike) | undefined {
	return (globalThis as { BroadcastChannel?: new (name: string) => BroadcastChannelLike }).BroadcastChannel;
}

/** Cross-tab fan-out bus backed by `BroadcastChannel`. */
export class BroadcastChannelSessionBus implements SessionBus {
	private readonly channel: BroadcastChannelLike;
	private readonly listeners = new Map<string, Set<(message: SessionBusMessage) => void>>();

	constructor(channelFactory: (new (name: string) => BroadcastChannelLike) | undefined = getBroadcastChannel()) {
		if (!channelFactory) {
			throw new Error("BroadcastChannel is not available in this runtime");
		}
		this.channel = new channelFactory("hf-inference-chat-session");
		this.channel.addEventListener("message", (event) => {
			const message = event.data as SessionBusMessage | null;
			if (!message || message.kind !== "checkpoint" || typeof message.sessionId !== "string") {
				return;
			}
			const set = this.listeners.get(message.sessionId);
			if (!set) {
				return;
			}
			for (const listener of [...set]) {
				listener(message);
			}
		});
	}

	publish(message: SessionBusMessage): void {
		this.channel.postMessage(message);
	}

	subscribe(sessionId: string, listener: (message: SessionBusMessage) => void): () => void {
		const set = this.listeners.get(sessionId) ?? new Set();
		set.add(listener);
		this.listeners.set(sessionId, set);
		return () => {
			set.delete(listener);
		};
	}

	close(): void {
		this.channel.close();
	}
}

export interface ChatSessionCoordination {
	store: ChatSessionStore;
	bus: SessionBus;
	lock: WriterLock;
	ownerId: string;
}

/**
 * Build the default coordination bundle. In a browser it uses localStorage
 * (shared state), BroadcastChannel (cross-tab updates) and Web Locks
 * (single writer). In Node/SSR/tests it falls back to process-shared in-memory
 * implementations. Pass an explicit bundle to simulate multiple tabs with
 * deterministic fakes.
 */
export function createDefaultCoordination(overrides?: Partial<ChatSessionCoordination>): ChatSessionCoordination {
	const store =
		overrides?.store ??
		(hasLocalStorage()
			? // Lazy import-free construction: LocalStorageChatSessionStore reads global localStorage.
				createLocalStorageStore()
			: sharedMemoryStore);
	const bus = overrides?.bus ?? (getBroadcastChannel() ? new BroadcastChannelSessionBus() : sharedMemoryBus);
	const lock = overrides?.lock ?? (sharedWebLocks.isAvailable() ? sharedWebLocks : sharedMutexLock);
	return {
		store,
		bus,
		lock,
		ownerId: overrides?.ownerId ?? createOwnerId(),
	};
}

const sharedMemoryStore = new MemoryChatSessionStore();
const sharedMemoryBus = new InMemorySessionBus();
const sharedMutexLock = new MutexWriterLock();
const sharedWebLocks = new WebLocksWriterLock();

function hasLocalStorage(): boolean {
	return typeof globalThis !== "undefined" && "localStorage" in globalThis;
}

function createLocalStorageStore(): ChatSessionStore {
	return new LocalStorageChatSessionStore();
}

/**
 * Deterministic in-memory coordination for tests: share one bundle between
 * several `ChatStreamSession` instances to simulate multiple tabs/contexts.
 */
export function createInMemoryCoordination(ownerId?: string): ChatSessionCoordination {
	return {
		store: new MemoryChatSessionStore(),
		bus: new InMemorySessionBus(),
		lock: new MutexWriterLock(),
		ownerId: ownerId ?? createOwnerId(),
	};
}
