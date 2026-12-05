/**
 * Cross-process exclusive file lock built only on Node built-ins.
 *
 * The lock file is created with `O_EXCL` (`flag: "wx"`), so concurrent
 * processes race for exactly one lock. Stale locks (dead owner or older than
 * `staleMs`) are stolen. The lock serializes cache rebuilds across processes;
 * atomic cache-file renames make readers safe even without the lock.
 */

import { randomBytes } from "node:crypto";
import { mkdir, readFile, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { lockTimeoutError } from "./errors.js";

/** Tuning knobs for {@link FileLock.acquire}. */
export interface FileLockOptions {
	/** Locks older than this are considered stale and stolen. Default 60s. */
	readonly staleMs?: number;
	/** Maximum time to wait for the lock. Default 10s. */
	readonly timeoutMs?: number;
	/** Poll interval while waiting. Default 25ms. */
	readonly pollIntervalMs?: number;
	/** Clock injection for tests. */
	readonly now?: () => number;
	/** Sleep injection for tests. */
	readonly sleep?: (ms: number) => Promise<void>;
}

interface LockFilePayload {
	readonly pid: number;
	readonly token: string;
	readonly createdAt: number;
}

interface ResolvedLockOptions {
	readonly staleMs: number;
	readonly timeoutMs: number;
	readonly pollIntervalMs: number;
	readonly now: () => number;
	readonly sleep: (ms: number) => Promise<void>;
}

/** An acquired lock; call {@link FileLock.release} in a finally block. */
export class FileLock {
	private released = false;

	private constructor(
		readonly lockPath: string,
		private readonly token: string,
		private readonly options: ResolvedLockOptions,
	) {}

	/**
	 * Acquire the lock for `key` inside `lockDir`, retrying until timeout.
	 * Throws `PromptTemplateError` with code `LOCK_TIMEOUT` on deadline.
	 */
	static async acquire(lockDir: string, key: string, options: FileLockOptions = {}): Promise<FileLock> {
		await mkdir(lockDir, { recursive: true });
		const resolved: ResolvedLockOptions = {
			staleMs: options.staleMs ?? 60_000,
			timeoutMs: options.timeoutMs ?? 10_000,
			pollIntervalMs: options.pollIntervalMs ?? 25,
			now: options.now ?? (() => Date.now()),
			sleep: options.sleep ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms))),
		};
		const lockPath = join(lockDir, `${key}.lock`);
		const token = randomBytes(12).toString("hex");
		const deadline = resolved.now() + resolved.timeoutMs;

		for (;;) {
			try {
				const payload: LockFilePayload = { pid: process.pid, token, createdAt: resolved.now() };
				await writeFile(lockPath, JSON.stringify(payload), { flag: "wx", mode: 0o600 });
				return new FileLock(lockPath, token, resolved);
			} catch (error) {
				if ((error as NodeJS.ErrnoException).code !== "EEXIST") {
					throw error;
				}
			}

			const existing = await readLockPayload(lockPath);
			if (existing) {
				const age = resolved.now() - existing.createdAt;
				if (age > resolved.staleMs || !isProcessAlive(existing.pid)) {
					await unlink(lockPath).catch(() => undefined);
					continue;
				}
			}
			if (resolved.now() >= deadline) {
				throw lockTimeoutError(key);
			}
			await resolved.sleep(resolved.pollIntervalMs);
		}
	}

	/** Release the lock only when this instance owns the lock file. */
	async release(): Promise<void> {
		if (this.released) {
			return;
		}
		this.released = true;
		const payload = await readLockPayload(this.lockPath).catch(() => null);
		if (payload && payload.token === this.token) {
			await unlink(this.lockPath).catch(() => undefined);
		}
	}

	/** Expose resolved timing for diagnostics. */
	get timing(): ResolvedLockOptions {
		return this.options;
	}
}

async function readLockPayload(path: string): Promise<LockFilePayload | null> {
	try {
		const text = await readFile(path, "utf8");
		const parsed = JSON.parse(text) as Partial<LockFilePayload>;
		if (typeof parsed.pid !== "number" || typeof parsed.token !== "string" || typeof parsed.createdAt !== "number") {
			return null;
		}
		return { pid: parsed.pid, token: parsed.token, createdAt: parsed.createdAt };
	} catch {
		return null;
	}
}

function isProcessAlive(pid: number): boolean {
	if (!Number.isInteger(pid) || pid <= 0) {
		return false;
	}
	try {
		process.kill(pid, 0);
		return true;
	} catch (error) {
		return (error as NodeJS.ErrnoException).code === "EPERM";
	}
}
