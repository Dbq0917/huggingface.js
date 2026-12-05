import { afterEach, describe, expect, it } from "vitest";
import { mkdtemp, readFile, readdir, rm, writeFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
	CACHE_FORMAT,
	CUSTOMER_SERVICE_PLAN,
	FileChunkStore,
	FileLock,
	MemoryChunkStore,
	PromptTemplateError,
	TemplateRenderer,
	createCustomerServiceRenderer,
} from "../src/lib/promptTemplate/index.js";
import type {
	CacheHealEvent,
	CacheBuildEvent,
	CompileChunkEvent,
	PromptTemplatePlan,
} from "../src/lib/promptTemplate/index.js";
import * as inferencePackage from "../src/index.js";

const FIXTURE_TEMPLATES_DIR = fileURLToPath(new URL("./fixtures/customer-templates", import.meta.url));

const tempDirs: string[] = [];

async function makeTempDir(prefix = "ptpl-spec-"): Promise<string> {
	const dir = await mkdtemp(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

function sleep(ms: number): Promise<void> {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

afterEach(async () => {
	await Promise.all(tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

const SIMPLE_PLAN: PromptTemplatePlan = { name: "customer-service", chunks: ["system", "tools"] };

describe("prompt template package exports", () => {
	it("exposes the renderer and customer-service plan from the inference package entry", () => {
		expect(typeof inferencePackage.TemplateRenderer).toBe("function");
		expect(inferencePackage.CUSTOMER_SERVICE_PLAN.chunks).toEqual(["system", "tool-guide", "round-points"]);
		expect(typeof inferencePackage.PromptTemplateError).toBe("function");
	});
});

describe("incremental compilation and next-render hot reload", () => {
	it("compiles every chunk once and reuses unchanged compiled chunks", async () => {
		const store = new MemoryChunkStore()
			.set("system", "系统提示 v1 {{include:brand}}")
			.set("brand", "品牌口径 v1")
			.set("tools", "工具说明 v1");
		const compileEvents: CompileChunkEvent[] = [];
		const renderer = new TemplateRenderer({ store, metrics: { onCompileChunk: (event) => compileEvents.push(event) } });

		const first = await renderer.render(SIMPLE_PLAN);
		expect([...first.recompiled].sort()).toEqual(["brand", "system", "tools"]);
		expect(first.text).toContain("系统提示 v1");
		expect(first.text).toContain("品牌口径 v1");
		expect(first.text).toContain("工具说明 v1");

		const second = await renderer.render(SIMPLE_PLAN);
		expect(second.recompiled).toEqual([]);
		expect(second.cache.source).toBe("memory");

		const recompiledCounts = new Map<string, number>();
		for (const event of compileEvents) {
			if (event.recompiled) {
				recompiledCounts.set(event.name, (recompiledCounts.get(event.name) ?? 0) + 1);
			}
		}
		expect([...recompiledCounts.entries()].sort()).toEqual([
			["brand", 1],
			["system", 1],
			["tools", 1],
		]);
	});

	it("recompiles only the edited file chunk and applies the change on the next render without restart", async () => {
		const dir = await makeTempDir("ptpl-hot-");
		await writeFile(join(dir, "system.md"), "系统提示 v1 {{include:brand}}");
		await writeFile(join(dir, "brand.md"), "品牌口径 v1");
		await writeFile(join(dir, "tools.md"), "工具说明 v1");

		const compileEvents: CompileChunkEvent[] = [];
		const renderer = new TemplateRenderer({
			store: new FileChunkStore(dir),
			metrics: { onCompileChunk: (event) => compileEvents.push(event) },
			separator: "\n\n",
		});

		const before = await renderer.render(SIMPLE_PLAN);
		expect(before.text).toContain("工具说明 v1");

		// Operator edits one chunk file while the process keeps running.
		await writeFile(join(dir, "tools.md"), "工具说明 v2：新增 query_order 参数说明");

		const after = await renderer.render(SIMPLE_PLAN);
		expect(after.text).toContain("工具说明 v2：新增 query_order 参数说明");
		expect(after.text).not.toContain("工具说明 v1");
		expect(after.text).toContain("系统提示 v1");
		expect(after.text).toContain("品牌口径 v1");
		// Only the changed chunk is recompiled; the renderer instance was never recreated.
		expect(after.recompiled).toEqual(["tools"]);

		const recompiledCounts = new Map<string, number>();
		for (const event of compileEvents) {
			if (event.recompiled) {
				recompiledCounts.set(event.name, (recompiledCounts.get(event.name) ?? 0) + 1);
			}
		}
		expect([...recompiledCounts.entries()].sort()).toEqual([
			["brand", 1],
			["system", 1],
			["tools", 2],
		]);

		// An unchanged third render is fully served from in-memory caches.
		const third = await renderer.render(SIMPLE_PLAN);
		expect(third.recompiled).toEqual([]);
		expect(third.cache.source).toBe("memory");
		expect(third.text).toBe(after.text);
	});

	it("picks up MemoryChunkStore updates on the next render as well", async () => {
		const store = new MemoryChunkStore().set("system", "OLD-SYSTEM").set("tools", "TOOLS");
		const renderer = new TemplateRenderer({ store });
		expect((await renderer.render(SIMPLE_PLAN)).text).toContain("OLD-SYSTEM");
		store.set("system", "NEW-SYSTEM-CHANGED");
		const result = await renderer.render(SIMPLE_PLAN);
		expect(result.text).toContain("NEW-SYSTEM-CHANGED");
		expect(result.text).not.toContain("OLD-SYSTEM");
		expect(result.recompiled).toEqual(["system"]);
	});
});

describe("fail-closed graph validation (no partial rounds)", () => {
	it("rejects a typo root chunk name with CHUNK_NOT_FOUND and no result", async () => {
		const store = new MemoryChunkStore().set("system", "你是客服助手").set("tool-guide", "工具说明");
		const renderer = new TemplateRenderer({ store });
		const typoPlan: PromptTemplatePlan = { name: "customer-service", chunks: ["system", "tool-guid"] };

		const result = await renderer.tryRender(typoPlan);
		expect(result.ok).toBe(false);
		if (!result.ok) {
			expect(result.error).toBeInstanceOf(PromptTemplateError);
			expect(result.error.code).toBe("CHUNK_NOT_FOUND");
			expect(result.error.details.chunkName).toBe("tool-guid");
			expect(result.error.message).toContain("tool-guid");
		}

		await expect(renderer.render(typoPlan)).rejects.toMatchObject({ code: "CHUNK_NOT_FOUND" });
	});

	it("reports the referencing chunk for a missing nested include", async () => {
		const store = new MemoryChunkStore()
			.set("system", "系统提示 {{include:tool-guid}}")
			.set("tool-guide", "真正的工具说明");
		const renderer = new TemplateRenderer({ store });

		await expect(renderer.render({ name: "cs", chunks: ["system"] })).rejects.toMatchObject({
			code: "CHUNK_NOT_FOUND",
			details: { chunkName: "tool-guid", referencedBy: "system" },
		});
	});

	it("never calls the model when assembly fails, so callers cannot treat half output as success", async () => {
		const cacheDir = await makeTempDir("ptpl-fail-cache-");
		const store = new MemoryChunkStore().set("system", "系统提示").set("tools", "工具说明");
		const renderer = new TemplateRenderer({ store, cacheDir });
		const brokenPlan: PromptTemplatePlan = { name: "cs", chunks: ["system", "missing-round-points"] };

		const modelCalls: string[] = [];
		const fakeModelCall = async (prompt: string): Promise<string> => {
			modelCalls.push(prompt);
			return "这是模型回复";
		};

		const runCustomerRound = async (): Promise<string> => {
			const assembled = await renderer.tryRender(brokenPlan);
			if (!assembled.ok) {
				// The round is rejected; the model call below must never happen.
				throw assembled.error;
			}
			return fakeModelCall(assembled.result.text);
		};

		await expect(runCustomerRound()).rejects.toBeInstanceOf(PromptTemplateError);
		expect(modelCalls).toHaveLength(0);

		// No cache entry is written for a graph that failed validation.
		const cacheEntries = (await readdir(cacheDir).catch(() => [])).filter((name) => name.endsWith(".json"));
		expect(cacheEntries).toHaveLength(0);
	});

	it("rejects a direct self-cycle quickly with the cycle path", async () => {
		const store = new MemoryChunkStore().set("a", "A starts {{include:a}} A ends");
		const renderer = new TemplateRenderer({ store });
		const plan: PromptTemplatePlan = { name: "cycle-self", chunks: ["a"] };

		const outcome = await Promise.race([
			renderer.render(plan).then(
				(result) => ({ kind: "resolved" as const, result }),
				(error: unknown) => ({ kind: "rejected" as const, error }),
			),
			sleep(2000).then(() => ({ kind: "hang" as const })),
		]);
		expect(outcome.kind).toBe("rejected");
		if (outcome.kind === "rejected") {
			expect(outcome.error).toBeInstanceOf(PromptTemplateError);
			expect((outcome.error as PromptTemplateError).code).toBe("CIRCULAR_REFERENCE");
			expect((outcome.error as PromptTemplateError).details.cyclePath).toEqual(["a", "a"]);
		}
	});

	it("rejects a three-chunk include cycle and names the full loop", async () => {
		const store = new MemoryChunkStore()
			.set("a", "A {{include:b}}")
			.set("b", "B {{include:c}}")
			.set("c", "C {{include:a}}");
		const renderer = new TemplateRenderer({ store });

		await expect(renderer.render({ name: "cycle-3", chunks: ["a"] })).rejects.toMatchObject({
			code: "CIRCULAR_REFERENCE",
		});
		try {
			await renderer.render({ name: "cycle-3", chunks: ["a"] });
			throw new Error("expected cycle rejection");
		} catch (error) {
			const cycle = (error as PromptTemplateError).details.cyclePath ?? [];
			expect(cycle[0]).toBe(cycle[cycle.length - 1]);
			expect(cycle.slice(0, -1).sort()).toEqual(["a", "b", "c"]);
		}
	});

	it("still renders a valid diamond-shaped include graph after cycle checks", async () => {
		const store = new MemoryChunkStore()
			.set("root", "ROOT {{include:left}} + {{include:right}}")
			.set("left", "LEFT {{include:shared}}")
			.set("right", "RIGHT {{include:shared}}")
			.set("shared", "SHARED");
		const renderer = new TemplateRenderer({ store });
		const result = await renderer.render({ name: "diamond", chunks: ["root"] });
		expect(result.text).toBe("ROOT LEFT SHARED + RIGHT SHARED");
		expect(result.usedChunks).toEqual(["root", "left", "shared", "right"]);
	});
});

describe("shared disk cache reuse and self-healing", () => {
	it("shares one assembled result between two renderer instances and builds once", async () => {
		const cacheDir = await makeTempDir("ptpl-share-");
		const store = new MemoryChunkStore().set("system", "系统提示").set("tools", "工具说明");
		const builds: CacheBuildEvent[] = [];
		const hitsOnSecond: string[] = [];

		const first = new TemplateRenderer({
			store,
			cacheDir,
			metrics: { onCacheBuild: (event) => builds.push(event) },
		});
		const plan: PromptTemplatePlan = { name: "cs", chunks: ["system", "tools"] };
		const resultA = await first.render(plan);
		expect(resultA.cache.source).toBe("built");
		expect(builds).toHaveLength(1);

		// A second process-like instance with its own in-memory state reuses the disk entry.
		const second = new TemplateRenderer({
			store,
			cacheDir,
			metrics: { onCacheHit: (event) => hitsOnSecond.push(event.source) },
		});
		const resultB = await second.render(plan);
		expect(resultB.cache.source).toBe("disk");
		expect(resultB.cache.hit).toBe(true);
		expect(resultB.text).toBe(resultA.text);
		expect(hitsOnSecond).toContain("disk");
		expect(builds).toHaveLength(1);

		const jsonFiles = (await readdir(cacheDir)).filter((name) => name.endsWith(".json"));
		expect(jsonFiles).toHaveLength(1);
		const envelope = JSON.parse(await readFile(join(cacheDir, jsonFiles[0]), "utf8"));
		expect(envelope.format).toBe(CACHE_FORMAT);
		expect(envelope.key).toBe(resultA.fingerprint);
	});

	it("heals invalid JSON in the shared cache and keeps every later round working", async () => {
		const cacheDir = await makeTempDir("ptpl-heal-json-");
		const store = new MemoryChunkStore().set("system", "系统提示 v1").set("tools", "工具说明 v1");
		const plan: PromptTemplatePlan = { name: "cs", chunks: ["system", "tools"] };

		const healthy = new TemplateRenderer({ store, cacheDir });
		const first = await healthy.render(plan);
		const entryFile = join(cacheDir, `${first.fingerprint}.json`);

		// Simulate a corrupted shared cache file (e.g. partial write / bad disk data).
		await writeFile(entryFile, "{this is not valid json");

		const heals: CacheHealEvent[] = [];
		const builds: CacheBuildEvent[] = [];
		const healer = new TemplateRenderer({
			store,
			cacheDir,
			metrics: { onCacheHeal: (event) => heals.push(event), onCacheBuild: (event) => builds.push(event) },
		});
		const healedResult = await healer.render(plan);
		expect(healedResult.text).toBe(first.text);
		expect(healedResult.cache.healed).toBe(1);
		expect(heals).toHaveLength(1);
		expect(heals[0].reason).toBe("invalid-json");
		expect(builds).toHaveLength(1);

		// The corrupt file was replaced by a valid envelope.
		const repaired = JSON.parse(await readFile(entryFile, "utf8"));
		expect(repaired.format).toBe(CACHE_FORMAT);
		expect(repaired.checksum).toBeTruthy();

		// Subsequent rounds with fresh instances hit the healthy cache and never error.
		for (let round = 0; round < 2; round += 1) {
			const next = new TemplateRenderer({
				store,
				cacheDir,
				metrics: { onCacheHeal: (event) => heals.push(event) },
			});
			const result = await next.render(plan);
			expect(result.text).toBe(first.text);
			expect(result.cache.source).toBe("disk");
			expect(result.cache.healed).toBe(0);
		}
		expect(heals).toHaveLength(1);
	});

	const corruptionCases: ReadonlyArray<{
		readonly reason: CacheHealEvent["reason"];
		readonly corrupt: (file: string, key: string) => Promise<void>;
	}> = [
		{
			reason: "bad-checksum",
			corrupt: async (file) => {
				const envelope = JSON.parse(await readFile(file, "utf8")) as Record<string, unknown>;
				envelope.checksum = "0".repeat(64);
				await writeFile(file, JSON.stringify(envelope));
			},
		},
		{
			reason: "schema-mismatch",
			corrupt: async (file) => {
				await writeFile(file, JSON.stringify({ format: "something-else", version: 99 }));
			},
		},
		{
			reason: "key-mismatch",
			corrupt: async (file) => {
				const envelope = JSON.parse(await readFile(file, "utf8")) as Record<string, unknown>;
				envelope.key = "a".repeat(64);
				await writeFile(file, JSON.stringify(envelope));
			},
		},
	];

	for (const testCase of corruptionCases) {
		it(`self-heals cache corruption (${testCase.reason}) without failing the round`, async () => {
			const cacheDir = await makeTempDir("ptpl-heal-tamper-");
			const store = new MemoryChunkStore().set("system", "S").set("tools", "T");
			const plan: PromptTemplatePlan = { name: "cs", chunks: ["system", "tools"] };
			const baseline = await new TemplateRenderer({ store, cacheDir }).render(plan);
			const entryFile = join(cacheDir, `${baseline.fingerprint}.json`);
			await testCase.corrupt(entryFile, baseline.fingerprint);

			const heals: CacheHealEvent[] = [];
			const renderer = new TemplateRenderer({
				store,
				cacheDir,
				metrics: { onCacheHeal: (event) => heals.push(event) },
			});
			const result = await renderer.render(plan);
			expect(result.text).toBe(baseline.text);
			expect(result.cache.healed).toBe(1);
			expect(heals).toHaveLength(1);
			expect(heals[0].reason).toBe(testCase.reason);
			const repaired = JSON.parse(await readFile(entryFile, "utf8"));
			expect(repaired.format).toBe(CACHE_FORMAT);
		});
	}

	it("leaves no temporary files behind after atomic cache writes", async () => {
		const cacheDir = await makeTempDir("ptpl-tmp-");
		const store = new MemoryChunkStore().set("system", "S");
		const renderer = new TemplateRenderer({ store, cacheDir });
		await renderer.render({ name: "cs", chunks: ["system"] });
		const topLevel = await readdir(cacheDir);
		expect(topLevel.some((name) => name.includes(".tmp-"))).toBe(false);
	});
});

describe("cross-process file lock", () => {
	it("serializes concurrent acquires and releases ownership", async () => {
		const lockDir = join(await makeTempDir("ptpl-lock-"), "locks");
		await mkdir(lockDir, { recursive: true });
		const first = await FileLock.acquire(lockDir, "same-key", { timeoutMs: 1000, pollIntervalMs: 5 });
		let secondAcquired = false;
		const secondPromise = FileLock.acquire(lockDir, "same-key", { timeoutMs: 1000, pollIntervalMs: 5 }).then((lock) => {
			secondAcquired = true;
			return lock;
		});
		await sleep(60);
		expect(secondAcquired).toBe(false);
		await first.release();
		const second = await secondPromise;
		expect(secondAcquired).toBe(true);
		await second.release();
	});

	it("steals a stale lock left by a dead/old owner", async () => {
		const lockDir = join(await makeTempDir("ptpl-stale-"), "locks");
		await mkdir(lockDir, { recursive: true });
		await writeFile(
			join(lockDir, "stale-key.lock"),
			JSON.stringify({ pid: 999999, token: "old-token", createdAt: Date.now() - 60_000 }),
		);
		const lock = await FileLock.acquire(lockDir, "stale-key", { staleMs: 10, timeoutMs: 500, pollIntervalMs: 5 });
		expect(lock.lockPath).toBe(join(lockDir, "stale-key.lock"));
		await lock.release();
	});
});

describe("customer-service fixture end-to-end", () => {
	it("assembles system prompt, tool guide and round points with nested includes in order", async () => {
		const cacheDir = await makeTempDir("ptpl-cs-");
		const renderer = createCustomerServiceRenderer({ templatesDir: FIXTURE_TEMPLATES_DIR, cacheDir });
		const result = await renderer.render(CUSTOMER_SERVICE_PLAN, { variables: { round: "3" } });
		const text = result.text;

		expect(text).toContain("小优");
		expect(text.indexOf("客服助手")).toBeLessThan(text.indexOf("品牌口径"));
		expect(text.indexOf("品牌口径")).toBeLessThan(text.indexOf("回答要求"));
		expect(text.indexOf("可用工具说明")).toBeLessThan(text.indexOf("工具调用参数"));
		expect(text.indexOf("工具调用参数")).toBeLessThan(text.indexOf("每轮要点"));
		expect(text).toContain("query_order(order_id)");
		expect(text).toContain("transfer_to_human(reason)");
		expect(text).toContain("第 3 轮");
		expect(text).not.toContain("{{include:");
		expect(text).not.toContain("{{round}}");
		expect(result.usedChunks).toEqual(["system", "brand", "tool-guide", "tool-format", "round-points"]);
		expect(result.parts).toHaveLength(3);
		expect(result.parts[0].tree).toEqual(["system", "brand"]);
		expect(result.parts[1].tree).toEqual(["tool-guide", "tool-format"]);
		expect(result.parts[2].tree).toEqual(["round-points"]);
	});

	it("serves the same fixture from the shared cache on a second renderer", async () => {
		const cacheDir = await makeTempDir("ptpl-cs-cache-");
		const first = createCustomerServiceRenderer({ templatesDir: FIXTURE_TEMPLATES_DIR, cacheDir });
		const a = await first.render(CUSTOMER_SERVICE_PLAN);
		const second = createCustomerServiceRenderer({ templatesDir: FIXTURE_TEMPLATES_DIR, cacheDir });
		const b = await second.render(CUSTOMER_SERVICE_PLAN);
		expect(b.cache.source).toBe("disk");
		expect(b.text).toBe(a.text);
	});
});
