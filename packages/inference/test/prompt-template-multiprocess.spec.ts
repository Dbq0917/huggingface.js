import { afterEach, describe, expect, it } from "vitest";
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { CUSTOMER_SERVICE_PLAN, FileChunkStore, TemplateRenderer } from "../src/lib/promptTemplate/index.js";

const testFileDir = dirname(fileURLToPath(import.meta.url));
const packageRoot = resolve(testFileDir, "..");
const repoRoot = resolve(packageRoot, "..", "..");
const fixtureScript = join(testFileDir, "fixtures", "prompt-template-child.ts");
const templatesDir = join(testFileDir, "fixtures", "customer-templates");

interface ChildOutput {
	ok: boolean;
	index: string;
	pid: number;
	text?: string;
	fingerprint?: string;
	error?: string;
}

interface ChildRun {
	readonly code: number | null;
	readonly output: ChildOutput;
	readonly stderr: string;
}

const tempDirs: string[] = [];

afterEach(async () => {
	await Promise.all(tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

async function makeTempDir(prefix: string): Promise<string> {
	const dir = await mkdtemp(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

function resolveTsxCli(): string {
	const candidates = [
		join(repoRoot, "node_modules", "tsx", "dist", "cli.mjs"),
		join(packageRoot, "node_modules", "tsx", "dist", "cli.mjs"),
	];
	const found = candidates.find((candidate) => existsSync(candidate));
	if (!found) {
		throw new Error("tsx CLI not found; run pnpm install at the repository root first");
	}
	return found;
}

function runChild(index: number, cacheDir: string, markerDir: string): Promise<ChildRun> {
	const tsxCli = resolveTsxCli();
	return new Promise((resolvePromise, reject) => {
		const child = spawn(process.execPath, [tsxCli, fixtureScript], {
			cwd: repoRoot,
			env: {
				...process.env,
				PTPL_CHUNK_DIR: templatesDir,
				PTPL_CACHE_DIR: cacheDir,
				PTPL_MARKER_DIR: markerDir,
				PTPL_CHILD_INDEX: String(index),
			},
			stdio: ["ignore", "pipe", "pipe"],
		});
		let stdout = "";
		let stderr = "";
		const watchdog = setTimeout(() => {
			child.kill("SIGKILL");
			reject(new Error(`child ${index} timed out after 60s`));
		}, 60_000);
		child.stdout?.on("data", (chunk: Buffer) => {
			stdout += chunk.toString("utf8");
		});
		child.stderr?.on("data", (chunk: Buffer) => {
			stderr += chunk.toString("utf8");
		});
		child.on("error", (error) => {
			clearTimeout(watchdog);
			reject(error);
		});
		child.on("close", (code) => {
			clearTimeout(watchdog);
			const lastLine = stdout
				.trim()
				.split(/\r?\n/)
				.filter((line) => line.trim().length > 0)
				.pop();
			if (!lastLine) {
				reject(new Error(`child ${index} produced no JSON output; code=${code}; stderr=${stderr.slice(-2000)}`));
				return;
			}
			let output: ChildOutput;
			try {
				output = JSON.parse(lastLine) as ChildOutput;
			} catch (error) {
				reject(
					new Error(
						`child ${index} output was not JSON: ${(error as Error).message}; stdout=${stdout.slice(-1000)}; stderr=${stderr.slice(-2000)}`,
					),
				);
				return;
			}
			resolvePromise({ code, output, stderr });
		});
	});
}

async function expectedPrompt(): Promise<string> {
	const renderer = new TemplateRenderer({ store: new FileChunkStore(templatesDir) });
	const result = await renderer.render(CUSTOMER_SERVICE_PLAN, { variables: { round: "7" } });
	return result.text;
}

describe("cross-process template cache", () => {
	it("three concurrent processes build the shared assembly once and return identical prompts", async () => {
		const cacheDir = await makeTempDir("ptpl-mp-cache-");
		const markerDir = await makeTempDir("ptpl-mp-builds-");

		const runs = await Promise.all([0, 1, 2].map((index) => runChild(index, cacheDir, markerDir)));

		for (const run of runs) {
			expect(run.code, `child stderr: ${run.stderr.slice(-1500)}`).toBe(0);
			expect(run.output.ok, run.output.error ?? "child reported failure").toBe(true);
		}

		const texts = new Set(runs.map((run) => run.output.text ?? ""));
		expect(texts.size).toBe(1);
		expect(runs[0].output.text).toBe(await expectedPrompt());
		expect(new Set(runs.map((run) => run.output.fingerprint)).size).toBe(1);

		const markers = (await readdir(markerDir)).filter((name) => name.endsWith(".marker"));
		expect(markers).toHaveLength(1);

		const jsonEntries = (await readdir(cacheDir)).filter((name) => name.endsWith(".json"));
		expect(jsonEntries).toHaveLength(1);
	}, 90_000);

	it("a later wave of processes reuses the warm cache without rebuilding", async () => {
		const cacheDir = await makeTempDir("ptpl-mp-warm-cache-");
		const markerDir = await makeTempDir("ptpl-mp-warm-builds-");

		const warm = await runChild(0, cacheDir, markerDir);
		expect(warm.output.ok, warm.output.error ?? warm.stderr).toBe(true);
		expect((await readdir(markerDir)).filter((name) => name.endsWith(".marker"))).toHaveLength(1);

		const wave = await Promise.all([1, 2].map((index) => runChild(index, cacheDir, markerDir)));
		for (const run of wave) {
			expect(run.code, `child stderr: ${run.stderr.slice(-1500)}`).toBe(0);
			expect(run.output.ok, run.output.error ?? "child reported failure").toBe(true);
		}

		const allTexts = [warm, ...wave].map((run) => run.output.text ?? "");
		expect(new Set(allTexts).size).toBe(1);
		// Only the very first process ever built; the second wave reused the disk result.
		expect((await readdir(markerDir)).filter((name) => name.endsWith(".marker"))).toHaveLength(1);
	}, 90_000);
});
