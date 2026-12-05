/**
 * Worker entry point for the cross-process cache test.
 *
 * Spawned as a real OS process by `prompt-template-multiprocess.spec.ts` via
 * tsx. It renders the shared customer-service plan against the same chunk
 * directory and cache directory as its sibling processes, and writes a unique
 * marker file whenever it actually builds the shared assembly. The parent test
 * counts markers to prove the cache build happens once across processes.
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { CUSTOMER_SERVICE_PLAN, FileChunkStore, TemplateRenderer } from "../../src/lib/promptTemplate/index.js";

interface ChildOutput {
	ok: boolean;
	index: string;
	pid: number;
	text?: string;
	fingerprint?: string;
	error?: string;
}

async function main(): Promise<void> {
	const chunkDir = process.env.PTPL_CHUNK_DIR;
	const cacheDir = process.env.PTPL_CACHE_DIR;
	const markerDir = process.env.PTPL_MARKER_DIR;
	const index = process.env.PTPL_CHILD_INDEX ?? "0";
	if (!chunkDir || !cacheDir || !markerDir) {
		throw new Error("PTPL_CHUNK_DIR, PTPL_CACHE_DIR and PTPL_MARKER_DIR are required");
	}

	mkdirSync(markerDir, { recursive: true });
	const renderer = new TemplateRenderer({
		store: new FileChunkStore(chunkDir),
		cacheDir,
		metrics: {
			onCacheBuild: () => {
				const markerName = `build-${index}-${process.pid}-${Date.now()}-${Math.random()
					.toString(36)
					.slice(2, 8)}.marker`;
				writeFileSync(join(markerDir, markerName), `${process.pid}\n`, "utf8");
			},
		},
	});

	const result = await renderer.render(CUSTOMER_SERVICE_PLAN, { variables: { round: "7" } });
	const output: ChildOutput = {
		ok: true,
		index,
		pid: process.pid,
		text: result.text,
		fingerprint: result.fingerprint,
	};
	process.stdout.write(`${JSON.stringify(output)}\n`);
}

main().catch((error: unknown) => {
	const output: ChildOutput = {
		ok: false,
		index: process.env.PTPL_CHILD_INDEX ?? "?",
		pid: process.pid,
		error: error instanceof Error ? error.message : String(error),
	};
	process.stdout.write(`${JSON.stringify(output)}\n`);
	process.exitCode = 1;
});
