import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChatCompletionStreamOutput } from "@huggingface/tasks";

import { chatCompletionStream } from "../src/tasks/nlp/chatCompletionStream.js";
import { InferenceClientProviderApiError } from "../src/errors.js";

const SSE_BODY = [
	'data: {"id":"r1","created":1,"model":"test-model","choices":[{"index":0,"delta":{"role":"assistant","content":"恢复了"}}]}',
	"",
	"data: [DONE]",
	"",
].join("\n");

async function consume(stream: AsyncIterable<ChatCompletionStreamOutput>): Promise<{
	chunks: ChatCompletionStreamOutput[];
	error: unknown;
}> {
	const chunks: ChatCompletionStreamOutput[] = [];
	try {
		for await (const chunk of stream) {
			chunks.push(chunk);
		}
		return { chunks, error: null };
	} catch (error) {
		return { chunks, error };
	}
}

function chatArgs() {
	return {
		accessToken: "hf_test_token",
		model: "test-org/test-model",
		messages: [{ role: "user" as const, content: "hi" }],
	};
}

describe("innerStreamingRequest busy (503) retry budget", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it("bounds retries when the provider keeps returning 503 and then surfaces the error", async () => {
		const fetchMock = vi.fn(async () => new Response("provider busy", { status: 503 }));
		vi.stubGlobal("fetch", fetchMock);

		const result = await consume(chatCompletionStream(chatArgs(), { retry_on_error: true, max_retries: 1 }));

		expect(fetchMock).toHaveBeenCalledTimes(2);
		expect(result.chunks).toHaveLength(0);
		expect(result.error).toBeInstanceOf(InferenceClientProviderApiError);
		const providerError = result.error as InferenceClientProviderApiError;
		expect(providerError.httpResponse.status).toBe(503);
	});

	it("does not retry when retry_on_error is false", async () => {
		const fetchMock = vi.fn(async () => new Response("provider busy", { status: 503 }));
		vi.stubGlobal("fetch", fetchMock);

		const result = await consume(chatCompletionStream(chatArgs(), { retry_on_error: false }));

		expect(fetchMock).toHaveBeenCalledTimes(1);
		expect(result.error).toBeInstanceOf(InferenceClientProviderApiError);
	});

	it("recovers after a transient 503 and streams the next response", async () => {
		let calls = 0;
		const fetchMock = vi.fn(async () => {
			calls += 1;
			if (calls === 1) {
				return new Response("busy", { status: 503 });
			}
			return new Response(SSE_BODY, {
				status: 200,
				headers: { "content-type": "text/event-stream" },
			});
		});
		vi.stubGlobal("fetch", fetchMock);

		const result = await consume(chatCompletionStream(chatArgs(), { max_retries: 2 }));

		expect(calls).toBe(2);
		expect(result.error).toBeNull();
		expect(result.chunks).toHaveLength(1);
		expect(result.chunks[0]?.choices[0]?.delta.content).toBe("恢复了");
	});
});
