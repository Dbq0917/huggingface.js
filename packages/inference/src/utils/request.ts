import type { getProviderHelper } from "../lib/getProviderHelper.js";
import { makeRequestOptions } from "../lib/makeRequestOptions.js";
import type { InferenceTask, Options, RequestArgs } from "../types.js";
import type { EventSourceMessage } from "../vendor/fetch-event-source/parse.js";
import { getLines, getMessages } from "../vendor/fetch-event-source/parse.js";
import { InferenceClientProviderApiError } from "../errors.js";
import type { JsonObject } from "../vendor/type-fest/basic.js";
import { delay } from "./delay.js";

export interface ResponseWrapper<T> {
	data: T;
	requestContext: {
		url: string;
		info: RequestInit;
	};
}

/** Maximum number of 503 retries before the error is surfaced to the caller. */
const DEFAULT_BUSY_MAX_RETRIES = 3;

function busyRetryDelayMs(retryAttempt: number, response: Response): number {
	const retryAfter = response.headers.get("retry-after");
	if (retryAfter) {
		const seconds = Number(retryAfter.trim());
		if (Number.isFinite(seconds) && seconds >= 0) {
			return Math.round(seconds * 1000);
		}
		const date = Date.parse(retryAfter);
		if (Number.isFinite(date)) {
			return Math.max(0, date - Date.now());
		}
	}
	// Capped exponential backoff: 200ms, 400ms, 800ms, ... up to 2s.
	return Math.min(2_000, 200 * 2 ** Math.max(0, retryAttempt - 1));
}

function busyRetryBudget(options?: Options): number {
	if (options?.retry_on_error === false) {
		return 0;
	}
	if (typeof options?.max_retries === "number" && Number.isFinite(options.max_retries) && options.max_retries >= 0) {
		return Math.floor(options.max_retries);
	}
	return DEFAULT_BUSY_MAX_RETRIES;
}

/**
 * Fetch with bounded 503 ("provider busy") retries. The previous implementation
 * recursed forever with no delay, so a provider that kept returning busy left
 * callers waiting indefinitely.
 */
async function fetchWithBusyRetry(
	fetchFn: typeof fetch,
	url: string,
	info: RequestInit,
	options?: Options,
): Promise<Response> {
	const maxRetries = busyRetryBudget(options);
	let retryAttempt = 0;
	while (true) {
		const response = await fetchFn(url, info);
		if (response.status === 503 && retryAttempt < maxRetries) {
			await response.body?.cancel().catch(() => {});
			await delay(busyRetryDelayMs(retryAttempt + 1, response), options?.signal);
			retryAttempt += 1;
			continue;
		}
		return response;
	}
}

function bodyToJson(body?: BodyInit | null): JsonObject {
	let data: unknown = null;
	if (body instanceof Blob || body instanceof ArrayBuffer) {
		data = "[Blob or ArrayBuffer]";
	} else if (typeof FormData !== "undefined" && body instanceof FormData) {
		data = "[FormData]";
	} else if (typeof body === "string") {
		try {
			data = JSON.parse(body);
		} catch {
			data = body;
		}
	}
	if (data && typeof data === "object" && "accessToken" in data) {
		(data as Record<string, unknown>).accessToken = "[REDACTED]";
	}
	return data as JsonObject;
}

/**
 * Primitive to make custom calls to the inference provider
 */
export async function innerRequest<T>(
	args: RequestArgs,
	providerHelper: ReturnType<typeof getProviderHelper>,
	options?: Options & {
		/** In most cases (unless we pass a endpointUrl) we know the task */
		task?: InferenceTask;
		/** Is chat completion compatible */
		chatCompletion?: boolean;
	},
): Promise<ResponseWrapper<T>> {
	const { url, info } = await makeRequestOptions(args, providerHelper, options);
	const response = await fetchWithBusyRetry(options?.fetch ?? fetch, url, info, options);

	const requestContext: ResponseWrapper<T>["requestContext"] = { url, info };

	if (!response.ok) {
		const contentType = response.headers.get("Content-Type");
		if (["application/json", "application/problem+json"].some((ct) => contentType?.startsWith(ct))) {
			const output = await response.json();
			if ([400, 422, 404, 500].includes(response.status) && options?.chatCompletion) {
				throw new InferenceClientProviderApiError(
					`Provider ${args.provider} does not seem to support chat completion for model ${
						args.model
					} . Error: ${JSON.stringify(output.error)}`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			}
			if (typeof output.error === "string" || typeof output.detail === "string" || typeof output.message === "string") {
				throw new InferenceClientProviderApiError(
					`Failed to perform inference: ${output.error ?? output.detail ?? output.message}`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			} else {
				throw new InferenceClientProviderApiError(
					`Failed to perform inference: an HTTP error occurred when requesting the provider.`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			}
		}
		const message = contentType?.startsWith("text/plain;") ? await response.text() : undefined;
		throw new InferenceClientProviderApiError(
			`Failed to perform inference: ${message ?? "an HTTP error occurred when requesting the provider"}`,
			{
				url,
				method: info.method ?? "GET",
				headers: info.headers as Record<string, string>,
				body: bodyToJson(info.body),
			},
			{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: message ?? "" },
		);
	}

	if (response.headers.get("Content-Type")?.startsWith("application/json")) {
		const data = (await response.json()) as T;
		return { data, requestContext };
	}

	const blob = (await response.blob()) as T;
	return { data: blob as unknown as T, requestContext };
}

/**
 * Primitive to make custom inference calls that expect server-sent events, and returns the response through a generator
 */
export async function* innerStreamingRequest<T>(
	args: RequestArgs,
	providerHelper: ReturnType<typeof getProviderHelper>,
	options?: Options & {
		/** In most cases (unless we pass a endpointUrl) we know the task */
		task?: InferenceTask;
		/** Is chat completion compatible */
		chatCompletion?: boolean;
	},
): AsyncGenerator<T> {
	const { url, info } = await makeRequestOptions({ ...args, stream: true }, providerHelper, options);
	const response = await fetchWithBusyRetry(options?.fetch ?? fetch, url, info, options);

	if (!response.ok) {
		if (response.headers.get("Content-Type")?.startsWith("application/json")) {
			const output = await response.json();
			if ([400, 422, 404, 500].includes(response.status) && options?.chatCompletion) {
				throw new InferenceClientProviderApiError(
					`Provider ${args.provider} does not seem to support chat completion for model ${
						args.model
					} . Error: ${JSON.stringify(output.error)}`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			}
			if (typeof output.error === "string") {
				throw new InferenceClientProviderApiError(
					`Failed to perform inference: ${output.error}`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			}
			if (output.error && "message" in output.error && typeof output.error.message === "string") {
				/// OpenAI errors
				throw new InferenceClientProviderApiError(
					`Failed to perform inference: ${output.error.message}`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			}
			// Some providers return a top-level `message` on error
			if (typeof output.message === "string") {
				throw new InferenceClientProviderApiError(
					`Failed to perform inference: ${output.message}`,
					{
						url,
						method: info.method ?? "GET",
						headers: info.headers as Record<string, string>,
						body: bodyToJson(info.body),
					},
					{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: output },
				);
			}
		}

		throw new InferenceClientProviderApiError(
			`Failed to perform inference: an HTTP error occurred when requesting the provider.`,
			{
				url,
				method: info.method ?? "GET",
				headers: info.headers as Record<string, string>,
				body: bodyToJson(info.body),
			},
			{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: "" },
		);
	}
	if (!response.headers.get("content-type")?.startsWith("text/event-stream")) {
		throw new InferenceClientProviderApiError(
			`Failed to perform inference: server does not support event stream content type, it returned ` +
				response.headers.get("content-type"),
			{
				url,
				method: info.method ?? "GET",
				headers: info.headers as Record<string, string>,
				body: bodyToJson(info.body),
			},
			{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: "" },
		);
	}

	if (!response.body) {
		return;
	}

	const reader = response.body.getReader();
	let events: EventSourceMessage[] = [];

	const onEvent = (event: EventSourceMessage) => {
		// accumulate events in array
		events.push(event);
	};

	const onChunk = getLines(
		getMessages(
			() => {},
			() => {},
			onEvent,
		),
	);

	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) {
				return;
			}
			onChunk(value);
			for (const event of events) {
				if (event.data.length > 0) {
					if (event.data === "[DONE]") {
						return;
					}
					const data = JSON.parse(event.data);
					if (typeof data === "object" && data !== null && "error" in data) {
						const errorStr =
							typeof data.error === "string"
								? data.error
								: typeof data.error === "object" &&
									  data.error &&
									  "message" in data.error &&
									  typeof data.error.message === "string"
									? data.error.message
									: JSON.stringify(data.error);
						throw new InferenceClientProviderApiError(
							`Failed to perform inference: an occurred while streaming the response: ${errorStr}`,
							{
								url,
								method: info.method ?? "GET",
								headers: info.headers as Record<string, string>,
								body: bodyToJson(info.body),
							},
							{ requestId: response.headers.get("x-request-id") ?? "", status: response.status, body: data },
						);
					}
					yield data as T;
				}
			}
			events = [];
		}
	} finally {
		reader.releaseLock();
	}
}
