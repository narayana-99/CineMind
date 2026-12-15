import "server-only";

import type { z } from "zod";
import { requireTmdbReadAccessToken } from "@/lib/env.server";
import type { TmdbErrorCode } from "@/types/media";

const TMDB_API_BASE_URL = "https://api.themoviedb.org/3";
const DEFAULT_TIMEOUT_MS = 8_000;
const DEFAULT_MAX_RETRIES = 2;
const MAX_ALLOWED_RETRIES = 3;
const DEFAULT_BASE_RETRY_DELAY_MS = 300;
const DEFAULT_MAX_RETRY_DELAY_MS = 5_000;
const DEFAULT_REVALIDATE_SECONDS = 3_600;

export type TmdbQueryValue = string | number | boolean | null | undefined;
export type TmdbQueryParams = Readonly<Record<string, TmdbQueryValue>>;
export type TmdbHttpMethod = "GET" | "HEAD" | "POST" | "PUT" | "PATCH" | "DELETE";
export type TmdbCachePolicy = "public-cached" | "no-store";

export interface TmdbRequestOptions<T = unknown> {
  readonly method?: TmdbHttpMethod;
  readonly query?: TmdbQueryParams;
  readonly body?: Readonly<Record<string, unknown>>;
  readonly cachePolicy?: TmdbCachePolicy;
  readonly revalidateSeconds?: number;
  readonly cacheTags?: readonly string[];
  readonly timeoutMs?: number;
  readonly maxRetries?: number;
  readonly baseRetryDelayMs?: number;
  readonly maxRetryDelayMs?: number;
  readonly schema?: z.ZodType<T>;
  /**
   * Optional injected sleep function for deterministic testing.
   */
  readonly sleep?: (ms: number) => Promise<void>;
}

// ------------------------------------------------------------------------------
// Distinct Typed TMDB Error Hierarchy
// ------------------------------------------------------------------------------

export class TmdbClientError extends Error {
  public readonly code: TmdbErrorCode;
  public readonly statusCode: number;

  public constructor(
    code: TmdbErrorCode,
    message: string,
    statusCode: number,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "TmdbClientError";
    this.code = code;
    this.statusCode = statusCode;
  }
}

export class TmdbValidationError extends TmdbClientError {
  public constructor(message: string) {
    super("TMDB_INVALID_REQUEST", message, 400);
    this.name = "TmdbValidationError";
  }
}

export class TmdbInvalidCredentialsError extends TmdbClientError {
  public constructor(
    message = "TMDB rejected the configured read access token.",
    statusCode = 401,
  ) {
    super("TMDB_INVALID_CREDENTIALS", message, statusCode);
    this.name = "TmdbInvalidCredentialsError";
  }
}

export class TmdbNotFoundError extends TmdbClientError {
  public constructor(path: string) {
    super("TMDB_NOT_FOUND", `TMDB resource not found for path: ${path}`, 404);
    this.name = "TmdbNotFoundError";
  }
}

export class TmdbRateLimitError extends TmdbClientError {
  public readonly retryAfterMs: number | null;

  public constructor(
    message = "TMDB rate limit exceeded after bounded retries.",
    retryAfterMs: number | null = null,
  ) {
    super("TMDB_RATE_LIMITED", message, 429);
    this.name = "TmdbRateLimitError";
    this.retryAfterMs = retryAfterMs;
  }
}

export class TmdbTimeoutError extends TmdbClientError {
  public readonly timeoutMs: number;

  public constructor(timeoutMs: number, options?: ErrorOptions) {
    super(
      "TMDB_TIMEOUT",
      `TMDB request timed out after ${timeoutMs}ms.`,
      504,
      options,
    );
    this.name = "TmdbTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

export class TmdbUpstreamError extends TmdbClientError {
  public readonly upstreamStatus: number | null;

  public constructor(
    message: string,
    upstreamStatus: number | null = null,
    options?: ErrorOptions,
  ) {
    super("TMDB_UPSTREAM_ERROR", message, 502, options);
    this.name = "TmdbUpstreamError";
    this.upstreamStatus = upstreamStatus;
  }
}

export class TmdbMalformedResponseError extends TmdbClientError {
  public constructor(message: string, options?: ErrorOptions) {
    super("TMDB_MALFORMED_RESPONSE", message, 502, options);
    this.name = "TmdbMalformedResponseError";
  }
}

// ------------------------------------------------------------------------------
// URL, Cache Key & Retry Helpers
// ------------------------------------------------------------------------------

function isIdempotentMethod(method: TmdbHttpMethod): boolean {
  return method === "GET" || method === "HEAD";
}

function isRetryableStatus(status: number): boolean {
  return status === 429 || status === 502 || status === 503 || status === 504;
}

export function assertPositiveIntId(value: number, fieldName = "id"): number {
  if (!Number.isInteger(value) || value <= 0) {
    throw new TmdbValidationError(
      `Invalid ${fieldName}: expected a positive integer.`,
    );
  }
  return value;
}

/**
 * Validates and builds a deterministic TMDB API v3 URL with lexicographically
 * sorted query parameters so Next.js Data Cache keys capture every active
 * parameter (`region`, `language`, `page`, filters) consistently.
 */
export function buildTmdbUrl(
  endpointPath: string,
  query?: TmdbQueryParams,
): string {
  const trimmedPath = endpointPath.trim();

  if (
    !trimmedPath.startsWith("/") ||
    trimmedPath.startsWith("//") ||
    trimmedPath.includes("..") ||
    trimmedPath.includes("\\") ||
    trimmedPath.includes("?") ||
    trimmedPath.includes("#") ||
    /^[a-zA-Z][a-zA-Z\d+\-.]*:/.test(trimmedPath)
  ) {
    throw new TmdbValidationError(
      `Invalid TMDB endpoint path: "${endpointPath}".`,
    );
  }

  const url = new URL(`${TMDB_API_BASE_URL}${trimmedPath}`);

  if (query) {
    const sortedKeys = Object.keys(query).sort((a, b) => a.localeCompare(b));
    for (const key of sortedKeys) {
      const value = query[key];
      if (value === undefined || value === null) {
        continue;
      }
      const stringValue = String(value).trim();
      if (stringValue.length === 0) {
        continue;
      }
      url.searchParams.set(key, stringValue);
    }
  }

  return url.toString();
}

/**
 * Parses HTTP `Retry-After` (delta seconds or HTTP-date) bounded to `[0, maxDelayMs]`.
 */
export function parseRetryAfterMs(
  headerValue: string | null,
  maxDelayMs: number,
  nowMs: number = Date.now(),
): number | null {
  if (!headerValue) {
    return null;
  }

  const trimmed = headerValue.trim();
  if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
    const seconds = Number(trimmed);
    if (!Number.isFinite(seconds) || seconds < 0) {
      return null;
    }
    return Math.min(maxDelayMs, Math.round(seconds * 1_000));
  }

  const parsedDateMs = Date.parse(trimmed);
  if (Number.isNaN(parsedDateMs)) {
    return null;
  }

  return Math.min(maxDelayMs, Math.max(0, parsedDateMs - nowMs));
}

function computeExponentialBackoffMs(
  attempt: number,
  baseDelayMs: number,
  maxDelayMs: number,
): number {
  const exponential = baseDelayMs * 2 ** attempt;
  const jitter = Math.round(Math.random() * Math.min(150, baseDelayMs));
  return Math.min(maxDelayMs, exponential + jitter);
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function isAbortError(error: unknown): boolean {
  return (
    (error instanceof DOMException && error.name === "AbortError") ||
    (error instanceof Error && error.name === "AbortError")
  );
}

function buildFetchCacheInit(
  method: TmdbHttpMethod,
  cachePolicy: TmdbCachePolicy,
  revalidateSeconds: number,
  cacheTags?: readonly string[],
): RequestInit & { next?: { revalidate?: number; tags?: string[] } } {
  // Never cache non-idempotent requests or explicitly uncacheable queries (e.g., user search).
  if (!isIdempotentMethod(method) || cachePolicy === "no-store") {
    return { cache: "no-store" };
  }

  const safeRevalidate = Math.max(0, Math.floor(revalidateSeconds));
  const nextConfig: { revalidate: number; tags?: string[] } = {
    revalidate: safeRevalidate,
  };

  if (cacheTags && cacheTags.length > 0) {
    nextConfig.tags = [...cacheTags];
  }

  return {
    cache: "force-cache",
    next: nextConfig,
  };
}

// ------------------------------------------------------------------------------
// Core Server-Only TMDB Fetch Wrapper
// ------------------------------------------------------------------------------

/**
 * Executes an authenticated, server-only TMDB API v3 request with:
 * - Strict Bearer token injection via `requireTmdbReadAccessToken()`
 * - No user-specific headers/cookies (safe shared cache isolation)
 * - Bounded retries for idempotent GET/HEAD requests only
 * - `Retry-After` & exponential backoff with jitter
 * - `AbortController` timeouts and optional Zod schema validation
 */
export async function tmdbRequest<T>(
  endpointPath: string,
  options: TmdbRequestOptions<T> = {},
): Promise<T> {
  const method: TmdbHttpMethod = options.method ?? "GET";
  const cachePolicy: TmdbCachePolicy =
    options.cachePolicy ?? (isIdempotentMethod(method) ? "public-cached" : "no-store");
  const revalidateSeconds =
    options.revalidateSeconds ?? DEFAULT_REVALIDATE_SECONDS;
  const timeoutMs = Math.max(100, options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
  const baseRetryDelayMs = Math.max(
    0,
    options.baseRetryDelayMs ?? DEFAULT_BASE_RETRY_DELAY_MS,
  );
  const maxRetryDelayMs = Math.max(
    baseRetryDelayMs,
    options.maxRetryDelayMs ?? DEFAULT_MAX_RETRY_DELAY_MS,
  );
  const sleep = options.sleep ?? defaultSleep;

  // Non-idempotent requests (POST/PUT/PATCH/DELETE) must NEVER be retried.
  const requestedRetries = Math.min(
    MAX_ALLOWED_RETRIES,
    Math.max(0, options.maxRetries ?? DEFAULT_MAX_RETRIES),
  );
  const effectiveMaxRetries = isIdempotentMethod(method) ? requestedRetries : 0;

  const url = buildTmdbUrl(endpointPath, options.query);
  const token = requireTmdbReadAccessToken();

  const headers: Record<string, string> = {
    Authorization: `Bearer ${token}`,
    Accept: "application/json",
  };

  let serializedBody: string | undefined;
  if (options.body !== undefined) {
    if (isIdempotentMethod(method)) {
      throw new TmdbValidationError(
        `Request body is not allowed for ${method} requests.`,
      );
    }
    headers["Content-Type"] = "application/json;charset=utf-8";
    serializedBody = JSON.stringify(options.body);
  }

  const cacheInit = buildFetchCacheInit(
    method,
    cachePolicy,
    revalidateSeconds,
    options.cacheTags,
  );

  for (let attempt = 0; attempt <= effectiveMaxRetries; attempt++) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => {
      controller.abort();
    }, timeoutMs);

    try {
      const response = await fetch(url, {
        method,
        headers,
        body: serializedBody,
        signal: controller.signal,
        ...cacheInit,
      });

      if (response.ok) {
        let rawJson: unknown;
        try {
          rawJson = await response.json();
        } catch (parseError) {
          throw new TmdbMalformedResponseError(
            `TMDB returned invalid JSON for ${endpointPath}.`,
            { cause: parseError },
          );
        }

        if (options.schema) {
          const parsed = options.schema.safeParse(rawJson);
          if (!parsed.success) {
            throw new TmdbMalformedResponseError(
              `TMDB response schema validation failed for ${endpointPath}: ${parsed.error.issues[0]?.message ?? "invalid shape"}`,
            );
          }
          return parsed.data;
        }

        return rawJson as T;
      }

      if (response.status === 401 || response.status === 403) {
        throw new TmdbInvalidCredentialsError(
          `TMDB authentication failed with HTTP ${response.status}.`,
          response.status,
        );
      }

      if (response.status === 404) {
        throw new TmdbNotFoundError(endpointPath);
      }

      if (response.status === 400 || response.status === 422) {
        throw new TmdbValidationError(
          `TMDB rejected request parameters for ${endpointPath} (HTTP ${response.status}).`,
        );
      }

      const retryAfterMs =
        response.status === 429
          ? parseRetryAfterMs(
              response.headers.get("retry-after"),
              maxRetryDelayMs,
            )
          : null;

      if (isRetryableStatus(response.status) && attempt < effectiveMaxRetries) {
        const delayMs =
          retryAfterMs ??
          computeExponentialBackoffMs(
            attempt,
            baseRetryDelayMs,
            maxRetryDelayMs,
          );
        await sleep(delayMs);
        continue;
      }

      if (response.status === 429) {
        throw new TmdbRateLimitError(
          `TMDB rate limit (HTTP 429) persisted after ${effectiveMaxRetries + 1} attempt(s).`,
          retryAfterMs,
        );
      }

      throw new TmdbUpstreamError(
        `TMDB upstream failure for ${endpointPath} (HTTP ${response.status}).`,
        response.status,
      );
    } catch (error) {
      if (error instanceof TmdbClientError) {
        throw error;
      }

      const timedOut = isAbortError(error);
      if (attempt < effectiveMaxRetries) {
        const delayMs = computeExponentialBackoffMs(
          attempt,
          baseRetryDelayMs,
          maxRetryDelayMs,
        );
        await sleep(delayMs);
        continue;
      }

      if (timedOut) {
        throw new TmdbTimeoutError(timeoutMs, { cause: error });
      }

      throw new TmdbUpstreamError(
        `TMDB network request failed for ${endpointPath}.`,
        null,
        { cause: error },
      );
    } finally {
      clearTimeout(timeoutId);
    }
  }

  // Unreachable safeguard for strict TypeScript control-flow exhaustiveness
  throw new TmdbUpstreamError(`TMDB request failed unexpectedly for ${endpointPath}.`);
}

export const tmdbFetch = tmdbRequest;
