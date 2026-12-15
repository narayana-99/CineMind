import { describe, expect, it, vi } from "vitest";
import { z } from "zod";
import {
  ApiBodyTooLargeError,
  ApiRateLimitedError,
  ApiUnsupportedContentTypeError,
  MAX_JSON_BODY_BYTES,
  readBoundedJsonBody,
} from "@/lib/api/body-reader";
import {
  mapApiErrorToNextResponse,
  mapErrorToSafeApiPayload,
  redactDiagnosticText,
} from "@/lib/api/error-mapper";
import {
  resolveRateLimitIdentity,
  SlidingWindowRateLimiter,
} from "@/lib/api/rate-limiter";
import { SupabaseNotConfiguredError } from "@/lib/env";
import { ServerSecretMissingError } from "@/lib/env.server";
import {
  TmdbInvalidCredentialsError,
  TmdbMalformedResponseError,
  TmdbNotFoundError,
  TmdbRateLimitError,
  TmdbTimeoutError,
  TmdbUpstreamError,
  TmdbValidationError,
} from "@/lib/tmdb/client";

function makeStreamRequest(
  chunks: readonly Uint8Array[],
  headers: Record<string, string> = { "content-type": "application/json" },
): Request {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) {
        controller.enqueue(c);
      }
      controller.close();
    },
  });
  return new Request("http://localhost:3000/api/recommendations", {
    method: "POST",
    headers,
    body: stream,
    // Required by Node fetch/undici Request for ReadableStream bodies
    duplex: "half",
  } as RequestInit);
}

describe("Task 11.3: Bounded Body Reader, Rate Limiter & Safe Error Mapper", () => {
  describe("readBoundedJsonBody (128 KiB Streaming Limit)", () => {
    it("parses valid JSON up to exactly 128 KiB with or without Content-Length", async () => {
      const prefix = '{"pad":"';
      const suffix = '"}';
      const fillLen = MAX_JSON_BODY_BYTES - prefix.length - suffix.length;
      const exactBytes = new TextEncoder().encode(
        `${prefix}${"a".repeat(fillLen)}${suffix}`,
      );
      expect(exactBytes.byteLength).toBe(MAX_JSON_BODY_BYTES);

      const reqWithoutLen = makeStreamRequest([exactBytes]);
      const parsed = (await readBoundedJsonBody(reqWithoutLen)) as {
        pad: string;
      };
      expect(parsed.pad.length).toBe(fillLen);
    });

    it("rejects empty, malformed JSON, and unsupported content types cleanly", async () => {
      await expect(
        readBoundedJsonBody(
          makeStreamRequest([], { "content-type": "text/plain" }),
        ),
      ).rejects.toThrow(ApiUnsupportedContentTypeError);

      await expect(
        readBoundedJsonBody(
          new Request("http://localhost:3000/api/recommendations", {
            method: "POST",
            headers: { "content-type": "application/json" },
          }),
        ),
      ).rejects.toMatchObject({ statusCode: 400, code: "EMPTY_BODY" });

      await expect(
        readBoundedJsonBody(
          makeStreamRequest([new TextEncoder().encode("   \n  ")]),
        ),
      ).rejects.toMatchObject({ statusCode: 400, code: "EMPTY_BODY" });

      await expect(
        readBoundedJsonBody(
          makeStreamRequest([new TextEncoder().encode("{not valid json")]),
        ),
      ).rejects.toMatchObject({ statusCode: 400, code: "INVALID_JSON" });
    });

    it("enforces 128 KiB limit early on misleading Content-Length without buffering remaining chunks", async () => {
      let pulls = 0;
      let cancelled = false;
      const halfLimitPlusOne = new Uint8Array(65_537).fill(97); // 2 pulls = 131,074 > 131,072

      const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
          pulls++;
          controller.enqueue(halfLimitPlusOne);
          if (pulls >= 10) {
            controller.close();
          }
        },
        cancel() {
          cancelled = true;
        },
      });

      const lyingReq = new Request("http://localhost:3000/api/recommendations", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "content-length": "50", // intentionally lying header!
        },
        body: stream,
        duplex: "half",
      } as RequestInit);

      await expect(readBoundedJsonBody(lyingReq)).rejects.toThrow(
        ApiBodyTooLargeError,
      );
      expect(cancelled).toBe(true);
      expect(pulls).toBeLessThanOrEqual(3); // aborted early, never read all 10 chunks
    });

    it("rejects immediately when advisory Content-Length exceeds 128 KiB", async () => {
      const bigHeaderReq = makeStreamRequest(
        [new TextEncoder().encode("{}")],
        {
          "content-type": "application/json",
          "content-length": String(MAX_JSON_BODY_BYTES + 1),
        },
      );
      await expect(readBoundedJsonBody(bigHeaderReq)).rejects.toThrow(
        ApiBodyTooLargeError,
      );
    });
  });

  describe("SlidingWindowRateLimiter & Identity Isolation", () => {
    it("enforces separate guest vs authenticated policies with deterministic clock & Retry-After", () => {
      let nowMs = 1_000_000;
      const limiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 2, windowMs: 10_000 },
        authenticated: { maxRequests: 4, windowMs: 10_000 },
        now: () => nowMs,
      });

      const guest1 = resolveRateLimitIdentity({
        authenticatedUserId: null,
        remoteIp: "203.0.113.10",
      });
      const auth1 = resolveRateLimitIdentity({
        authenticatedUserId: "user-abc",
      });

      expect(guest1.tier).toBe("guest");
      expect(auth1.tier).toBe("authenticated");
      expect(guest1.key).not.toBe(auth1.key);

      // Guest allows 2 within 10s
      expect(limiter.consume(guest1.key, guest1.tier).allowed).toBe(true);
      nowMs += 2_000;
      expect(limiter.consume(guest1.key, guest1.tier).allowed).toBe(true);
      const blocked = limiter.consume(guest1.key, guest1.tier);
      expect(blocked.allowed).toBe(false);
      expect(blocked.remaining).toBe(0);
      expect(blocked.retryAfterSeconds).toBe(8); // first call at 1,000,000 + 10,000 - 1,002,000 = 8s

      // Auth user remains unaffected and has independent higher limit (4)
      expect(limiter.consume(auth1.key, auth1.tier).allowed).toBe(true);
      expect(limiter.consume(auth1.key, auth1.tier).remaining).toBe(2);

      // Window expiration restores guest slot deterministically
      nowMs += 8_001; // > 10s past first request
      const reopened = limiter.consume(guest1.key, guest1.tier);
      expect(reopened.allowed).toBe(true);
    });

    it("ignores untrusted forwarding headers unless trustProxyHeaders is enabled", () => {
      const untrustedA = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "1.1.1.1" },
        trustProxyHeaders: false,
      });
      const untrustedB = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "2.2.2.2" },
        trustProxyHeaders: false,
      });
      expect(untrustedA.key).toBe("guest:anonymous");
      expect(untrustedB.key).toBe("guest:anonymous");

      const trustedA = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "1.1.1.1, 10.0.0.1" },
        trustProxyHeaders: true,
      });
      const trustedB = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "2.2.2.2" },
        trustProxyHeaders: true,
      });
      expect(trustedA.key).not.toBe(trustedB.key);
    });

    it("bounds key map to maxKeys and prunes expired entries safely", () => {
      let nowMs = 10_000;
      const limiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 5, windowMs: 5_000 },
        maxKeys: 3,
        now: () => nowMs,
      });

      limiter.consume("k1", "guest");
      limiter.consume("k2", "guest");
      limiter.consume("k3", "guest");
      expect(limiter.size).toBe(3);

      // Advance past window expiry -> adding k4 prunes expired keys first
      nowMs += 6_000;
      limiter.consume("k4", "guest");
      expect(limiter.size).toBe(1);

      // Fill while active -> size never exceeds maxKeys
      limiter.consume("k5", "guest");
      limiter.consume("k6", "guest");
      limiter.consume("k7", "guest");
      expect(limiter.size).toBe(3);
    });
  });

  describe("Safe API Error Mapping & Redaction", () => {
    it("maps all TMDB, configuration, validation, rate-limit, and unknown errors safely", async () => {
      const zodSample = z.object({ page: z.number() }).safeParse({ page: "x" });
      expect(zodSample.success).toBe(false);
      if (!zodSample.success) {
        expect(mapErrorToSafeApiPayload(zodSample.error)).toMatchObject({
          statusCode: 400,
          body: { error: { code: "INVALID_REQUEST" } },
        });
      }

      expect(
        mapErrorToSafeApiPayload(new ApiBodyTooLargeError()),
      ).toMatchObject({
        statusCode: 413,
        body: { error: { code: "PAYLOAD_TOO_LARGE" } },
      });
      expect(
        mapErrorToSafeApiPayload(new ApiUnsupportedContentTypeError()),
      ).toMatchObject({
        statusCode: 415,
        body: { error: { code: "UNSUPPORTED_MEDIA_TYPE" } },
      });
      expect(
        mapErrorToSafeApiPayload(new ApiRateLimitedError(14)),
      ).toMatchObject({
        statusCode: 429,
        retryAfterSeconds: 14,
        body: { error: { code: "RATE_LIMITED" } },
      });
      expect(
        mapErrorToSafeApiPayload(
          new ServerSecretMissingError("TMDB_READ_ACCESS_TOKEN"),
        ),
      ).toMatchObject({
        statusCode: 503,
        body: { error: { code: "TMDB_NOT_CONFIGURED" } },
      });
      expect(
        mapErrorToSafeApiPayload(
          new ServerSecretMissingError("SUPABASE_SERVICE_ROLE_KEY"),
        ),
      ).toMatchObject({
        statusCode: 500,
        body: { error: { code: "INTERNAL_SERVER_ERROR" } },
      });
      expect(
        mapErrorToSafeApiPayload(new SupabaseNotConfiguredError()),
      ).toMatchObject({
        statusCode: 503,
        body: { error: { code: "SUPABASE_NOT_CONFIGURED" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbValidationError("bad page")),
      ).toMatchObject({
        statusCode: 400,
        body: { error: { code: "INVALID_REQUEST" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbInvalidCredentialsError()),
      ).toMatchObject({
        statusCode: 502,
        body: { error: { code: "TMDB_INVALID_CREDENTIALS" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbNotFoundError("/movie/0")),
      ).toMatchObject({
        statusCode: 404,
        body: { error: { code: "TMDB_NOT_FOUND" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbRateLimitError("429", 3_200)),
      ).toMatchObject({
        statusCode: 429,
        retryAfterSeconds: 4,
        body: { error: { code: "TMDB_RATE_LIMITED" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbTimeoutError(8_000)),
      ).toMatchObject({
        statusCode: 504,
        body: { error: { code: "TMDB_TIMEOUT" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbUpstreamError("upstream", 503)),
      ).toMatchObject({
        statusCode: 502,
        body: { error: { code: "TMDB_UPSTREAM_ERROR" } },
      });
      expect(
        mapErrorToSafeApiPayload(new TmdbMalformedResponseError("bad shape")),
      ).toMatchObject({
        statusCode: 502,
        body: { error: { code: "TMDB_MALFORMED_RESPONSE" } },
      });

      // Unknown error with sensitive internals must NEVER leak path, token, or hash
      const logged: Array<Record<string, unknown>> = [];
      const loggerSpy = vi.fn(
        (_msg: string, details: Readonly<Record<string, unknown>>) => {
          logged.push(details);
        },
      );
      const dirtyError = new Error(
        "Failed reading D:\\CineMind\\ml\\data\\artifacts\\manifest.json with Bearer eyJhbGciOiJIUzI1NiJ9.payload12345.sig and hash 5072c5eae0f4ec76028c220b3a0bf13f4add379fc697ce4f17fc89801e1be899",
      );

      const response = mapApiErrorToNextResponse(dirtyError, {
        route: "/api/recommendations",
        logger: loggerSpy,
      });
      expect(response.status).toBe(500);
      expect(response.headers.get("Cache-Control")).toBe("no-store");
      const jsonText = JSON.stringify(await response.json());
      expect(jsonText).not.toContain("CineMind");
      expect(jsonText).not.toContain("eyJ");
      expect(jsonText).not.toContain("5072c5");

      expect(loggerSpy).toHaveBeenCalledTimes(1);
      const loggedDetail = String(logged[0]?.detail ?? "");
      expect(loggedDetail).not.toContain("eyJhbGciOiJIUzI1NiJ9");
      expect(loggedDetail).not.toContain("D:\\CineMind");
      expect(loggedDetail).not.toContain(
        "5072c5eae0f4ec76028c220b3a0bf13f4add379fc697ce4f17fc89801e1be899",
      );
      expect(redactDiagnosticText("TMDB_READ_ACCESS_TOKEN=supersecret123")).toBe(
        "TMDB_READ_ACCESS_TOKEN=[REDACTED]",
      );

      // Rate-limit NextResponse emits Retry-After header cleanly
      const rateResp = mapApiErrorToNextResponse(
        new TmdbRateLimitError("limited", 2_500),
        { logger: loggerSpy },
      );
      expect(rateResp.status).toBe(429);
      expect(rateResp.headers.get("Retry-After")).toBe("3");
    });
  });
});
