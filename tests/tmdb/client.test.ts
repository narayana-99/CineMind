import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { ServerSecretMissingError } from "@/lib/env.server";
import {
  assertPositiveIntId,
  buildTmdbUrl,
  parseRetryAfterMs,
  TmdbInvalidCredentialsError,
  TmdbMalformedResponseError,
  TmdbNotFoundError,
  TmdbRateLimitError,
  tmdbRequest,
  TmdbTimeoutError,
  TmdbUpstreamError,
  TmdbValidationError,
} from "@/lib/tmdb/client";

describe("Phase 3.2.1 TMDB Client Foundation", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.TMDB_READ_ACCESS_TOKEN = "tmdb-test-bearer-token";
    global.fetch = mockFetch;
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
  });

  describe("URL Building, Parameter Inclusion & Validation", () => {
    it("deterministically sorts query parameters including region, language, pagination, and filters", () => {
      const urlA = buildTmdbUrl("/discover/movie", {
        region: "IN",
        language: "en-US",
        page: 2,
        with_genres: "878,12",
        ignoredNull: null,
        ignoredUndefined: undefined,
        ignoredEmpty: "   ",
      });

      const urlB = buildTmdbUrl("/discover/movie", {
        page: 2,
        with_genres: "878,12",
        language: "en-US",
        region: "IN",
      });

      const urlDifferentRegion = buildTmdbUrl("/discover/movie", {
        page: 2,
        with_genres: "878,12",
        language: "en-US",
        region: "US",
      });

      expect(urlA).toBe(urlB);
      expect(urlA).toBe(
        "https://api.themoviedb.org/3/discover/movie?language=en-US&page=2&region=IN&with_genres=878%2C12",
      );
      expect(urlDifferentRegion).not.toBe(urlA);
    });

    it("rejects unsafe paths and non-positive integer IDs", () => {
      expect(() => buildTmdbUrl("../account")).toThrow(TmdbValidationError);
      expect(() => buildTmdbUrl("https://evil.com/movie")).toThrow(
        TmdbValidationError,
      );
      expect(() => buildTmdbUrl("/movie/550?api_key=leak")).toThrow(
        TmdbValidationError,
      );
      expect(() => buildTmdbUrl("//evil.com")).toThrow(TmdbValidationError);

      expect(assertPositiveIntId(27205)).toBe(27205);
      expect(() => assertPositiveIntId(0)).toThrow(TmdbValidationError);
      expect(() => assertPositiveIntId(-5)).toThrow(TmdbValidationError);
      expect(() => assertPositiveIntId(12.5)).toThrow(TmdbValidationError);
    });
  });

  describe("Auth, Caching & Successful Requests", () => {
    it("sends Bearer auth, omits user cookies/headers, and applies public-cached Next.js fetch options", async () => {
      const schema = z.object({ id: z.number(), title: z.string() });
      mockFetch.mockResolvedValueOnce(
        new Response(JSON.stringify({ id: 27205, title: "Inception" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

      const data = await tmdbRequest("/movie/27205", {
        query: { language: "en-US", region: "IN" },
        revalidateSeconds: 3600,
        cacheTags: ["tmdb:movie:27205"],
        schema,
      });

      expect(data).toEqual({ id: 27205, title: "Inception" });
      expect(mockFetch).toHaveBeenCalledTimes(1);

      const [calledUrl, calledInit] = mockFetch.mock.calls[0] ?? [];
      expect(calledUrl).toBe(
        "https://api.themoviedb.org/3/movie/27205?language=en-US&region=IN",
      );
      expect(calledInit).toMatchObject({
        method: "GET",
        cache: "force-cache",
        headers: {
          Authorization: "Bearer tmdb-test-bearer-token",
          Accept: "application/json",
        },
        next: {
          revalidate: 3600,
          tags: ["tmdb:movie:27205"],
        },
      });
    });

    it("supports no-store cache policy so user-driven queries never enter shared cache", async () => {
      mockFetch.mockResolvedValueOnce(
        new Response(JSON.stringify({ results: [] }), { status: 200 }),
      );

      await tmdbRequest("/search/multi", {
        query: { query: "dune", page: 1 },
        cachePolicy: "no-store",
      });

      const [, calledInit] = mockFetch.mock.calls[0] ?? [];
      expect(calledInit?.cache).toBe("no-store");
      expect((calledInit as { next?: unknown } | undefined)?.next).toBeUndefined();
    });

    it("throws ServerSecretMissingError when TMDB_READ_ACCESS_TOKEN is missing", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;

      await expect(tmdbRequest("/movie/popular")).rejects.toThrow(
        ServerSecretMissingError,
      );
      expect(mockFetch).not.toHaveBeenCalled();
    });
  });

  describe("Typed Errors, Rate Limits & Bounded Retry Policy", () => {
    it("throws TmdbInvalidCredentialsError on 401/403 without retrying", async () => {
      mockFetch.mockResolvedValueOnce(
        new Response(JSON.stringify({ status_message: "Invalid API key" }), {
          status: 401,
        }),
      );

      await expect(tmdbRequest("/movie/popular")).rejects.toThrow(
        TmdbInvalidCredentialsError,
      );
      expect(mockFetch).toHaveBeenCalledTimes(1);
    });

    it("throws TmdbNotFoundError on 404 without retrying", async () => {
      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 404 }));

      await expect(tmdbRequest("/movie/999999999")).rejects.toThrow(
        TmdbNotFoundError,
      );
      expect(mockFetch).toHaveBeenCalledTimes(1);
    });

    it("parses Retry-After seconds and HTTP-dates within bounded limits", () => {
      expect(parseRetryAfterMs("2", 5000)).toBe(2000);
      expect(parseRetryAfterMs("60", 5000)).toBe(5000);
      expect(parseRetryAfterMs("invalid", 5000)).toBeNull();

      const now = Date.UTC(2026, 11, 12, 10, 0, 0);
      const futureHeader = new Date(now + 2000).toUTCString();
      expect(parseRetryAfterMs(futureHeader, 5000, now)).toBe(2000);
    });

    it("respects Retry-After on 429 and succeeds on retry", async () => {
      const sleepSpy = vi.fn<(ms: number) => Promise<void>>(async () => {});

      mockFetch
        .mockResolvedValueOnce(
          new Response("{}", {
            status: 429,
            headers: { "Retry-After": "1" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ ok: true }), { status: 200 }),
        );

      const res = await tmdbRequest<{ ok: boolean }>("/trending/movie/week", {
        maxRetries: 2,
        sleep: sleepSpy,
      });

      expect(res).toEqual({ ok: true });
      expect(mockFetch).toHaveBeenCalledTimes(2);
      expect(sleepSpy).toHaveBeenCalledWith(1000);
    });

    it("throws TmdbRateLimitError once bounded retries are exhausted", async () => {
      const sleepSpy = vi.fn<(ms: number) => Promise<void>>(async () => {});

      mockFetch.mockImplementation(
        async () =>
          new Response("{}", {
            status: 429,
            headers: { "Retry-After": "2" },
          }),
      );

      // Even if caller passes 99, retries are bounded to MAX_ALLOWED_RETRIES (3) -> 4 total attempts
      await expect(
        tmdbRequest("/movie/popular", {
          maxRetries: 99,
          sleep: sleepSpy,
        }),
      ).rejects.toThrow(TmdbRateLimitError);

      expect(mockFetch).toHaveBeenCalledTimes(4);
      expect(sleepSpy).toHaveBeenCalledTimes(3);
    });

    it("never retries non-idempotent requests (POST/DELETE)", async () => {
      const sleepSpy = vi.fn<(ms: number) => Promise<void>>(async () => {});
      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 503 }));

      await expect(
        tmdbRequest("/account/1/watchlist", {
          method: "POST",
          body: { media_type: "movie", media_id: 550, watchlist: true },
          maxRetries: 3,
          sleep: sleepSpy,
        }),
      ).rejects.toThrow(TmdbUpstreamError);

      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(sleepSpy).not.toHaveBeenCalled();

      const [, init] = mockFetch.mock.calls[0] ?? [];
      expect(init?.cache).toBe("no-store");
    });

    it("retries transient timeouts and throws TmdbTimeoutError when exhausted", async () => {
      const sleepSpy = vi.fn<(ms: number) => Promise<void>>(async () => {});
      const abortErr = new DOMException("Aborted", "AbortError");

      mockFetch.mockRejectedValue(abortErr);

      await expect(
        tmdbRequest("/movie/popular", {
          maxRetries: 1,
          timeoutMs: 250,
          baseRetryDelayMs: 10,
          sleep: sleepSpy,
        }),
      ).rejects.toThrow(TmdbTimeoutError);

      expect(mockFetch).toHaveBeenCalledTimes(2);
      expect(sleepSpy).toHaveBeenCalledTimes(1);
    });

    it("throws TmdbMalformedResponseError on invalid JSON or schema mismatch", async () => {
      mockFetch.mockResolvedValueOnce(
        new Response("not-valid-json", { status: 200 }),
      );

      await expect(tmdbRequest("/movie/27205")).rejects.toThrow(
        TmdbMalformedResponseError,
      );

      mockFetch.mockResolvedValueOnce(
        new Response(JSON.stringify({ id: "wrong-type" }), { status: 200 }),
      );

      await expect(
        tmdbRequest("/movie/27205", {
          schema: z.object({ id: z.number() }),
        }),
      ).rejects.toThrow(TmdbMalformedResponseError);
    });
  });
});
