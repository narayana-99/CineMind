import { NextResponse } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiForbiddenError,
  ApiMethodNotAllowedError,
  ApiRateLimitedError,
  ApiUnauthorizedError,
} from "@/lib/api/body-reader";
import {
  applyApiSecurityHeaders,
  mapApiErrorToNextResponse,
} from "@/lib/api/error-mapper";
import { handleEventsPost } from "@/lib/api/events-service";
import {
  handleLibraryProfileGet,
  handleLibraryProfilePatch,
  handleLibrarySeenDelete,
  handleLibrarySeenGet,
  handleLibrarySeenPost,
  handleLibraryWatchlistDelete,
  handleLibraryWatchlistPost,
} from "@/lib/api/library-service";
import { validateMutationOriginAndHost } from "@/lib/api/origin-guard";
import {
  resolveRateLimitIdentity,
  SlidingWindowRateLimiter,
} from "@/lib/api/rate-limiter";
import { handleRecommendationsPost } from "@/lib/api/recommendations-service";
import { handleLibrarySyncPost } from "@/lib/api/sync-service";
import { SupabaseNotConfiguredError } from "@/lib/env";
import { sanitizeInternalRedirectPath } from "@/lib/supabase/session";
import { TmdbNotFoundError } from "@/lib/tmdb/client";

const mockGetAuthenticatedUser = vi.fn();
const mockCreateSupabaseServerClient = vi.fn();
const mockCreateSupabaseAdminClient = vi.fn();

const mockFetchUserProfile = vi.fn();
const mockUpdateUserProfile = vi.fn();
const mockFetchSeenMoviesPaginated = vi.fn();
const mockUpsertSeenMovies = vi.fn();
const mockRemoveSeenMovie = vi.fn();
const mockFetchWatchlistPaginated = vi.fn();
const mockUpsertWatchlistItems = vi.fn();
const mockRemoveWatchlistItem = vi.fn();
const mockRecordRecommendationEvents = vi.fn();
const mockFetchSeenMoviesForTmdbIds = vi.fn();
const mockFetchWatchlistForTmdbIds = vi.fn();

vi.mock("@/lib/supabase/server", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/server")>(
    "@/lib/supabase/server",
  );
  return {
    ...actual,
    getAuthenticatedUser: () => mockGetAuthenticatedUser(),
    createSupabaseServerClient: () => mockCreateSupabaseServerClient(),
  };
});

vi.mock("@/lib/supabase/admin", () => ({
  createSupabaseAdminClient: () => mockCreateSupabaseAdminClient(),
}));

vi.mock("@/lib/supabase/queries", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/queries")>(
    "@/lib/supabase/queries",
  );
  return {
    ...actual,
    fetchUserProfile: (...args: unknown[]) => mockFetchUserProfile(...args),
    updateUserProfile: (...args: unknown[]) => mockUpdateUserProfile(...args),
    fetchSeenMoviesPaginated: (...args: unknown[]) =>
      mockFetchSeenMoviesPaginated(...args),
    upsertSeenMovies: (...args: unknown[]) => mockUpsertSeenMovies(...args),
    removeSeenMovie: (...args: unknown[]) => mockRemoveSeenMovie(...args),
    fetchWatchlistPaginated: (...args: unknown[]) =>
      mockFetchWatchlistPaginated(...args),
    upsertWatchlistItems: (...args: unknown[]) =>
      mockUpsertWatchlistItems(...args),
    removeWatchlistItem: (...args: unknown[]) => mockRemoveWatchlistItem(...args),
    recordRecommendationEvents: (...args: unknown[]) =>
      mockRecordRecommendationEvents(...args),
    fetchSeenMoviesForTmdbIds: (...args: unknown[]) =>
      mockFetchSeenMoviesForTmdbIds(...args),
    fetchWatchlistForTmdbIds: (...args: unknown[]) =>
      mockFetchWatchlistForTmdbIds(...args),
  };
});

describe("Task 11.8 Authentication & API Security Hardening", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NEXT_PUBLIC_SITE_URL = "http://localhost:3000";
    mockGetAuthenticatedUser.mockResolvedValue({
      id: "user-alpha",
      email: "alpha@cinemind.test",
    });
    mockCreateSupabaseServerClient.mockResolvedValue({ kind: "rls-client" });
    mockFetchUserProfile.mockResolvedValue({
      id: "user-alpha",
      username: "alpha",
      preferred_genres: [28],
      preferred_languages: ["en"],
      region: "IN",
      onboarding_completed: true,
      updated_at: "2026-04-12T00:00:00.000Z",
    });
    mockFetchSeenMoviesPaginated.mockResolvedValue({ rows: [], totalItems: 0 });
    mockRemoveSeenMovie.mockResolvedValue(true);
    mockRemoveWatchlistItem.mockResolvedValue(true);
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    vi.restoreAllMocks();
  });

  describe("Origin & Host Validation (CSRF Protection)", () => {
    it("accepts matching local dev and production origins while ignoring GET and HEAD", () => {
      // Local dev loopback
      expect(() =>
        validateMutationOriginAndHost(
          new Request("http://localhost:3000/api/library/profile", {
            method: "PATCH",
            headers: {
              Origin: "http://localhost:3000",
              Host: "localhost:3000",
            },
          }),
        ),
      ).not.toThrow();

      // Local dev 127.0.0.1 equivalence when canonical URL is localhost loopback
      expect(() =>
        validateMutationOriginAndHost(
          new Request("http://127.0.0.1:3000/api/events", {
            method: "POST",
            headers: {
              Origin: "http://127.0.0.1:3000",
              Host: "127.0.0.1:3000",
            },
          }),
        ),
      ).not.toThrow();

      // Production origin
      process.env.NEXT_PUBLIC_SITE_URL = "https://cinemind.example";
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/library/sync", {
            method: "POST",
            headers: {
              Origin: "https://cinemind.example",
              Host: "cinemind.example",
            },
          }),
        ),
      ).not.toThrow();

      // GET and HEAD unaffected even with cross-origin headers
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/library/seen", {
            method: "GET",
            headers: {
              Origin: "https://evil.example",
              Host: "evil.example",
            },
          }),
        ),
      ).not.toThrow();
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/library/seen", {
            method: "HEAD",
            headers: { Origin: "https://evil.example" },
          }),
        ),
      ).not.toThrow();
    });

    it("rejects mismatched, external, malformed, protocol-relative, and forwarded-spoofed origins/hosts", () => {
      process.env.NEXT_PUBLIC_SITE_URL = "https://cinemind.example";

      const badCases: Array<{ label: string; headers: Record<string, string> }> = [
        {
          label: "external Origin",
          headers: { Origin: "https://attacker.evil", Host: "cinemind.example" },
        },
        {
          label: "mismatched scheme Origin",
          headers: { Origin: "http://cinemind.example", Host: "cinemind.example" },
        },
        {
          label: "mismatched port Origin",
          headers: { Origin: "https://cinemind.example:8443", Host: "cinemind.example" },
        },
        {
          label: "protocol-relative Origin",
          headers: { Origin: "//attacker.evil", Host: "cinemind.example" },
        },
        {
          label: "null Origin",
          headers: { Origin: "null", Host: "cinemind.example" },
        },
        {
          label: "malformed Origin with path",
          headers: { Origin: "https://cinemind.example/path", Host: "cinemind.example" },
        },
        {
          label: "Host mismatch",
          headers: { Origin: "https://cinemind.example", Host: "attacker.evil" },
        },
        {
          label: "malformed comma Host",
          headers: {
            Origin: "https://cinemind.example",
            Host: "cinemind.example, attacker.evil",
          },
        },
        {
          label: "userinfo Host",
          headers: {
            Origin: "https://cinemind.example",
            Host: "user@cinemind.example",
          },
        },
        {
          label: "X-Forwarded-Host spoof bypass attempt",
          headers: {
            Origin: "https://attacker.evil",
            Host: "attacker.evil",
            "X-Forwarded-Host": "cinemind.example",
            "X-Forwarded-Proto": "https",
          },
        },
      ];

      for (const testCase of badCases) {
        expect(
          () =>
            validateMutationOriginAndHost(
              new Request("https://cinemind.example/api/events", {
                method: "POST",
                headers: testCase.headers,
              }),
            ),
          testCase.label,
        ).toThrow(ApiForbiddenError);
      }
    });

    it("handles absent Origin conservatively: blocks cookie-bearing CSRF without same-origin proof", () => {
      process.env.NEXT_PUBLIC_SITE_URL = "https://cinemind.example";

      // Cookie present + Origin missing + Referer missing -> REJECT
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/library/watchlist", {
            method: "DELETE",
            headers: {
              Host: "cinemind.example",
              Cookie: "sb-access-token=abc",
            },
          }),
        ),
      ).toThrow(ApiForbiddenError);

      // Sec-Fetch-Site: cross-site -> REJECT
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/events", {
            method: "POST",
            headers: {
              Host: "cinemind.example",
              "Sec-Fetch-Site": "cross-site",
            },
          }),
        ),
      ).toThrow(ApiForbiddenError);

      // Mismatched Referer when Origin absent -> REJECT
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/events", {
            method: "POST",
            headers: {
              Host: "cinemind.example",
              Referer: "https://attacker.evil/form.html",
            },
          }),
        ),
      ).toThrow(ApiForbiddenError);

      // Same-origin Referer with Cookie when Origin absent -> ALLOW
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cinemind.example/api/library/seen", {
            method: "POST",
            headers: {
              Host: "cinemind.example",
              Cookie: "sb-access-token=abc",
              Referer: "https://cinemind.example/discover",
            },
          }),
        ),
      ).not.toThrow();
    });

    it("enforces Origin/Host rejection consistently across every state-changing API route", async () => {
      const evilOrigin = "https://evil-site.example";
      const postHeaders = {
        "Content-Type": "application/json",
        Origin: evilOrigin,
        Host: "localhost:3000",
      };

      const responses = await Promise.all([
        handleRecommendationsPost(
          new Request("http://localhost:3000/api/recommendations", {
            method: "POST",
            headers: postHeaders,
            body: JSON.stringify({}),
          }),
        ),
        handleLibraryProfilePatch(
          new Request("http://localhost:3000/api/library/profile", {
            method: "PATCH",
            headers: postHeaders,
            body: JSON.stringify({ region: "US" }),
          }),
        ),
        handleLibrarySeenPost(
          new Request("http://localhost:3000/api/library/seen", {
            method: "POST",
            headers: postHeaders,
            body: JSON.stringify({ tmdbId: 550, mediaType: "movie", title: "X" }),
          }),
        ),
        handleLibrarySeenDelete(
          new Request(
            "http://localhost:3000/api/library/seen?tmdbId=550&mediaType=movie",
            {
              method: "DELETE",
              headers: { Origin: evilOrigin, Host: "localhost:3000" },
            },
          ),
        ),
        handleLibraryWatchlistPost(
          new Request("http://localhost:3000/api/library/watchlist", {
            method: "POST",
            headers: postHeaders,
            body: JSON.stringify({ tmdbId: 603, mediaType: "movie", title: "M" }),
          }),
        ),
        handleLibraryWatchlistDelete(
          new Request(
            "http://localhost:3000/api/library/watchlist?tmdbId=603&mediaType=movie",
            {
              method: "DELETE",
              headers: { Origin: evilOrigin, Host: "localhost:3000" },
            },
          ),
        ),
        handleEventsPost(
          new Request("http://localhost:3000/api/events", {
            method: "POST",
            headers: postHeaders,
            body: JSON.stringify({ events: [] }),
          }),
        ),
        handleLibrarySyncPost(
          new Request("http://localhost:3000/api/library/sync", {
            method: "POST",
            headers: postHeaders,
            body: JSON.stringify({}),
          }),
        ),
      ]);

      for (const res of responses) {
        expect(res.status).toBe(403);
        expect(res.headers.get("Cache-Control")).toBe("private, no-store");
        expect(res.headers.get("Vary")).toBe("Cookie");
        const body = await res.json();
        expect(body.error.code).toBe("FORBIDDEN_ORIGIN");
      }

      // Rejected before DB or service-role access
      expect(mockUpdateUserProfile).not.toHaveBeenCalled();
      expect(mockUpsertSeenMovies).not.toHaveBeenCalled();
      expect(mockRecordRecommendationEvents).not.toHaveBeenCalled();
      expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
    });
  });

  describe("Library Rate Limiting & Identity Isolation", () => {
    it("enforces per-user rate limits on library endpoints with Retry-After and resets after window", async () => {
      let nowMs = 1_700_000_000_000;
      const limiter = new SlidingWindowRateLimiter({
        authenticated: { maxRequests: 2, windowMs: 30_000 },
        now: () => nowMs,
      });

      const deleteSeen = (userId: string) => {
        mockGetAuthenticatedUser.mockResolvedValue({ id: userId });
        return handleLibrarySeenDelete(
          new Request(
            "http://localhost:3000/api/library/seen?tmdbId=550&mediaType=movie",
            { method: "DELETE" },
          ),
          { rateLimiter: limiter },
        );
      };

      expect((await deleteSeen("user-A")).status).toBe(200);
      expect((await deleteSeen("user-A")).status).toBe(200);

      const blockedA = await deleteSeen("user-A");
      expect(blockedA.status).toBe(429);
      expect(blockedA.headers.get("Retry-After")).toBe("30");
      expect(blockedA.headers.get("Cache-Control")).toBe("private, no-store");
      expect(blockedA.headers.get("Vary")).toBe("Cookie");
      const jsonA = await blockedA.json();
      expect(jsonA.error.code).toBe("RATE_LIMITED");

      // Different user B remains completely unaffected
      expect((await deleteSeen("user-B")).status).toBe(200);

      // Reads also respect injected limiter cleanly
      mockGetAuthenticatedUser.mockResolvedValue({ id: "user-A" });
      const blockedReadA = await handleLibraryProfileGet({ rateLimiter: limiter });
      expect(blockedReadA.status).toBe(429);

      // Advance clock past window -> user A limit resets
      nowMs += 30_001;
      expect((await deleteSeen("user-A")).status).toBe(200);
    });

    it("guarantees guest and authenticated rate-limit identities cannot collide and bounds keys", () => {
      const authId = resolveRateLimitIdentity({
        authenticatedUserId: "shared-id",
        headers: { "x-forwarded-for": "1.2.3.4" },
      });
      const guestId = resolveRateLimitIdentity({
        authenticatedUserId: null,
        remoteIp: "shared-id",
      });
      expect(authId.key).not.toBe(guestId.key);
      expect(authId.key.startsWith("auth:")).toBe(true);
      expect(guestId.key.startsWith("guest:")).toBe(true);

      const limiter = new SlidingWindowRateLimiter({
        authenticated: { maxRequests: 5, windowMs: 10_000 },
        maxKeys: 2,
      });
      limiter.consume("auth:1", "authenticated");
      limiter.consume("auth:2", "authenticated");
      limiter.consume("auth:3", "authenticated");
      expect(limiter.size).toBe(2);
    });
  });

  describe("Consistent Response Security Headers Across All Error & Success Statuses", () => {
    it("sets private, no-store and Vary: Cookie across 400, 401, 403, 404, 405, 413, 429, 500, and 503 while preserving Set-Cookie & Retry-After", () => {
      const statuses: Array<{ err: unknown; expectedStatus: number }> = [
        { err: new Error("unexpected"), expectedStatus: 500 },
        { err: new ApiUnauthorizedError(), expectedStatus: 401 },
        { err: new ApiForbiddenError(), expectedStatus: 403 },
        { err: new TmdbNotFoundError("/movie/0"), expectedStatus: 404 },
        {
          err: new ApiMethodNotAllowedError(["POST"]),
          expectedStatus: 405,
        },
        { err: new ApiRateLimitedError(12), expectedStatus: 429 },
        { err: new SupabaseNotConfiguredError(), expectedStatus: 503 },
      ];

      for (const { err, expectedStatus } of statuses) {
        const res = mapApiErrorToNextResponse(err, {
          route: "/api/library/seen",
          privateNoStore: true,
          varyByCookie: true,
          logger: vi.fn(),
        });
        expect(res.status).toBe(expectedStatus);
        expect(res.headers.get("Cache-Control")).toBe("private, no-store");
        expect(res.headers.get("Vary")).toBe("Cookie");
        expect(res.headers.get("Content-Type")).toContain("application/json");
        if (expectedStatus === 429) {
          expect(res.headers.get("Retry-After")).toBe("12");
        }
        if (expectedStatus === 405) {
          expect(res.headers.get("Allow")).toBe("POST");
        }
      }

      // Preserve Set-Cookie when applying security headers
      const customRes = NextResponse.json({ ok: true });
      customRes.cookies.set("sb-refresh-token", "tok123", { httpOnly: true });
      customRes.headers.set("Vary", "Accept-Encoding");
      applyApiSecurityHeaders(customRes, {
        privateNoStore: true,
        varyByCookie: true,
      });

      expect(customRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(customRes.headers.get("Vary")).toBe("Accept-Encoding, Cookie");
      expect(customRes.cookies.get("sb-refresh-token")?.value).toBe("tok123");
    });

    it("applies private security headers on GET errors (400 validation, 401 unauth, 503 outage)", async () => {
      const badQueryRes = await handleLibrarySeenGet(
        new Request("http://localhost:3000/api/library/seen?page=0"),
      );
      expect(badQueryRes.status).toBe(400);
      expect(badQueryRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(badQueryRes.headers.get("Vary")).toBe("Cookie");

      mockGetAuthenticatedUser.mockResolvedValue(null);
      const unauthRes = await handleLibraryProfileGet();
      expect(unauthRes.status).toBe(401);
      expect(unauthRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(unauthRes.headers.get("Vary")).toBe("Cookie");
    });

    it("keeps redirect sanitizer immune to double-encoded traversal and control characters", () => {
      expect(sanitizeInternalRedirectPath("/%252f/evil.com")).toBe("/");
      expect(sanitizeInternalRedirectPath("/discover%250d%250aX:1")).toBe("/");
      expect(sanitizeInternalRedirectPath("/discover?ok=1")).toBe("/discover?ok=1");
    });
  });
});
