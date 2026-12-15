import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { handleAuthCallbackGet } from "@/lib/auth/callback-handler";
import { buildAuthCallbackRedirectUrl } from "@/lib/auth/client-auth";
import * as bodyReader from "@/lib/api/body-reader";
import { handleEventsPost } from "@/lib/api/events-service";
import { mapApiErrorToNextResponse } from "@/lib/api/error-mapper";
import {
  resolveCanonicalOriginForRedirect,
  validateMutationOriginAndHost,
  validateProductionOriginConfiguration,
} from "@/lib/api/origin-guard";
import {
  createEndpointRateLimiter,
  extractTrustedProxyClientIp,
  normalizeIpAddress,
  RateLimitBackendUnavailableError,
  resolveRateLimitIdentity,
  SlidingWindowRateLimiter,
  UpstashRedisRateLimiter,
} from "@/lib/api/rate-limiter";
import { handleRecommendationsPost } from "@/lib/api/recommendations-service";
import { handleLibrarySyncPost } from "@/lib/api/sync-service";
import { getSecurityRuntimeStatus } from "@/lib/env.server";

const mockGetAuthenticatedUser = vi.fn();
const mockCreateSupabaseServerClient = vi.fn();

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

describe("Task 11.11.25 — P0 Multi-User Security Remediation", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NEXT_PUBLIC_SITE_URL = "http://localhost:3000";
    delete process.env.ALLOWED_APP_ORIGINS;
    delete process.env.ENFORCE_PRODUCTION_ORIGINS;
    delete process.env.UPSTASH_REDIS_REST_URL;
    delete process.env.UPSTASH_REDIS_REST_TOKEN;
    delete process.env.RATE_LIMIT_SALT;
    delete process.env.RATE_LIMIT_TRUST_PROXY;
    delete process.env.RATE_LIMIT_TRUSTED_PROXY_COUNT;
    delete process.env.RATE_LIMIT_FAIL_OPEN;
    delete process.env.RATE_LIMIT_STORE_REQUIRED;

    mockGetAuthenticatedUser.mockResolvedValue(null);
    mockCreateSupabaseServerClient.mockResolvedValue({});
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    vi.restoreAllMocks();
  });

  describe("Issue A & C: Guest Identity Isolation, Salted Hashing & Trusted Proxy Handling", () => {
    it("isolates distinct guests behind configured reverse proxy and preserves privacy with salted HMAC", () => {
      process.env.RATE_LIMIT_TRUST_PROXY = "reverse_proxy";
      process.env.RATE_LIMIT_SALT = "test-cluster-rate-limit-salt-v1";

      const guestOne = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "198.51.100.10" },
      });
      const guestTwo = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "198.51.100.11" },
      });
      const guestOneRepeat = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: {
          "x-forwarded-for": "1.2.3.4, 198.51.100.10",
          "user-agent": "Rotated-Bot-UA/2.0",
        },
      });

      expect(guestOne.tier).toBe("guest");
      expect(guestOne.key).toMatch(/^guest:ip:[a-f0-9]{24}$/);
      expect(guestTwo.key).toMatch(/^guest:ip:[a-f0-9]{24}$/);
      expect(guestOne.key).not.toBe(guestTwo.key);
      // Spoofing leftmost hop or changing User-Agent lands in the exact same guest bucket
      expect(guestOneRepeat.key).toBe(guestOne.key);
      // Raw IP is never exposed in keys
      expect(guestOne.key).not.toContain("198.51.100.10");
    });

    it("normalizes IPv4-mapped IPv6 and rejects malformed/spoofed proxy headers", () => {
      expect(normalizeIpAddress("::ffff:203.0.113.5")).toBe("203.0.113.5");
      expect(normalizeIpAddress("203.0.113.5:51234")).toBe("203.0.113.5");
      expect(normalizeIpAddress("[2001:db8::1]:443")).toBe("2001:db8::1");
      expect(normalizeIpAddress("not-an-ip")).toBeNull();
      expect(normalizeIpAddress("1.1.1.1\r\nEvil: 1")).toBeNull();

      // Mode 'none' ignores all proxy headers
      expect(
        extractTrustedProxyClientIp(
          {
            "cf-connecting-ip": "203.0.113.9",
            "x-forwarded-for": "203.0.113.9",
            "x-real-ip": "203.0.113.9",
          },
          { mode: "none" },
        ),
      ).toBeNull();

      // Reverse proxy reads rightmost trusted hop (defeats leftmost client spoof)
      expect(
        extractTrustedProxyClientIp(
          {
            "x-forwarded-for": "9.9.9.9, 8.8.8.8, 203.0.113.50",
            "x-real-ip": "1.1.1.1",
          },
          { mode: "reverse_proxy", trustedProxyCount: 1 },
        ),
      ).toBe("203.0.113.50");

      // Multi-hop proxy (edge + load balancer, count=2)
      expect(
        extractTrustedProxyClientIp(
          {
            "x-forwarded-for": "9.9.9.9, 203.0.113.50, 10.0.1.5",
          },
          { mode: "reverse_proxy", trustedProxyCount: 2 },
        ),
      ).toBe("203.0.113.50");

      // Insufficient hops rejected
      expect(
        extractTrustedProxyClientIp(
          { "x-forwarded-for": "203.0.113.50" },
          { mode: "reverse_proxy", trustedProxyCount: 2 },
        ),
      ).toBeNull();

      // Oversized XFF chain (>32 hops) rejected
      const tooManyHops = Array.from({ length: 35 }, () => "10.0.0.1").join(", ");
      expect(
        extractTrustedProxyClientIp(
          { "x-forwarded-for": tooManyHops },
          { mode: "reverse_proxy", trustedProxyCount: 1 },
        ),
      ).toBeNull();

      // Cloudflare ignores XFF & X-Real-IP, trusts only CF-Connecting-IP
      expect(
        extractTrustedProxyClientIp(
          {
            "x-forwarded-for": "1.1.1.1",
            "cf-connecting-ip": "198.51.100.77",
          },
          { mode: "cloudflare" },
        ),
      ).toBe("198.51.100.77");
    });

    it("falls back safely to untrusted mode when RATE_LIMIT_TRUST_PROXY has invalid config", () => {
      process.env.RATE_LIMIT_TRUST_PROXY = "arbitrary-spoof";
      const status = getSecurityRuntimeStatus();
      expect(status.trustProxyMode).toBe("none");
      expect(status.trustProxyInvalid).toBe(true);

      const id = resolveRateLimitIdentity({
        authenticatedUserId: null,
        headers: { "x-forwarded-for": "198.51.100.55" },
      });
      expect(id.key).toBe("guest:anonymous");
    });
  });

  describe("Issue B: Distributed Async Rate-Limit Store & Fail-Closed Resiliency", () => {
    it("executes atomic Redis EVAL via Upstash HTTP REST transport and returns 429 on quota exhaustion", async () => {
      const fetchSpy = vi
        .fn<typeof fetch>()
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ result: [1, 19, 0] }), { status: 200 }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ result: [0, 0, 42] }), { status: 200 }),
        );

      const store = new UpstashRedisRateLimiter({
        url: "https://redis.upstash.example/",
        token: "secret-upstash-token-xyz",
        namespace: "recommendations",
        fetchFn: fetchSpy,
        now: () => 1_700_000_000_000,
      });

      const allowed = await store.consume("guest:ip:abc123", "guest");
      expect(allowed).toMatchObject({
        allowed: true,
        remaining: 19,
        retryAfterSeconds: 0,
        limit: 20,
      });

      const denied = await store.consume("guest:ip:abc123", "guest");
      expect(denied).toMatchObject({
        allowed: false,
        remaining: 0,
        retryAfterSeconds: 42,
      });

      const [url, init] = fetchSpy.mock.calls[0]!;
      expect(url).toBe("https://redis.upstash.example");
      expect(init?.cache).toBe("no-store");
      expect(init?.headers).toMatchObject({
        Authorization: "Bearer secret-upstash-token-xyz",
      });
      const parsedBody = JSON.parse(String(init?.body)) as string[];
      expect(parsedBody[0]).toBe("EVAL");
      expect(parsedBody[3]).toBe("cinemind:rl:recommendations:guest:ip:abc123");
    });

    it("fails closed with 503 RATE_LIMIT_UNAVAILABLE on Redis outages without leaking credentials", async () => {
      const logSpy = vi.fn();
      const store = new UpstashRedisRateLimiter({
        url: "https://redis.upstash.example",
        token: "top-secret-upstash-token-999",
        namespace: "events",
        fetchFn: vi.fn().mockRejectedValue(
          new Error("Connection refused Authorization: Bearer top-secret-upstash-token-999"),
        ),
        logger: logSpy,
      });

      let caught: unknown = null;
      try {
        await store.consume("auth:user1", "authenticated");
      } catch (err) {
        caught = err;
      }

      expect(caught).toBeInstanceOf(RateLimitBackendUnavailableError);
      const response = mapApiErrorToNextResponse(caught, {
        route: "/api/events",
        privateNoStore: true,
        varyByCookie: true,
        logger: vi.fn(),
      });
      expect(response.status).toBe(503);
      expect(response.headers.get("Cache-Control")).toBe("private, no-store");
      expect(response.headers.get("Vary")).toBe("Cookie");
      const json = await response.json();
      expect(json.error.code).toBe("RATE_LIMIT_UNAVAILABLE");
      expect(JSON.stringify(json)).not.toContain("top-secret-upstash-token-999");
      expect(JSON.stringify(logSpy.mock.calls)).not.toContain(
        "top-secret-upstash-token-999",
      );
    });

    it("supports explicit fail_open mode while still emitting sanitized diagnostics", async () => {
      const logSpy = vi.fn();
      const store = new UpstashRedisRateLimiter({
        url: "https://redis.upstash.example",
        token: "secret-token",
        failureMode: "fail_open",
        fetchFn: vi.fn().mockResolvedValue(new Response("down", { status: 503 })),
        logger: logSpy,
      });

      const decision = await store.consume("guest:ip:xyz", "guest");
      expect(decision.allowed).toBe(true);
      expect(logSpy).toHaveBeenCalledTimes(1);
    });

    it("enforces RATE_LIMIT_STORE_REQUIRED=true cleanly when Upstash is unconfigured", async () => {
      process.env.RATE_LIMIT_STORE_REQUIRED = "true";
      const limiter = createEndpointRateLimiter({ namespace: "recommendations" });

      const res = await handleRecommendationsPost(
        new Request("http://localhost:3000/api/recommendations", {
          method: "POST",
          headers: {
            Origin: "http://localhost:3000",
            Host: "localhost:3000",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({}),
        }),
        { rateLimiter: limiter },
      );

      expect(res.status).toBe(503);
      expect(await res.json()).toMatchObject({
        error: { code: "RATE_LIMIT_UNAVAILABLE" },
      });
    });
  });

  describe("Issue D: Rate Limit Enforcement Before Bounded JSON Body Reading & Zod", () => {
    it("blocks rate-limited /api/recommendations requests BEFORE reading request body stream", async () => {
      const readSpy = vi.spyOn(bodyReader, "readBoundedJsonBody");
      const limiter = new SlidingWindowRateLimiter({
        guest: { maxRequests: 1, windowMs: 60_000 },
        now: () => 1_000_000,
      });
      limiter.consume("guest:anonymous", "guest");

      const req = new Request("http://localhost:3000/api/recommendations", {
        method: "POST",
        headers: {
          Origin: "http://localhost:3000",
          Host: "localhost:3000",
          "Content-Type": "text/plain",
        },
        body: "{broken-malformed-json",
      });

      const res = await handleRecommendationsPost(req, {
        rateLimiter: limiter,
        trustProxyHeaders: false,
      });

      expect(res.status).toBe(429);
      expect(readSpy).not.toHaveBeenCalled();
      expect(req.bodyUsed).toBe(false);
      expect(res.headers.get("Retry-After")).toBe("60");
    });

    it("blocks rate-limited /api/events and /api/library/sync requests BEFORE reading JSON body stream", async () => {
      const readSpy = vi.spyOn(bodyReader, "readBoundedJsonBody");
      mockGetAuthenticatedUser.mockResolvedValue({
        id: "user-rl-order",
        email: "rl@cinemind.test",
      });
      const eventsLimiter = new SlidingWindowRateLimiter({
        authenticated: { maxRequests: 0, windowMs: 60_000 },
      });

      const eventsReq = new Request("http://localhost:3000/api/events", {
        method: "POST",
        headers: {
          Origin: "http://localhost:3000",
          Host: "localhost:3000",
          "Content-Type": "text/plain",
        },
        body: "{not-json",
      });
      const eventsRes = await handleEventsPost(eventsReq, {
        rateLimiter: eventsLimiter,
      });
      expect(eventsRes.status).toBe(429);
      expect(eventsReq.bodyUsed).toBe(false);

      const syncReq = new Request("http://localhost:3000/api/library/sync", {
        method: "POST",
        headers: {
          Origin: "http://localhost:3000",
          Host: "localhost:3000",
          "Content-Type": "text/plain",
        },
        body: "{not-json",
      });
      const syncRes = await handleLibrarySyncPost(syncReq, {
        rateLimiter: eventsLimiter,
      });
      expect(syncRes.status).toBe(429);
      expect(syncReq.bodyUsed).toBe(false);
      expect(readSpy).not.toHaveBeenCalled();
    });
  });

  describe("Issue E: Server Runtime Origin Configuration & CSRF / OAuth Redirect Hardening", () => {
    it("uses server ALLOWED_APP_ORIGINS cleanly and does not leave localhost fallback whitelisted in production", () => {
      delete process.env.NEXT_PUBLIC_SITE_URL;
      process.env.ALLOWED_APP_ORIGINS =
        "https://app.cinemind.example, https://www.cinemind.example";

      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://www.cinemind.example/api/events", {
            method: "POST",
            headers: {
              Origin: "https://www.cinemind.example",
              Host: "www.cinemind.example",
            },
          }),
        ),
      ).not.toThrow();

      // Localhost fallback MUST NOT be trusted once ALLOWED_APP_ORIGINS is configured
      expect(() =>
        validateMutationOriginAndHost(
          new Request("http://localhost:3000/api/events", {
            method: "POST",
            headers: {
              Origin: "http://localhost:3000",
              Host: "localhost:3000",
            },
          }),
        ),
      ).toThrow();

      // X-Forwarded-Host spoofing still rejected
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://attacker.evil/api/events", {
            method: "POST",
            headers: {
              Origin: "https://app.cinemind.example",
              Host: "attacker.evil",
              "X-Forwarded-Host": "app.cinemind.example",
            },
          }),
        ),
      ).toThrow();
    });

    it("fails closed when ENFORCE_PRODUCTION_ORIGINS=true without configured origins", () => {
      delete process.env.NEXT_PUBLIC_SITE_URL;
      delete process.env.ALLOWED_APP_ORIGINS;
      process.env.ENFORCE_PRODUCTION_ORIGINS = "true";

      expect(() =>
        validateMutationOriginAndHost(
          new Request("http://localhost:3000/api/events", {
            method: "POST",
            headers: {
              Origin: "http://localhost:3000",
              Host: "localhost:3000",
            },
          }),
        ),
      ).toThrow();

      const check = validateProductionOriginConfiguration();
      expect(check.valid).toBe(false);
      expect(check.issues.length).toBeGreaterThan(0);
    });

    it("protects OAuth callback canonical redirect against spoofed hosts and emits consistent cache headers on errors", async () => {
      delete process.env.NEXT_PUBLIC_SITE_URL;
      process.env.ALLOWED_APP_ORIGINS =
        "https://app.cinemind.example,https://www.cinemind.example";

      expect(
        resolveCanonicalOriginForRedirect(
          new URL("https://www.cinemind.example/auth/callback"),
        ),
      ).toBe("https://www.cinemind.example");

      expect(
        resolveCanonicalOriginForRedirect(
          new URL("https://attacker.evil/auth/callback"),
        ),
      ).toBe("https://app.cinemind.example");

      mockCreateSupabaseServerClient.mockResolvedValue({
        auth: { exchangeCodeForSession: vi.fn() },
      });
      const errRes = await handleAuthCallbackGet(
        new Request("https://attacker.evil/auth/callback?error=access_denied", {
          headers: { "X-Forwarded-Host": "attacker.evil" },
        }),
      );
      expect(errRes.status).toBe(307);
      expect(errRes.headers.get("Location")).toBe(
        "https://app.cinemind.example/auth/login?authError=oauth_cancelled",
      );
      expect(errRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(errRes.headers.get("Vary")).toBe("Cookie");
    });

    it("builds OAuth callback URL cleanly with configured NEXT_PUBLIC_SITE_URL", () => {
      process.env.NEXT_PUBLIC_SITE_URL = "https://app.cinemind.example";
      expect(buildAuthCallbackRedirectUrl("/library")).toBe(
        "https://app.cinemind.example/auth/callback?next=%2Flibrary",
      );
    });

    it("allows canonical cine-mind-theta.vercel.app and Vercel deployment hosts via platform env while rejecting untrusted hosts and spoofed forwarded headers", () => {
      delete process.env.ALLOWED_APP_ORIGINS;
      delete process.env.NEXT_PUBLIC_SITE_URL;
      process.env.ENFORCE_PRODUCTION_ORIGINS = "true";
      process.env.VERCEL = "1";
      process.env.VERCEL_PROJECT_PRODUCTION_URL = "cine-mind-theta.vercel.app";
      process.env.VERCEL_URL = "cine-mind-preview123.vercel.app";

      // Canonical Vercel production hostname
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cine-mind-theta.vercel.app/api/recommendations", {
            method: "POST",
            headers: {
              Origin: "https://cine-mind-theta.vercel.app",
              Host: "cine-mind-theta.vercel.app",
            },
          }),
        ),
      ).not.toThrow();

      // Legitimate Vercel deployment hostname
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://cine-mind-preview123.vercel.app/api/events", {
            method: "POST",
            headers: {
              Origin: "https://cine-mind-preview123.vercel.app",
              Host: "cine-mind-preview123.vercel.app",
            },
          }),
        ),
      ).not.toThrow();

      // Spoofed X-Forwarded-Host with untrusted Host must still be rejected without leaking secrets
      const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
      expect(() =>
        validateMutationOriginAndHost(
          new Request("https://attacker.evil/api/recommendations", {
            method: "POST",
            headers: {
              Origin: "https://cine-mind-theta.vercel.app",
              Host: "attacker.evil",
              "X-Forwarded-Host": "cine-mind-theta.vercel.app",
              Cookie: "sb-access-token=super-secret-cookie",
            },
          }),
        ),
      ).toThrow("Request Host header does not match allowed application host.");

      expect(warnSpy).toHaveBeenCalledTimes(1);
      const loggedPayload = JSON.stringify(warnSpy.mock.calls[0]);
      expect(loggedPayload).not.toContain("super-secret-cookie");
      expect(loggedPayload).toContain("attacker.evil");
      warnSpy.mockRestore();

      // Localhost development without Vercel platform env
      delete process.env.VERCEL;
      delete process.env.VERCEL_PROJECT_PRODUCTION_URL;
      delete process.env.VERCEL_URL;
      delete process.env.ENFORCE_PRODUCTION_ORIGINS;
      expect(() =>
        validateMutationOriginAndHost(
          new Request("http://localhost:3000/api/recommendations", {
            method: "POST",
            headers: {
              Origin: "http://localhost:3000",
              Host: "localhost:3000",
            },
          }),
        ),
      ).not.toThrow();
    });
  });
});
