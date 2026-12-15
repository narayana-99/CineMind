import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  applySessionStateToRedirect,
  sanitizeInternalRedirectPath,
  updateSupabaseSession,
} from "@/lib/supabase/session";

const mockCreateServerClient = vi.fn();

vi.mock("@supabase/ssr", async () => {
  const actual = await vi.importActual<typeof import("@supabase/ssr")>(
    "@supabase/ssr",
  );
  return {
    ...actual,
    createServerClient: (...args: unknown[]) => mockCreateServerClient(...args),
  };
});

describe("Task 11.7 Session Lifecycle & Proxy Hardening", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    vi.restoreAllMocks();
  });

  it("refreshes valid sessions, propagates cookies, and preserves headers across redirects", async () => {
    mockCreateServerClient.mockImplementation((_url, _key, options) => ({
      auth: {
        getUser: vi.fn(async () => {
          options.cookies.setAll(
            [
              {
                name: "sb-access-token",
                value: "new-jwt",
                options: { path: "/", httpOnly: true },
              },
            ],
            { "X-Custom-Header": "preserved" },
          );
          return { data: { user: { id: "u1" } }, error: null };
        }),
      },
    }));

    const res = await updateSupabaseSession(
      new NextRequest("http://localhost:3000/discover"),
    );

    expect(res.cookies.get("sb-access-token")?.value).toBe("new-jwt");
    expect(res.headers.get("X-Custom-Header")).toBe("preserved");
    expect(res.headers.get("x-cinemind-auth-status")).toBeNull();

    const redirected = applySessionStateToRedirect(
      res,
      "http://localhost:3000/auth/login",
    );
    expect(redirected.cookies.get("sb-access-token")?.value).toBe("new-jwt");
    expect(redirected.headers.get("X-Custom-Header")).toBe("preserved");
  });

  it("treats missing and expired sessions cleanly without degraded headers", async () => {
    mockCreateServerClient.mockImplementation(() => ({
      auth: {
        getUser: vi.fn().mockResolvedValue({
          data: { user: null },
          error: { name: "AuthSessionMissingError", status: 400 },
        }),
      },
    }));

    const missingRes = await updateSupabaseSession(
      new NextRequest("http://localhost:3000/"),
    );
    expect(missingRes.status).toBe(200);
    expect(missingRes.headers.get("x-cinemind-auth-status")).toBeNull();

    mockCreateServerClient.mockImplementation(() => ({
      auth: {
        getUser: vi.fn().mockResolvedValue({
          data: { user: null },
          error: { message: "JWT expired", status: 401 },
        }),
      },
    }));

    const expiredRes = await updateSupabaseSession(
      new NextRequest("http://localhost:3000/"),
    );
    expect(expiredRes.status).toBe(200);
    expect(expiredRes.headers.get("x-cinemind-auth-status")).toBeNull();
  });

  it("handles Auth 5xx responses and thrown network exceptions gracefully without erasing cookies", async () => {
    mockCreateServerClient.mockImplementation(() => ({
      auth: {
        getUser: vi.fn().mockResolvedValue({
          data: { user: null },
          error: { name: "AuthRetryableFetchError", status: 503 },
        }),
      },
    }));

    const reqWithCookie = new NextRequest("http://localhost:3000/discover", {
      headers: { cookie: "sb-access-token=existing" },
    });
    const outageRes = await updateSupabaseSession(reqWithCookie);
    expect(outageRes.status).toBe(200);
    expect(outageRes.headers.get("x-cinemind-auth-status")).toBe("degraded");
    expect(outageRes.cookies.get("sb-access-token")).toBeUndefined(); // Not cleared via Set-Cookie

    // Thrown fetch exception
    mockCreateServerClient.mockImplementation(() => ({
      auth: {
        getUser: vi.fn().mockRejectedValue(new TypeError("fetch failed")),
      },
    }));

    const throwRes = await updateSupabaseSession(
      new NextRequest("http://localhost:3000/discover"),
    );
    expect(throwRes.status).toBe(200);
    expect(throwRes.headers.get("x-cinemind-auth-status")).toBe("degraded");
  });

  it("supports guest requests when Supabase is unconfigured and rejects crafted redirects", async () => {
    delete process.env.NEXT_PUBLIC_SUPABASE_URL;
    const guestRes = await updateSupabaseSession(
      new NextRequest("http://localhost:3000/"),
    );
    expect(guestRes.status).toBe(200);
    expect(mockCreateServerClient).not.toHaveBeenCalled();

    expect(sanitizeInternalRedirectPath("/%2f/evil.com")).toBe("/");
    expect(sanitizeInternalRedirectPath("/discover%0aHeader:bad")).toBe("/");
    expect(sanitizeInternalRedirectPath("/\u0000evil")).toBe("/");
    expect(sanitizeInternalRedirectPath("/auth/callback")).toBe("/");
    expect(sanitizeInternalRedirectPath("/discover?sort=top#grid")).toBe(
      "/discover?sort=top#grid",
    );
  });
});
