import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET as callbackRouteGet } from "@/app/auth/callback/route";
import { handleAuthCallbackGet } from "@/lib/auth/callback-handler";

const mockCreateSupabaseServerClient = vi.fn();

vi.mock("@/lib/supabase/server", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/server")>(
    "@/lib/supabase/server",
  );
  return {
    ...actual,
    createSupabaseServerClient: () => mockCreateSupabaseServerClient(),
  };
});

describe("Task 11.7 OAuth / PKCE Callback Route (GET /auth/callback)", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NEXT_PUBLIC_SITE_URL = "http://localhost:3000";
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    vi.restoreAllMocks();
  });

  it("exchanges a valid authorization code and redirects to sanitized internal path", async () => {
    const exchangeCodeForSession = vi.fn().mockResolvedValue({
      data: {
        user: { id: "user-123" },
        session: { access_token: "secret-jwt" },
      },
      error: null,
    });
    mockCreateSupabaseServerClient.mockResolvedValue({
      auth: { exchangeCodeForSession },
    });

    const response = await callbackRouteGet(
      new Request(
        "http://localhost:3000/auth/callback?code=valid-pkce-code&next=%2Fdiscover%3Fgenre%3D878",
      ),
    );

    expect(exchangeCodeForSession).toHaveBeenCalledWith("valid-pkce-code");
    expect(response.status).toBe(307);
    expect(response.headers.get("Location")).toBe(
      "http://localhost:3000/discover?genre=878",
    );
    expect(response.headers.get("Cache-Control")).toBe("private, no-store");
    expect(response.headers.get("Vary")).toBe("Cookie");
  });

  it("handles missing code safely without calling exchangeCodeForSession", async () => {
    const exchangeCodeForSession = vi.fn();
    mockCreateSupabaseServerClient.mockResolvedValue({
      auth: { exchangeCodeForSession },
    });

    const response = await handleAuthCallbackGet(
      new Request("http://localhost:3000/auth/callback"),
    );

    expect(exchangeCodeForSession).not.toHaveBeenCalled();
    expect(response.status).toBe(307);
    expect(response.headers.get("Location")).toBe(
      "http://localhost:3000/auth/login?authError=missing_code",
    );
  });

  it("handles provider cancellation and OAuth errors without leaking raw error_description", async () => {
    const exchangeCodeForSession = vi.fn();
    mockCreateSupabaseServerClient.mockResolvedValue({
      auth: { exchangeCodeForSession },
    });

    const cancelRes = await handleAuthCallbackGet(
      new Request(
        "http://localhost:3000/auth/callback?error=access_denied&error_description=internal_provider_token_hint",
      ),
    );
    expect(cancelRes.status).toBe(307);
    const cancelLoc = cancelRes.headers.get("Location") ?? "";
    expect(cancelLoc).toBe(
      "http://localhost:3000/auth/login?authError=oauth_cancelled",
    );
    expect(cancelLoc).not.toContain("internal_provider_token_hint");

    const errRes = await handleAuthCallbackGet(
      new Request(
        "http://localhost:3000/auth/callback?error=server_error&error_description=secret_stack_trace",
      ),
    );
    const errLoc = errRes.headers.get("Location") ?? "";
    expect(errLoc).toBe(
      "http://localhost:3000/auth/login?authError=oauth_failed",
    );
    expect(errLoc).not.toContain("secret_stack_trace");
  });

  it("handles invalid, expired, and replayed authorization codes plus upstream auth outages safely", async () => {
    const exchangeCodeForSession = vi.fn();
    mockCreateSupabaseServerClient.mockResolvedValue({
      auth: { exchangeCodeForSession },
    });

    // Expired or replayed code -> 400 error from Supabase
    exchangeCodeForSession.mockResolvedValueOnce({
      data: { user: null, session: null },
      error: { message: "Authorization code expired or already used", status: 400 },
    });
    const replayed = await handleAuthCallbackGet(
      new Request("http://localhost:3000/auth/callback?code=used-code"),
    );
    expect(replayed.status).toBe(307);
    expect(replayed.headers.get("Location")).toBe(
      "http://localhost:3000/auth/login?authError=exchange_failed",
    );

    // Upstream 5xx service outage -> auth_unavailable
    exchangeCodeForSession.mockResolvedValueOnce({
      data: { user: null, session: null },
      error: { message: "Auth gateway timeout", status: 503 },
    });
    const outage = await handleAuthCallbackGet(
      new Request("http://localhost:3000/auth/callback?code=some-code"),
    );
    expect(outage.status).toBe(307);
    expect(outage.headers.get("Location")).toBe(
      "http://localhost:3000/auth/login?authError=auth_unavailable",
    );
  });

  it("blocks open redirects including external URLs, protocol-relative, backslash, and control-character injections", async () => {
    const exchangeCodeForSession = vi.fn().mockResolvedValue({
      data: { user: { id: "user-123" }, session: { access_token: "ok" } },
      error: null,
    });
    mockCreateSupabaseServerClient.mockResolvedValue({
      auth: { exchangeCodeForSession },
    });

    const maliciousTargets = [
      "https://evil.example.com/phish",
      "//evil.example.com/phish",
      "/%2f/evil.example.com",
      "/\\evil.example.com",
      "/%5cevil.example.com",
      "/discover%0d%0aSet-Cookie:pwned=1",
      "/discover%00",
      "/auth/callback?code=loop",
    ];

    for (const target of maliciousTargets) {
      const res = await handleAuthCallbackGet(
        new Request(
          `http://localhost:3000/auth/callback?code=good&next=${encodeURIComponent(target)}`,
        ),
      );
      expect(res.status).toBe(307);
      expect(res.headers.get("Location")).toBe("http://localhost:3000/");
    }
  });
});
