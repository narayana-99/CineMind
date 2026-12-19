import { createServerClient } from "@supabase/ssr";
import { type NextRequest, NextResponse } from "next/server";
import { getSupabasePublicConfig } from "@/lib/env";
import { isRealAuthServiceFailure } from "@/lib/supabase/auth-utils";
import type { Database } from "@/lib/supabase/types";

const STATIC_ASSET_EXTENSION_PATTERN =
  /\.(?:svg|png|jpg|jpeg|gif|webp|ico|css|js|map|woff|woff2|ttf)$/i;

const CONTROL_CHAR_PATTERN = /[\u0000-\u001F\u007F]/;
const AUTH_SESSION_REFRESH_TIMEOUT_MS = 4_000;

async function raceWithTimeout<T>(
  promise: Promise<T>,
  timeoutMs: number,
): Promise<{ readonly timedOut: true } | { readonly timedOut: false; readonly value: T }> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise.then((value) => ({ timedOut: false as const, value })),
      new Promise<{ readonly timedOut: true }>((resolve) => {
        timer = setTimeout(() => resolve({ timedOut: true }), timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}

export function isStaticAssetPath(pathname: string): boolean {
  if (
    pathname.startsWith("/_next/static") ||
    pathname.startsWith("/_next/image") ||
    pathname === "/favicon.ico"
  ) {
    return true;
  }

  return STATIC_ASSET_EXTENSION_PATTERN.test(pathname);
}

/**
 * Ensures redirect paths remain strictly relative internal application paths:
 * - Rejects `//`, `\`, encoded slashes/backslashes, external origins, and malformed URLs
 * - Rejects raw or URL-encoded control characters (CR/LF/NUL injection)
 * - Rejects callback loop targets (`/auth/callback`)
 * - Falls back safely to `defaultPath` (`"/"`)
 */
export function sanitizeInternalRedirectPath(
  rawNext: string | null | undefined,
  defaultPath = "/",
): string {
  if (!rawNext) {
    return defaultPath;
  }

  const trimmed = rawNext.trim();
  if (
    trimmed.length === 0 ||
    CONTROL_CHAR_PATTERN.test(trimmed) ||
    !trimmed.startsWith("/") ||
    trimmed.startsWith("//") ||
    trimmed.includes("\\")
  ) {
    return defaultPath;
  }

  // Decode up to two passes to catch double-encoded control chars, backslashes, or protocol-relative paths.
  let decoded = trimmed;
  for (let pass = 0; pass < 2; pass += 1) {
    try {
      const nextDecoded = decodeURIComponent(decoded);
      if (
        CONTROL_CHAR_PATTERN.test(nextDecoded) ||
        nextDecoded.includes("\\") ||
        nextDecoded.startsWith("//")
      ) {
        return defaultPath;
      }
      if (nextDecoded === decoded) {
        break;
      }
      decoded = nextDecoded;
    } catch {
      return defaultPath;
    }
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed, "https://cinemind.local");
  } catch {
    return defaultPath;
  }

  if (parsed.origin !== "https://cinemind.local") {
    return defaultPath;
  }

  if (
    parsed.pathname === "/auth/callback" ||
    parsed.pathname.startsWith("/auth/callback/")
  ) {
    return defaultPath;
  }

  return `${parsed.pathname}${parsed.search}${parsed.hash}`;
}

/**
 * Copies refreshed cookies and cache-control headers from a `NextResponse`
 * onto a redirect response so auth session updates are never lost across redirects.
 */
export function applySessionStateToRedirect(
  sourceResponse: NextResponse,
  redirectUrl: URL | string,
  status = 307,
): NextResponse {
  const redirectResponse = NextResponse.redirect(redirectUrl, status);

  for (const cookie of sourceResponse.cookies.getAll()) {
    redirectResponse.cookies.set(cookie);
  }

  sourceResponse.headers.forEach((value, key) => {
    if (key.toLowerCase() !== "set-cookie") {
      redirectResponse.headers.set(key, value);
    }
  });

  return redirectResponse;
}

/**
 * Refreshes expiring Supabase auth cookies during Next.js 16 request handling
 * while preserving existing request/response headers and cookies.
 *
 * Transient Auth network/5xx outages are caught cleanly without crashing
 * requests or erasing existing cookies; protected API handlers still verify
 * sessions independently and return `503` via `getAuthenticatedUser()`.
 */
export async function updateSupabaseSession(
  request: NextRequest,
): Promise<NextResponse> {
  let response = NextResponse.next({
    request,
  });

  if (isStaticAssetPath(request.nextUrl.pathname)) {
    return response;
  }

  const config = getSupabasePublicConfig();
  if (!config) {
    return response;
  }

  const supabase = createServerClient<Database>(config.url, config.anonKey, {
    cookies: {
      getAll() {
        return request.cookies.getAll();
      },
      setAll(cookiesToSet, headers) {
        const preservedHeaders = new Headers(response.headers);
        const preservedCookies = response.cookies.getAll();

        for (const { name, value } of cookiesToSet) {
          request.cookies.set(name, value);
        }

        response = NextResponse.next({
          request,
        });

        preservedHeaders.forEach((value, key) => {
          if (key.toLowerCase() !== "set-cookie") {
            response.headers.set(key, value);
          }
        });

        for (const cookie of preservedCookies) {
          response.cookies.set(cookie);
        }

        for (const { name, value, options } of cookiesToSet) {
          response.cookies.set(name, value, options);
        }

        for (const [key, value] of Object.entries(headers)) {
          response.headers.set(key, value);
        }
      },
    },
  });

  try {
    const authResult = await raceWithTimeout(
      supabase.auth.getUser(),
      AUTH_SESSION_REFRESH_TIMEOUT_MS,
    );
    if (
      authResult.timedOut ||
      (authResult.value.error && isRealAuthServiceFailure(authResult.value.error))
    ) {
      response.headers.set("x-cinemind-auth-status", "degraded");
    }
  } catch {
    response.headers.set("x-cinemind-auth-status", "degraded");
  }

  return response;
}
