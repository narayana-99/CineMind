import "server-only";

import { NextResponse } from "next/server";
import type { SafeAuthErrorCode } from "@/lib/auth/auth-errors";
import { resolveCanonicalOriginForRedirect } from "@/lib/api/origin-guard";
import { isRealAuthServiceFailure } from "@/lib/supabase/auth-utils";
import { createSupabaseServerClient } from "@/lib/supabase/server";
import { sanitizeInternalRedirectPath } from "@/lib/supabase/session";

const MAX_AUTH_CODE_LENGTH = 512;
const CONTROL_CHAR_PATTERN = /[\u0000-\u001F\u007F]/;

const CALLBACK_CACHE_HEADERS = {
  "Cache-Control": "private, no-store",
  Vary: "Cookie",
} as const;

function resolveCanonicalOrigin(requestUrl: URL): string {
  return resolveCanonicalOriginForRedirect(requestUrl);
}

function buildLoginErrorRedirect(
  origin: string,
  errorCode: SafeAuthErrorCode,
  safeNext: string,
): NextResponse {
  const loginUrl = new URL("/auth/login", origin);
  loginUrl.searchParams.set("authError", errorCode);
  if (safeNext !== "/") {
    loginUrl.searchParams.set("next", safeNext);
  }
  return NextResponse.redirect(loginUrl, {
    status: 307,
    headers: CALLBACK_CACHE_HEADERS,
  });
}

/**
 * Handles Supabase Auth PKCE/OAuth callback redirects (`GET /auth/callback`).
 *
 * Security invariants:
 * - Sanitizes `next` against open redirects, backslashes, and control characters
 * - Maps provider error query params without echoing raw `error_description`
 * - Validates authorization code format before calling `exchangeCodeForSession`
 * - Uses cookie-aware RLS `createSupabaseServerClient()`, never exposing tokens
 */
export async function handleAuthCallbackGet(
  request: Request,
): Promise<NextResponse> {
  const requestUrl = new URL(request.url);
  const origin = resolveCanonicalOrigin(requestUrl);
  const safeNext = sanitizeInternalRedirectPath(
    requestUrl.searchParams.get("next"),
  );

  // Never reflect raw provider `error_description` to URLs, logs, or UI.
  const providerError = requestUrl.searchParams.get("error")?.trim();
  const providerErrorCode = requestUrl.searchParams.get("error_code")?.trim();
  if (providerError || providerErrorCode) {
    const mappedCode: SafeAuthErrorCode =
      providerError === "access_denied" ? "oauth_cancelled" : "oauth_failed";
    return buildLoginErrorRedirect(origin, mappedCode, safeNext);
  }

  const rawCode = requestUrl.searchParams.get("code");
  const code = rawCode?.trim() ?? "";
  if (
    code.length === 0 ||
    code.length > MAX_AUTH_CODE_LENGTH ||
    CONTROL_CHAR_PATTERN.test(code)
  ) {
    return buildLoginErrorRedirect(origin, "missing_code", safeNext);
  }

  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    return buildLoginErrorRedirect(origin, "auth_unavailable", safeNext);
  }

  try {
    const { data, error } = await supabase.auth.exchangeCodeForSession(code);

    if (error) {
      if (isRealAuthServiceFailure(error)) {
        return buildLoginErrorRedirect(origin, "auth_unavailable", safeNext);
      }
      return buildLoginErrorRedirect(origin, "exchange_failed", safeNext);
    }

    if (!data?.session && !data?.user) {
      return buildLoginErrorRedirect(origin, "exchange_failed", safeNext);
    }

    const destination = new URL(safeNext, origin);
    return NextResponse.redirect(destination, {
      status: 307,
      headers: CALLBACK_CACHE_HEADERS,
    });
  } catch {
    return buildLoginErrorRedirect(origin, "auth_unavailable", safeNext);
  }
}
