/**
 * Distinguishes upstream Supabase Auth service outages (5xx, network status 0,
 * or retryable fetch failures) from normal unauthenticated/expired sessions
 * (e.g. AuthSessionMissingError 400, 401, or 403).
 */
export function isRealAuthServiceFailure(error: unknown): boolean {
  if (!error || typeof error !== "object") {
    return false;
  }

  const errObj = error as { status?: unknown; name?: unknown };
  if (
    typeof errObj.name === "string" &&
    errObj.name === "AuthRetryableFetchError"
  ) {
    return true;
  }

  if (typeof errObj.status === "number") {
    return errObj.status === 0 || errObj.status >= 500;
  }

  return false;
}
