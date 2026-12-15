export const AUTH_ERROR_CODES = [
  "oauth_cancelled",
  "oauth_failed",
  "missing_code",
  "exchange_failed",
  "auth_unavailable",
] as const;

export type SafeAuthErrorCode = (typeof AUTH_ERROR_CODES)[number];

const AUTH_ERROR_MESSAGES: Readonly<Record<SafeAuthErrorCode, string>> = {
  oauth_cancelled: "Google sign-in was cancelled. You can try again or continue in Guest Mode.",
  oauth_failed: "Google sign-in could not be completed. Please try again.",
  missing_code: "Authentication callback did not include a valid verification code.",
  exchange_failed: "Your sign-in link or verification code is invalid or expired. Please try again.",
  auth_unavailable: "Authentication service is temporarily unavailable. Please try again shortly.",
};

export function resolveSafeAuthErrorMessage(
  rawCode: string | null | undefined,
): string | null {
  if (!rawCode) {
    return null;
  }
  const trimmed = rawCode.trim() as SafeAuthErrorCode;
  return AUTH_ERROR_MESSAGES[trimmed] ?? AUTH_ERROR_MESSAGES.oauth_failed;
}
