import "server-only";

import { ApiForbiddenError } from "@/lib/api/body-reader";
import { getPublicEnv, isPublicSiteUrlConfigured } from "@/lib/env";
import { getServerEnv } from "@/lib/env.server";

const STATE_CHANGING_METHODS = new Set(["POST", "PATCH", "PUT", "DELETE"]);
const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

const CONTROL_CHAR_PATTERN = /[\u0000-\u001F\u007F]/;
const VALID_HOST_PATTERN =
  /^(?:[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?|\[[0-9a-f:]+\])(?::\d{1,5})?$/i;

export interface ValidateOriginAndHostOptions {
  /**
   * When `true`, requires an explicit `Origin` (or verified `Referer`) even if
   * no `Cookie` header is attached. Defaults to requiring explicit origin verification
   * whenever `Origin`, `Referer`, `Sec-Fetch-Site`, or `Cookie` browser signals are present.
   */
  readonly requireOrigin?: boolean;
}

function isLoopbackHostname(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  return lower === "localhost" || lower === "127.0.0.1" || lower === "[::1]";
}

export interface OriginAllowlistPolicy {
  readonly origins: ReadonlySet<string>;
  readonly hosts: ReadonlySet<string>;
  readonly primaryOrigin: string | null;
}

/**
 * Resolves the authoritative origin/host allowlist for CSRF validation and OAuth redirects:
 * - Prefers runtime `ALLOWED_APP_ORIGINS` (server-side, dynamically configurable per deployment).
 * - Includes explicitly configured `NEXT_PUBLIC_SITE_URL` if set.
 * - Falls back to `http://localhost:3000` ONLY when neither is configured AND
 *   `ENFORCE_PRODUCTION_ORIGINS` is not enabled.
 */
export function buildAllowedOriginsAndHosts(): OriginAllowlistPolicy {
  const serverEnv = getServerEnv();
  const publicEnv = getPublicEnv();
  const publicSiteConfigured = isPublicSiteUrlConfigured();

  const configuredOrigins: string[] = [...serverEnv.allowedAppOrigins];
  if (publicSiteConfigured && !configuredOrigins.includes(publicEnv.siteUrl)) {
    configuredOrigins.push(publicEnv.siteUrl);
  }
  if (serverEnv.allowedAppOrigins.length === 0) {
    for (const vercelOrigin of serverEnv.vercelOrigins) {
      if (!configuredOrigins.includes(vercelOrigin)) {
        configuredOrigins.push(vercelOrigin);
      }
    }
  }

  if (configuredOrigins.length === 0) {
    if (serverEnv.enforceProductionOrigins) {
      throw new ApiForbiddenError(
        "Server allowed application origins are not configured.",
        "FORBIDDEN_ORIGIN",
      );
    }
    configuredOrigins.push(publicEnv.siteUrl);
  }

  const origins = new Set<string>();
  const hosts = new Set<string>();

  for (const origin of configuredOrigins) {
    const parsedSite = new URL(origin);
    origins.add(parsedSite.origin);
    hosts.add(parsedSite.host.toLowerCase());

    if (
      parsedSite.protocol === "http:" &&
      isLoopbackHostname(parsedSite.hostname)
    ) {
      const portSuffix = parsedSite.port ? `:${parsedSite.port}` : "";
      for (const loopbackHost of ["localhost", "127.0.0.1"]) {
        origins.add(`http://${loopbackHost}${portSuffix}`);
        hosts.add(`${loopbackHost}${portSuffix}`);
      }
    }
  }

  return {
    origins,
    hosts,
    primaryOrigin: configuredOrigins[0] ?? null,
  };
}

/**
 * Resolves the safe canonical origin for server-side redirects (e.g., `/auth/callback`),
 * strictly ignoring forwarding headers (`X-Forwarded-Host`, `X-Forwarded-Proto`, `Forwarded`).
 */
export function resolveCanonicalOriginForRedirect(requestUrl: URL): string {
  const policy = buildAllowedOriginsAndHosts();
  if (policy.origins.has(requestUrl.origin)) {
    return requestUrl.origin;
  }
  return policy.primaryOrigin ?? requestUrl.origin;
}

/**
 * Validates production origin readiness when explicit origin enforcement checks are run.
 * Distinguishes loopback development defaults from HTTPS production origin requirements.
 */
export function validateProductionOriginConfiguration(): {
  readonly valid: boolean;
  readonly issues: readonly string[];
  readonly allowedOrigins: readonly string[];
} {
  const serverEnv = getServerEnv();
  const publicEnv = getPublicEnv();
  const publicSiteConfigured = isPublicSiteUrlConfigured();
  const issues: string[] = [];

  if (serverEnv.invalidAllowedAppOrigins.length > 0) {
    issues.push(
      `ALLOWED_APP_ORIGINS contains ${serverEnv.invalidAllowedAppOrigins.length} invalid origin entry(ies).`,
    );
  }

  const candidateOrigins: string[] = [...serverEnv.allowedAppOrigins];
  if (publicSiteConfigured && !candidateOrigins.includes(publicEnv.siteUrl)) {
    candidateOrigins.push(publicEnv.siteUrl);
  }
  if (serverEnv.allowedAppOrigins.length === 0) {
    for (const vercelOrigin of serverEnv.vercelOrigins) {
      if (!candidateOrigins.includes(vercelOrigin)) {
        candidateOrigins.push(vercelOrigin);
      }
    }
  }

  if (candidateOrigins.length === 0) {
    issues.push(
      "Neither ALLOWED_APP_ORIGINS nor NEXT_PUBLIC_SITE_URL is explicitly configured; falling back to http://localhost:3000 is unsafe for production.",
    );
    return {
      valid: false,
      issues,
      allowedOrigins: [],
    };
  }

  for (const origin of candidateOrigins) {
    const parsed = new URL(origin);
    if (isLoopbackHostname(parsed.hostname)) {
      issues.push(
        `Configured production allowlist includes loopback origin ${parsed.origin}.`,
      );
    } else if (parsed.protocol !== "https:") {
      issues.push(
        `Configured production origin ${parsed.origin} must use https://.`,
      );
    }
  }

  return {
    valid: issues.length === 0,
    issues,
    allowedOrigins: candidateOrigins,
  };
}

function logRejectedOriginOrHost(
  reason: string,
  request: Pick<Request, "method" | "headers">,
  allowedHosts: ReadonlySet<string>,
): void {
  console.warn("[cinemind:origin-guard] Rejected state-changing request", {
    reason,
    method: request.method,
    host: request.headers.get("host"),
    forwardedHost: request.headers.get("x-forwarded-host"),
    originPresent: request.headers.has("origin"),
    origin: request.headers.get("origin"),
    allowedHosts: Array.from(allowedHosts),
  });
}

function validateHostHeader(
  hostHeader: string | null,
  allowedHosts: ReadonlySet<string>,
  request: Pick<Request, "method" | "headers">,
): void {
  if (hostHeader === null) {
    return;
  }

  const trimmed = hostHeader.trim();
  if (
    trimmed.length === 0 ||
    CONTROL_CHAR_PATTERN.test(trimmed) ||
    trimmed.includes(",") ||
    trimmed.includes("@") ||
    trimmed.includes("/") ||
    trimmed.includes("\\") ||
    !VALID_HOST_PATTERN.test(trimmed)
  ) {
    logRejectedOriginOrHost("malformed_host", request, allowedHosts);
    throw new ApiForbiddenError(
      "Malformed Host header rejected.",
      "FORBIDDEN_HOST",
    );
  }

  const normalizedHost = trimmed.toLowerCase();
  if (!allowedHosts.has(normalizedHost)) {
    logRejectedOriginOrHost("host_mismatch", request, allowedHosts);
    throw new ApiForbiddenError(
      "Request Host header does not match allowed application host.",
      "FORBIDDEN_HOST",
    );
  }
}

function parseStrictOriginHeader(rawOrigin: string): string {
  const trimmed = rawOrigin.trim();
  if (
    trimmed.length === 0 ||
    trimmed.toLowerCase() === "null" ||
    CONTROL_CHAR_PATTERN.test(trimmed) ||
    trimmed.startsWith("//") ||
    trimmed.includes("\\")
  ) {
    throw new ApiForbiddenError(
      "Invalid or unsafe Origin header.",
      "FORBIDDEN_ORIGIN",
    );
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new ApiForbiddenError(
      "Malformed Origin header rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new ApiForbiddenError(
      "Unsupported Origin protocol rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  // Exact origin must contain only scheme + host (+ optional port), no path/query/userinfo.
  if (parsed.origin !== trimmed) {
    throw new ApiForbiddenError(
      "Malformed Origin header rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  return parsed.origin;
}

function parseRefererOrigin(rawReferer: string): string {
  const trimmed = rawReferer.trim();
  if (
    trimmed.length === 0 ||
    CONTROL_CHAR_PATTERN.test(trimmed) ||
    trimmed.startsWith("//") ||
    trimmed.includes("\\")
  ) {
    throw new ApiForbiddenError(
      "Invalid Referer header rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new ApiForbiddenError(
      "Malformed Referer header rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new ApiForbiddenError(
      "Unsupported Referer protocol rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  return parsed.origin;
}

/**
 * Enforces CSRF Origin and Host validation for state-changing HTTP methods
 * (`POST`, `PATCH`, `PUT`, `DELETE`).
 *
 * Security invariants:
 * - Leaves `GET`, `HEAD`, and `OPTIONS` untouched.
 * - Ignores `X-Forwarded-Host`, `X-Forwarded-Proto`, and `Forwarded` so
 *   client-supplied proxy headers can never spoof or bypass validation.
 * - Validates `Host` (when present) strictly against `NEXT_PUBLIC_SITE_URL`.
 * - Rejects mismatched, external, malformed, `null`, or protocol-relative `Origin`.
 * - Rejects `Sec-Fetch-Site: cross-site`, mismatched `Referer`, and cookie-bearing
 *   browser mutations missing both `Origin` and a valid same-origin `Referer`.
 */
export function validateMutationOriginAndHost(
  request: Pick<Request, "method" | "headers">,
  options: ValidateOriginAndHostOptions = {},
): void {
  const method = request.method.trim().toUpperCase();
  if (SAFE_METHODS.has(method)) {
    return;
  }

  if (!STATE_CHANGING_METHODS.has(method)) {
    return;
  }

  const { origins: allowedOrigins, hosts: allowedHosts } =
    buildAllowedOriginsAndHosts();

  // 1. Validate Host independently; X-Forwarded-Host is never consulted.
  validateHostHeader(request.headers.get("host"), allowedHosts, request);

  // 2. Reject explicit cross-site Fetch Metadata if present.
  const secFetchSite = request.headers.get("sec-fetch-site")?.trim().toLowerCase();
  if (secFetchSite && secFetchSite !== "same-origin" && secFetchSite !== "same-site" && secFetchSite !== "none") {
    throw new ApiForbiddenError(
      "Cross-site state-changing request rejected.",
      "FORBIDDEN_ORIGIN",
    );
  }

  // 3. Enforce strict Origin header validation when present.
  const originHeader = request.headers.get("origin");
  if (originHeader !== null) {
    const parsedOrigin = parseStrictOriginHeader(originHeader);
    if (!allowedOrigins.has(parsedOrigin)) {
      logRejectedOriginOrHost("origin_mismatch", request, allowedHosts);
      throw new ApiForbiddenError(
        "Cross-origin state-changing request rejected.",
        "FORBIDDEN_ORIGIN",
      );
    }
    return;
  }

  // 4. Absent Origin: inspect Referer if present, and reject cookie-bearing requests without proof.
  const refererHeader = request.headers.get("referer");
  if (refererHeader !== null) {
    const refererOrigin = parseRefererOrigin(refererHeader);
    if (!allowedOrigins.has(refererOrigin)) {
      throw new ApiForbiddenError(
        "Cross-origin Referer rejected.",
        "FORBIDDEN_ORIGIN",
      );
    }
    return;
  }

  const hasCookieHeader =
    (request.headers.get("cookie")?.trim().length ?? 0) > 0;
  if (options.requireOrigin || hasCookieHeader) {
    throw new ApiForbiddenError(
      "State-changing request requires a valid same-origin Origin header.",
      "FORBIDDEN_ORIGIN",
    );
  }
}
