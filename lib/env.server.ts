import "server-only";

import {
  getPublicEnv,
  isPublicSiteUrlConfigured,
  parseOptionalHttpUrl,
  parseOptionalNonEmptyString,
} from "@/lib/env";
import type { EnvStatus } from "@/types/media";

export type TrustedProxyMode =
  | "none"
  | "reverse_proxy"
  | "cloudflare"
  | "vercel"
  | "real_ip";

export interface AllowedOriginsParseResult {
  readonly origins: readonly string[];
  readonly invalidEntries: readonly string[];
}

export interface ServerEnvConfig {
  readonly tmdbReadAccessToken: string | null;
  readonly supabaseServiceRoleKey: string | null;
  readonly mlArtifactsDir: string | null;
  readonly allowedAppOrigins: readonly string[];
  readonly invalidAllowedAppOrigins: readonly string[];
  readonly vercelOrigins: readonly string[];
  readonly enforceProductionOrigins: boolean;
  readonly upstashRedisRestUrl: string | null;
  readonly upstashRedisRestToken: string | null;
  readonly rateLimitSalt: string | null;
  readonly rateLimitTrustProxy: TrustedProxyMode;
  readonly rateLimitTrustProxyInvalid: boolean;
  readonly rateLimitTrustedProxyCount: number;
  readonly rateLimitFailOpen: boolean;
  readonly rateLimitStoreRequired: boolean;
}

export interface SecurityRuntimeStatus {
  readonly distributedRateLimitConfigured: boolean;
  readonly rateLimitStoreRequired: boolean;
  readonly rateLimitFailOpen: boolean;
  readonly trustProxyMode: TrustedProxyMode;
  readonly trustProxyInvalid: boolean;
  readonly rateLimitSaltConfigured: boolean;
  readonly allowedOriginsConfigured: boolean;
  readonly invalidAllowedOriginsCount: number;
  readonly publicSiteUrlConfigured: boolean;
  readonly enforceProductionOrigins: boolean;
}

export function parseAllowedAppOrigins(
  raw: string | undefined,
): AllowedOriginsParseResult {
  const parsed = parseOptionalNonEmptyString(raw);
  if (!parsed) {
    return { origins: [], invalidEntries: [] };
  }

  const origins: string[] = [];
  const invalidEntries: string[] = [];
  const seen = new Set<string>();

  for (const rawEntry of parsed.split(",")) {
    const trimmed = rawEntry.trim();
    if (!trimmed) {
      continue;
    }

    try {
      const url = new URL(trimmed);
      if (url.protocol !== "http:" && url.protocol !== "https:") {
        invalidEntries.push(trimmed);
        continue;
      }
      if (
        url.username !== "" ||
        url.password !== "" ||
        url.pathname !== "/" ||
        url.search !== "" ||
        url.hash !== ""
      ) {
        invalidEntries.push(trimmed);
        continue;
      }
      if (!seen.has(url.origin)) {
        seen.add(url.origin);
        origins.push(url.origin);
      }
    } catch {
      invalidEntries.push(trimmed);
    }
  }

  return { origins, invalidEntries };
}

export function parseTrustedProxyMode(raw: string | undefined): {
  readonly mode: TrustedProxyMode;
  readonly invalid: boolean;
} {
  const value = parseOptionalNonEmptyString(raw)?.toLowerCase();
  if (!value || value === "false" || value === "off" || value === "none") {
    return { mode: "none", invalid: false };
  }
  if (value === "true" || value === "reverse_proxy" || value === "xff") {
    return { mode: "reverse_proxy", invalid: false };
  }
  if (value === "cloudflare") {
    return { mode: "cloudflare", invalid: false };
  }
  if (value === "vercel") {
    return { mode: "vercel", invalid: false };
  }
  if (value === "real_ip") {
    return { mode: "real_ip", invalid: false };
  }
  return { mode: "none", invalid: true };
}

function parseTrustedProxyCount(raw: string | undefined): number {
  const value = parseOptionalNonEmptyString(raw);
  if (!value || !/^\d+$/.test(value)) {
    return 1;
  }
  const parsed = Number.parseInt(value, 10);
  if (!Number.isSafeInteger(parsed) || parsed < 1) {
    return 1;
  }
  return Math.min(parsed, 10);
}

function parseBooleanFlag(raw: string | undefined): boolean {
  const value = parseOptionalNonEmptyString(raw)?.toLowerCase();
  return value === "true" || value === "1" || value === "yes";
}

function parseVercelDeploymentOrigins(): readonly string[] {
  const isVercel = parseOptionalNonEmptyString(process.env.VERCEL);
  if (isVercel !== "1" && isVercel?.toLowerCase() !== "true") {
    return [];
  }

  const rawHosts = [
    process.env.VERCEL_PROJECT_PRODUCTION_URL,
    process.env.VERCEL_BRANCH_URL,
    process.env.VERCEL_URL,
  ];
  const origins: string[] = [];
  const seen = new Set<string>();

  for (const rawHost of rawHosts) {
    const trimmed = parseOptionalNonEmptyString(rawHost);
    if (!trimmed) {
      continue;
    }

    const candidateHost = trimmed.replace(/^https?:\/\//i, "").toLowerCase();
    if (
      !/^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::\d{1,5})?$/.test(candidateHost) ||
      candidateHost === "localhost" ||
      candidateHost.startsWith("localhost:") ||
      candidateHost === "127.0.0.1" ||
      candidateHost.startsWith("127.0.0.1:")
    ) {
      continue;
    }

    try {
      const parsed = new URL(`https://${candidateHost}`);
      if (!seen.has(parsed.origin)) {
        seen.add(parsed.origin);
        origins.push(parsed.origin);
      }
    } catch {
      // Ignore malformed platform host strings
    }
  }

  return origins;
}

export class ServerSecretMissingError extends Error {
  public readonly code: string;

  public constructor(secretName: string) {
    super(`Required server-only secret ${secretName} is not configured.`);
    this.name = "ServerSecretMissingError";
    this.code = `MISSING_${secretName}`;
  }
}

/**
 * Safely reads server-only environment secrets and private filesystem locations.
 * Compile-time protected via `import "server-only"` so it cannot enter client bundles.
 * Never throws during module import or `next build` when variables are unset.
 */
export function getServerEnv(): ServerEnvConfig {
  const allowedOrigins = parseAllowedAppOrigins(
    process.env.ALLOWED_APP_ORIGINS,
  );
  const proxyMode = parseTrustedProxyMode(process.env.RATE_LIMIT_TRUST_PROXY);

  return {
    tmdbReadAccessToken: parseOptionalNonEmptyString(
      process.env.TMDB_READ_ACCESS_TOKEN,
    ),
    supabaseServiceRoleKey: parseOptionalNonEmptyString(
      process.env.SUPABASE_SERVICE_ROLE_KEY,
    ),
    mlArtifactsDir: parseOptionalNonEmptyString(process.env.ML_ARTIFACTS_DIR),
    allowedAppOrigins: allowedOrigins.origins,
    invalidAllowedAppOrigins: allowedOrigins.invalidEntries,
    vercelOrigins: parseVercelDeploymentOrigins(),
    enforceProductionOrigins: parseBooleanFlag(
      process.env.ENFORCE_PRODUCTION_ORIGINS,
    ),
    upstashRedisRestUrl: parseOptionalHttpUrl(
      process.env.UPSTASH_REDIS_REST_URL,
    ),
    upstashRedisRestToken: parseOptionalNonEmptyString(
      process.env.UPSTASH_REDIS_REST_TOKEN,
    ),
    rateLimitSalt: parseOptionalNonEmptyString(process.env.RATE_LIMIT_SALT),
    rateLimitTrustProxy: proxyMode.mode,
    rateLimitTrustProxyInvalid: proxyMode.invalid,
    rateLimitTrustedProxyCount: parseTrustedProxyCount(
      process.env.RATE_LIMIT_TRUSTED_PROXY_COUNT,
    ),
    rateLimitFailOpen: parseBooleanFlag(process.env.RATE_LIMIT_FAIL_OPEN),
    rateLimitStoreRequired: parseBooleanFlag(
      process.env.RATE_LIMIT_STORE_REQUIRED,
    ),
  };
}

export function requireTmdbReadAccessToken(): string {
  const { tmdbReadAccessToken } = getServerEnv();
  if (!tmdbReadAccessToken) {
    throw new ServerSecretMissingError("TMDB_READ_ACCESS_TOKEN");
  }
  return tmdbReadAccessToken;
}

export function requireSupabaseServiceRoleKey(): string {
  const { supabaseServiceRoleKey } = getServerEnv();
  if (!supabaseServiceRoleKey) {
    throw new ServerSecretMissingError("SUPABASE_SERVICE_ROLE_KEY");
  }
  return supabaseServiceRoleKey;
}

/**
 * Computes safe boolean readiness flags for server-rendered setup banners
 * and health checks without exposing any secret values or filesystem paths.
 * `ML_ARTIFACTS_DIR` remains optional so the app runs cleanly in content-only
 * or cold-start modes without local model artifacts.
 */
export function getEnvStatus(): EnvStatus {
  const publicEnv = getPublicEnv();
  const serverEnv = getServerEnv();

  const missingKeys: string[] = [];

  if (!serverEnv.tmdbReadAccessToken) {
    missingKeys.push("TMDB_READ_ACCESS_TOKEN");
  }
  if (!publicEnv.supabaseUrl) {
    missingKeys.push("NEXT_PUBLIC_SUPABASE_URL");
  }
  if (!publicEnv.supabaseAnonKey) {
    missingKeys.push("NEXT_PUBLIC_SUPABASE_ANON_KEY");
  }

  return {
    tmdbConfigured: serverEnv.tmdbReadAccessToken !== null,
    supabaseConfigured:
      publicEnv.supabaseUrl !== null && publicEnv.supabaseAnonKey !== null,
    mlArtifactsConfigured: serverEnv.mlArtifactsDir !== null,
    missingKeys,
  };
}

/**
 * Returns non-secret operational security configuration flags (safe for health/readiness checks).
 */
export function getSecurityRuntimeStatus(): SecurityRuntimeStatus {
  const serverEnv = getServerEnv();
  return {
    distributedRateLimitConfigured:
      serverEnv.upstashRedisRestUrl !== null &&
      serverEnv.upstashRedisRestToken !== null,
    rateLimitStoreRequired: serverEnv.rateLimitStoreRequired,
    rateLimitFailOpen: serverEnv.rateLimitFailOpen,
    trustProxyMode: serverEnv.rateLimitTrustProxy,
    trustProxyInvalid: serverEnv.rateLimitTrustProxyInvalid,
    rateLimitSaltConfigured: serverEnv.rateLimitSalt !== null,
    allowedOriginsConfigured: serverEnv.allowedAppOrigins.length > 0,
    invalidAllowedOriginsCount: serverEnv.invalidAllowedAppOrigins.length,
    publicSiteUrlConfigured: isPublicSiteUrlConfigured(),
    enforceProductionOrigins: serverEnv.enforceProductionOrigins,
  };
}
