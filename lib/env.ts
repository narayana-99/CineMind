import { z } from "zod";

const nonEmptyStringSchema = z
  .string()
  .trim()
  .min(1)
  .transform((value) => value);

const httpUrlStringSchema = z
  .string()
  .trim()
  .url()
  .refine(
    (value) => value.startsWith("https://") || value.startsWith("http://"),
    "URL must use http:// or https://",
  )
  .transform((value) => value.replace(/\/+$/, ""));

export function parseOptionalNonEmptyString(
  raw: string | undefined,
): string | null {
  if (raw === undefined) {
    return null;
  }
  const parsed = nonEmptyStringSchema.safeParse(raw);
  return parsed.success ? parsed.data : null;
}

export function parseOptionalHttpUrl(raw: string | undefined): string | null {
  if (raw === undefined) {
    return null;
  }
  const parsed = httpUrlStringSchema.safeParse(raw);
  return parsed.success ? parsed.data : null;
}

export interface PublicEnvConfig {
  readonly supabaseUrl: string | null;
  readonly supabaseAnonKey: string | null;
  readonly siteUrl: string;
}

export interface SupabasePublicConfig {
  readonly url: string;
  readonly anonKey: string;
  readonly siteUrl: string;
}

export class SupabaseNotConfiguredError extends Error {
  public readonly code = "SUPABASE_NOT_CONFIGURED";

  public constructor(
    message = "Supabase public environment variables (NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_ANON_KEY) are not configured.",
  ) {
    super(message);
    this.name = "SupabaseNotConfiguredError";
  }
}

/**
 * Safely reads public `NEXT_PUBLIC_*` environment variables without throwing
 * when variables are missing during build time or initial local boot.
 */
export function getPublicEnv(): PublicEnvConfig {
  // Static property access is required so Next.js can inline NEXT_PUBLIC_* variables.
  const supabaseUrl = parseOptionalHttpUrl(
    process.env.NEXT_PUBLIC_SUPABASE_URL,
  );
  const supabaseAnonKey = parseOptionalNonEmptyString(
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY,
  );
  const siteUrl =
    parseOptionalHttpUrl(process.env.NEXT_PUBLIC_SITE_URL) ??
    "http://localhost:3000";

  return {
    supabaseUrl,
    supabaseAnonKey,
    siteUrl,
  };
}

/**
 * Returns validated Supabase public configuration or `null` when unconfigured,
 * allowing Guest Mode and builds to operate cleanly without Supabase credentials.
 */
export function getSupabasePublicConfig(): SupabasePublicConfig | null {
  const publicEnv = getPublicEnv();
  if (!publicEnv.supabaseUrl || !publicEnv.supabaseAnonKey) {
    return null;
  }

  return {
    url: publicEnv.supabaseUrl,
    anonKey: publicEnv.supabaseAnonKey,
    siteUrl: publicEnv.siteUrl,
  };
}

/**
 * Returns validated Supabase public configuration or throws a typed
 * `SupabaseNotConfiguredError` when an authenticated operation requires it.
 */
export function requireSupabasePublicConfig(): SupabasePublicConfig {
  const config = getSupabasePublicConfig();
  if (!config) {
    throw new SupabaseNotConfiguredError();
  }
  return config;
}

export function isPublicSiteUrlConfigured(): boolean {
  return parseOptionalHttpUrl(process.env.NEXT_PUBLIC_SITE_URL) !== null;
}

export function isSupabaseConfigured(): boolean {
  return getSupabasePublicConfig() !== null;
}
