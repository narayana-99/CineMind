import { createBrowserClient } from "@supabase/ssr";
import type { SupabaseClient } from "@supabase/supabase-js";
import { getSupabasePublicConfig } from "@/lib/env";
import type { Database } from "@/lib/supabase/types";

export type CineMindBrowserClient = SupabaseClient<Database>;

let cachedBrowserClient: CineMindBrowserClient | null = null;
let cachedConfigKey: string | null = null;

/**
 * Returns a Supabase browser client using public anon credentials + RLS.
 * Returns `null` when Supabase environment variables are not configured,
 * allowing Guest Mode to operate without runtime errors.
 */
export function createSupabaseBrowserClient(): CineMindBrowserClient | null {
  const config = getSupabasePublicConfig();
  if (!config) {
    return null;
  }

  const nextKey = `${config.url}::${config.anonKey}`;
  if (cachedBrowserClient && cachedConfigKey === nextKey) {
    return cachedBrowserClient;
  }

  cachedBrowserClient = createBrowserClient<Database>(
    config.url,
    config.anonKey,
  );
  cachedConfigKey = nextKey;

  return cachedBrowserClient;
}

/**
 * Clears the cached browser client instance (primarily for tests).
 */
export function resetSupabaseBrowserClientCache(): void {
  cachedBrowserClient = null;
  cachedConfigKey = null;
}
