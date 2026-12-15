import "server-only";

import { createServerClient } from "@supabase/ssr";
import type { SupabaseClient, User } from "@supabase/supabase-js";
import { cookies } from "next/headers";
import { getSupabasePublicConfig } from "@/lib/env";
import { isRealAuthServiceFailure } from "@/lib/supabase/auth-utils";
import {
  fetchActivePublicModelMetadata,
  fetchRecentRecommendationEvents,
} from "@/lib/supabase/queries";
import type {
  Database,
  PublicModelVersionViewRow,
  RecommendationEventTableRow,
} from "@/lib/supabase/types";

export type CineMindServerClient = SupabaseClient<Database>;

/**
 * Creates a request-scoped Supabase server client using Next.js 16 async
 * `cookies()` and the public anon key (enforcing PostgreSQL RLS).
 * Never uses `service_role`. Returns `null` if Supabase env vars are missing.
 */
export async function createSupabaseServerClient(): Promise<CineMindServerClient | null> {
  const config = getSupabasePublicConfig();
  if (!config) {
    return null;
  }

  const cookieStore = await cookies();

  return createServerClient<Database>(config.url, config.anonKey, {
    cookies: {
      getAll() {
        return cookieStore.getAll();
      },
      setAll(cookiesToSet) {
        try {
          for (const { name, value, options } of cookiesToSet) {
            cookieStore.set(name, value, options);
          }
        } catch {
          // Called from a read-only Server Component; `proxy.ts` handles cookie writes.
        }
      },
    },
  });
}

export class SupabaseAuthServiceError extends Error {
  public readonly code = "SUPABASE_AUTH_UNAVAILABLE";

  public constructor(
    message = "Supabase authentication verification failed due to a service error.",
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "SupabaseAuthServiceError";
  }
}

/**
 * Resolves the verified authenticated Supabase user for the current request
 * using `auth.getUser()` (verifies JWT signature against Supabase Auth).
 * Returns `null` when unauthenticated or when Supabase is unconfigured (guest mode),
 * and throws `SupabaseAuthServiceError` on real Auth service/network failures.
 */
export async function getAuthenticatedUser(): Promise<User | null> {
  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    return null;
  }

  let result: Awaited<ReturnType<typeof supabase.auth.getUser>>;
  try {
    result = await supabase.auth.getUser();
  } catch (error) {
    throw new SupabaseAuthServiceError(
      "Authentication service request threw unexpectedly.",
      { cause: error },
    );
  }

  if (result.error) {
    if (isRealAuthServiceFailure(result.error)) {
      throw new SupabaseAuthServiceError(result.error.message);
    }
    return null;
  }

  return result.data.user ?? null;
}

/**
 * Ordinary server-side inference metadata read using the non-privileged
 * server client and the `public_model_versions` view (no service-role access).
 */
export async function getActivePublicModelMetadata(): Promise<PublicModelVersionViewRow | null> {
  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    return null;
  }

  return fetchActivePublicModelMetadata(supabase);
}

/**
 * Cookie-authenticated server read for recent persisted recommendation events.
 * Returns `[]` cleanly when unauthenticated or when Supabase is unconfigured;
 * relies strictly on PostgreSQL RLS (`auth.uid() = user_id`), never `service_role`.
 */
export async function getAuthenticatedRecentRecommendationEvents(
  limit = 200,
): Promise<RecommendationEventTableRow[]> {
  const supabase = await createSupabaseServerClient();
  if (!supabase) {
    return [];
  }

  const { data, error } = await supabase.auth.getUser();
  if (error || !data.user) {
    return [];
  }

  return fetchRecentRecommendationEvents(supabase, { limit });
}
