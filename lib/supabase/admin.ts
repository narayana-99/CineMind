import "server-only";

import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { getSupabasePublicConfig } from "@/lib/env";
import { getServerEnv } from "@/lib/env.server";
import type {
  Database,
  ModelVersionTableInsert,
  ModelVersionTableRow,
} from "@/lib/supabase/types";

export type CineMindAdminClient = SupabaseClient<Database>;

/**
 * Creates a privileged administrative Supabase client using `SUPABASE_SERVICE_ROLE_KEY`.
 *
 * SECURITY BOUNDARY:
 * - Strictly protected by `import "server-only"`.
 * - Reserved exclusively for administrative ML model-registry operations.
 * - NEVER use this client for normal user CRUD requests (use `server.ts` / `client.ts`).
 */
export function createSupabaseAdminClient(): CineMindAdminClient | null {
  const publicConfig = getSupabasePublicConfig();
  const { supabaseServiceRoleKey } = getServerEnv();

  if (!publicConfig || !supabaseServiceRoleKey) {
    return null;
  }

  return createClient<Database>(publicConfig.url, supabaseServiceRoleKey, {
    auth: {
      persistSession: false,
      autoRefreshToken: false,
      detectSessionInUrl: false,
    },
  });
}

async function invokeActivateModelVersionRpc(
  adminClient: CineMindAdminClient,
  versionTag: string,
): Promise<ModelVersionTableRow> {
  const trimmedTag = versionTag.trim();
  if (trimmedTag.length === 0) {
    throw new Error("Cannot activate model version: versionTag must be non-empty.");
  }

  const { data, error } = await adminClient
    .rpc("activate_model_version", { p_version_tag: trimmedTag })
    .single();

  if (error || !data) {
    throw new Error(
      `Failed to atomically activate model version ${trimmedTag}: ${error?.message ?? "Unknown error"}`,
    );
  }

  return data;
}

/**
 * Administrative operation to atomically switch the single active ML model
 * version inside a single PostgreSQL transaction via `activate_model_version`.
 * Fails cleanly without leaving zero active versions and never falls back to
 * non-atomic multi-step updates.
 */
export async function activateModelVersion(
  versionTag: string,
): Promise<ModelVersionTableRow> {
  const adminClient = createSupabaseAdminClient();
  if (!adminClient) {
    throw new Error(
      "Cannot activate model version: Supabase URL or SUPABASE_SERVICE_ROLE_KEY is missing.",
    );
  }

  return invokeActivateModelVersionRpc(adminClient, versionTag);
}

/**
 * Administrative operation to register a trained ML model version and optionally
 * promote it atomically as the single active production model via RPC.
 */
export async function publishModelVersion(
  input: ModelVersionTableInsert,
): Promise<ModelVersionTableRow> {
  const adminClient = createSupabaseAdminClient();
  if (!adminClient) {
    throw new Error(
      "Cannot publish model version: Supabase URL or SUPABASE_SERVICE_ROLE_KEY is missing.",
    );
  }

  const trimmedTag = input.version_tag.trim();
  if (trimmedTag.length === 0) {
    throw new Error(
      "Cannot publish model version: version_tag must be non-empty.",
    );
  }

  const { is_active: wantsActive, ...baseInsert } = input;
  const normalizedBase: ModelVersionTableInsert = {
    ...baseInsert,
    version_tag: trimmedTag,
  };

  // Never deactivate the current active model before upsert completes, and omit
  // `is_active` unless `false` was explicitly requested:
  // - New rows receive PostgreSQL `DEFAULT FALSE`
  // - Existing rows keep their current `is_active` on `ON CONFLICT DO UPDATE`
  //   (an already-active version is never transiently set to `false`)
  // - Promotion to `is_active = TRUE` happens exclusively in `activate_model_version` RPC
  const upsertPayload: ModelVersionTableInsert =
    wantsActive === false
      ? { ...normalizedBase, is_active: false }
      : normalizedBase;

  const { data, error } = await adminClient
    .from("model_versions")
    .upsert(upsertPayload, { onConflict: "version_tag" })
    .select("*")
    .single();

  if (error || !data) {
    throw new Error(
      `Failed to publish model version ${trimmedTag}: ${error?.message ?? "Unknown error"}`,
    );
  }

  if (wantsActive === true) {
    return invokeActivateModelVersionRpc(adminClient, data.version_tag);
  }

  return data;
}
