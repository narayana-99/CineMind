import type { SupabaseClient } from "@supabase/supabase-js";
import type {
  Database,
  ProfileTableRow,
  ProfileTableUpdate,
  PublicModelVersionViewRow,
  RecommendationEventTableInsert,
  RecommendationEventTableRow,
  SeenMovieTableInsert,
  SeenMovieTableRow,
  WatchlistTableInsert,
  WatchlistTableRow,
} from "@/lib/supabase/types";
import type { MediaType } from "@/types/media";

/**
 * User-scoped Supabase client type (anon key + session cookies with RLS enforced).
 */
export type UserScopedSupabaseClient = SupabaseClient<Database>;

export async function fetchUserProfile(
  supabase: UserScopedSupabaseClient,
  userId: string,
): Promise<ProfileTableRow | null> {
  const { data, error } = await supabase
    .from("profiles")
    .select("*")
    .eq("id", userId)
    .maybeSingle();

  if (error) {
    throw new Error(`Failed to load profile: ${error.message}`);
  }

  return data;
}

export async function updateUserProfile(
  supabase: UserScopedSupabaseClient,
  userId: string,
  updates: ProfileTableUpdate,
): Promise<ProfileTableRow> {
  const { data, error } = await supabase
    .from("profiles")
    .upsert({ id: userId, ...updates }, { onConflict: "id" })
    .select("*")
    .single();

  if (error || !data) {
    throw new Error(
      `Failed to save profile: ${error?.message ?? "Unknown error"}`,
    );
  }

  return data;
}

export class InvalidModelVersionReferenceError extends Error {
  public readonly code = "INVALID_MODEL_VERSION";

  public constructor(
    message = "Referenced model version does not exist or is unavailable.",
  ) {
    super(message);
    this.name = "InvalidModelVersionReferenceError";
  }
}

export function isModelVersionForeignKeyError(error: unknown): boolean {
  if (typeof error !== "object" || error === null) {
    return false;
  }
  const record = error as {
    readonly code?: unknown;
    readonly message?: unknown;
    readonly details?: unknown;
    readonly constraint?: unknown;
  };
  const code = typeof record.code === "string" ? record.code.trim() : "";
  const message = typeof record.message === "string" ? record.message : "";
  const details = typeof record.details === "string" ? record.details : "";
  const constraint =
    typeof record.constraint === "string" ? record.constraint : "";
  const combined = `${message} ${details} ${constraint}`.toLowerCase();

  return (
    code === "23503" &&
    (combined.includes("model_version_id") ||
      combined.includes("model_versions") ||
      combined.includes("recommendation_events_model_version_id_fkey"))
  );
}

export const DEFAULT_LIBRARY_PAGE_SIZE = 20;
export const MAX_LIBRARY_PAGE_SIZE = 50;
export const DEFAULT_SEEN_HISTORY_HYDRATION_LIMIT = 500;
export const MAX_SEEN_HISTORY_HYDRATION_LIMIT = 1_000;
export const DEFAULT_WATCHLIST_HYDRATION_LIMIT = 250;
export const MAX_WATCHLIST_HYDRATION_LIMIT = 500;

export interface PaginatedQueryResult<T> {
  readonly rows: T[];
  readonly totalItems: number;
}

function normalizePaginationWindow(
  page = 1,
  pageSize = DEFAULT_LIBRARY_PAGE_SIZE,
): { readonly from: number; readonly to: number } {
  if (!Number.isInteger(page) || page < 1) {
    throw new Error(`Invalid page "${page}": expected a positive integer.`);
  }
  if (
    !Number.isInteger(pageSize) ||
    pageSize < 1 ||
    pageSize > MAX_LIBRARY_PAGE_SIZE
  ) {
    throw new Error(
      `Invalid pageSize "${pageSize}": expected an integer between 1 and ${MAX_LIBRARY_PAGE_SIZE}.`,
    );
  }
  const from = (page - 1) * pageSize;
  const to = from + pageSize - 1;
  return { from, to };
}

/**
 * Fetches bounded recent seen-history entries for recommendation hydration in
 * deterministic descending order (`watched_at DESC, id DESC`).
 * Caps rows (`default 500`, `max 1000`) to avoid unbounded DB/memory payloads
 * while preserving the user's most recent preferences and BPR signals.
 */
export async function fetchSeenMovies(
  supabase: UserScopedSupabaseClient,
  userId: string,
  options: { readonly limit?: number } = {},
): Promise<SeenMovieTableRow[]> {
  const requestedLimit = options.limit ?? DEFAULT_SEEN_HISTORY_HYDRATION_LIMIT;
  if (!Number.isInteger(requestedLimit) || requestedLimit < 1) {
    throw new Error(
      `Invalid seen movies limit "${requestedLimit}": expected a positive integer.`,
    );
  }
  const safeLimit = Math.min(MAX_SEEN_HISTORY_HYDRATION_LIMIT, requestedLimit);

  const { data, error } = await supabase
    .from("seen_movies")
    .select("*")
    .eq("user_id", userId)
    .order("watched_at", { ascending: false })
    .order("id", { ascending: false })
    .limit(safeLimit);

  if (error) {
    throw new Error(`Failed to load seen movies: ${error.message}`);
  }

  return data ?? [];
}

export async function fetchSeenMoviesForTmdbIds(
  supabase: UserScopedSupabaseClient,
  userId: string,
  tmdbIds: readonly number[],
): Promise<SeenMovieTableRow[]> {
  const uniqueIds = Array.from(
    new Set(tmdbIds.filter((id) => Number.isInteger(id) && id > 0)),
  );
  if (uniqueIds.length === 0) {
    return [];
  }

  const { data, error } = await supabase
    .from("seen_movies")
    .select("*")
    .eq("user_id", userId)
    .in("tmdb_id", uniqueIds);

  if (error) {
    throw new Error(`Failed to load matching seen movies: ${error.message}`);
  }

  return data ?? [];
}

export async function fetchSeenMoviesPaginated(
  supabase: UserScopedSupabaseClient,
  userId: string,
  options: { readonly page?: number; readonly pageSize?: number } = {},
): Promise<PaginatedQueryResult<SeenMovieTableRow>> {
  const { from, to } = normalizePaginationWindow(
    options.page ?? 1,
    options.pageSize ?? DEFAULT_LIBRARY_PAGE_SIZE,
  );

  const { data, error, count } = await supabase
    .from("seen_movies")
    .select("*", { count: "exact" })
    .eq("user_id", userId)
    .order("watched_at", { ascending: false })
    .order("id", { ascending: false })
    .range(from, to);

  if (error) {
    throw new Error(`Failed to load seen movies: ${error.message}`);
  }

  const rows = data ?? [];
  return {
    rows,
    totalItems: typeof count === "number" ? count : rows.length,
  };
}

export async function upsertSeenMovies(
  supabase: UserScopedSupabaseClient,
  entries: readonly SeenMovieTableInsert[],
): Promise<SeenMovieTableRow[]> {
  if (entries.length === 0) {
    return [];
  }

  const { data, error } = await supabase
    .from("seen_movies")
    .upsert([...entries], { onConflict: "user_id,tmdb_id,media_type" })
    .select("*");

  if (error) {
    throw new Error(`Failed to save seen movies: ${error.message}`);
  }

  return data ?? [];
}

export async function removeSeenMovie(
  supabase: UserScopedSupabaseClient,
  userId: string,
  tmdbId: number,
  mediaType: MediaType,
): Promise<boolean> {
  const { error, count } = await supabase
    .from("seen_movies")
    .delete({ count: "exact" })
    .eq("user_id", userId)
    .eq("tmdb_id", tmdbId)
    .eq("media_type", mediaType);

  if (error) {
    throw new Error(`Failed to remove seen movie: ${error.message}`);
  }

  return (count ?? 0) > 0;
}

/**
 * Fetches bounded recent watchlist entries for recommendation hydration in
 * deterministic descending order (`added_at DESC, id DESC`).
 * Caps rows (`default 250`, `max 500`) to avoid unbounded DB/memory payloads
 * during recommendation requests.
 */
export async function fetchWatchlist(
  supabase: UserScopedSupabaseClient,
  userId: string,
  options: { readonly limit?: number } = {},
): Promise<WatchlistTableRow[]> {
  const requestedLimit = options.limit ?? DEFAULT_WATCHLIST_HYDRATION_LIMIT;
  if (!Number.isInteger(requestedLimit) || requestedLimit < 1) {
    throw new Error(
      `Invalid watchlist limit "${requestedLimit}": expected a positive integer.`,
    );
  }
  const safeLimit = Math.min(MAX_WATCHLIST_HYDRATION_LIMIT, requestedLimit);

  const { data, error } = await supabase
    .from("watchlist")
    .select("*")
    .eq("user_id", userId)
    .order("added_at", { ascending: false })
    .order("id", { ascending: false })
    .limit(safeLimit);

  if (error) {
    throw new Error(`Failed to load watchlist: ${error.message}`);
  }

  return data ?? [];
}

export async function fetchWatchlistForTmdbIds(
  supabase: UserScopedSupabaseClient,
  userId: string,
  tmdbIds: readonly number[],
): Promise<WatchlistTableRow[]> {
  const uniqueIds = Array.from(
    new Set(tmdbIds.filter((id) => Number.isInteger(id) && id > 0)),
  );
  if (uniqueIds.length === 0) {
    return [];
  }

  const { data, error } = await supabase
    .from("watchlist")
    .select("*")
    .eq("user_id", userId)
    .in("tmdb_id", uniqueIds);

  if (error) {
    throw new Error(`Failed to load matching watchlist items: ${error.message}`);
  }

  return data ?? [];
}

export async function fetchWatchlistPaginated(
  supabase: UserScopedSupabaseClient,
  userId: string,
  options: { readonly page?: number; readonly pageSize?: number } = {},
): Promise<PaginatedQueryResult<WatchlistTableRow>> {
  const { from, to } = normalizePaginationWindow(
    options.page ?? 1,
    options.pageSize ?? DEFAULT_LIBRARY_PAGE_SIZE,
  );

  const { data, error, count } = await supabase
    .from("watchlist")
    .select("*", { count: "exact" })
    .eq("user_id", userId)
    .order("added_at", { ascending: false })
    .order("id", { ascending: false })
    .range(from, to);

  if (error) {
    throw new Error(`Failed to load watchlist: ${error.message}`);
  }

  const rows = data ?? [];
  return {
    rows,
    totalItems: typeof count === "number" ? count : rows.length,
  };
}

export async function upsertWatchlistItems(
  supabase: UserScopedSupabaseClient,
  entries: readonly WatchlistTableInsert[],
): Promise<WatchlistTableRow[]> {
  if (entries.length === 0) {
    return [];
  }

  const { data, error } = await supabase
    .from("watchlist")
    .upsert([...entries], { onConflict: "user_id,tmdb_id,media_type" })
    .select("*");

  if (error) {
    throw new Error(`Failed to save watchlist items: ${error.message}`);
  }

  return data ?? [];
}

export async function removeWatchlistItem(
  supabase: UserScopedSupabaseClient,
  userId: string,
  tmdbId: number,
  mediaType: MediaType,
): Promise<boolean> {
  const { error, count } = await supabase
    .from("watchlist")
    .delete({ count: "exact" })
    .eq("user_id", userId)
    .eq("tmdb_id", tmdbId)
    .eq("media_type", mediaType);

  if (error) {
    throw new Error(`Failed to remove watchlist item: ${error.message}`);
  }

  return (count ?? 0) > 0;
}

export const MAX_EVENT_BATCH_SIZE = 100;

/**
 * Append-only batch telemetry insert for authenticated users.
 * PostgreSQL/PostgREST executes single-array `.insert()` atomically within one
 * statement; repeated legitimate impressions are intentionally preserved since
 * `recommendation_events` has no unique client idempotency key.
 * Client-side delete/update remain disallowed by RLS.
 */
export async function recordRecommendationEvents(
  supabase: UserScopedSupabaseClient,
  events: readonly RecommendationEventTableInsert[],
): Promise<RecommendationEventTableRow[]> {
  if (events.length === 0) {
    throw new Error("Recommendation events batch must contain at least 1 event.");
  }
  if (events.length > MAX_EVENT_BATCH_SIZE) {
    throw new Error(
      `Recommendation events batch size (${events.length}) exceeds maximum (${MAX_EVENT_BATCH_SIZE}).`,
    );
  }

  const { data, error } = await supabase
    .from("recommendation_events")
    .insert([...events])
    .select("*");

  if (error) {
    if (isModelVersionForeignKeyError(error)) {
      throw new InvalidModelVersionReferenceError();
    }
    throw new Error(
      `Failed to record recommendation events: ${error.message}`,
    );
  }

  const persisted = data ?? [];
  if (persisted.length !== events.length) {
    throw new Error(
      `Recommendation events persistence count mismatch: expected ${events.length}, received ${persisted.length}.`,
    );
  }

  return persisted;
}

/**
 * Append-only telemetry insert for authenticated users.
 * Client-side delete/update are intentionally disallowed by RLS.
 */
export async function recordRecommendationEvent(
  supabase: UserScopedSupabaseClient,
  event: RecommendationEventTableInsert,
): Promise<void> {
  const { error } = await supabase
    .from("recommendation_events")
    .insert(event);

  if (error) {
    throw new Error(
      `Failed to record recommendation event: ${error.message}`,
    );
  }
}

const DEFAULT_RECENT_EVENTS_LIMIT = 200;
const MAX_RECENT_EVENTS_LIMIT = 500;

/**
 * Fetches bounded recent interaction telemetry for the current authenticated
 * user purely under PostgreSQL RLS (`auth.uid() = user_id`), returning rows in
 * deterministic ascending chronological order for ML signal aggregation.
 * Never accepts a client-supplied user ID and never uses `service_role`.
 */
export async function fetchRecentRecommendationEvents(
  supabase: UserScopedSupabaseClient,
  options: { readonly limit?: number } = {},
): Promise<RecommendationEventTableRow[]> {
  const requestedLimit = options.limit ?? DEFAULT_RECENT_EVENTS_LIMIT;
  if (!Number.isInteger(requestedLimit) || requestedLimit < 1) {
    throw new Error(
      `Invalid recommendation events limit "${requestedLimit}": expected a positive integer.`,
    );
  }
  const safeLimit = Math.min(MAX_RECENT_EVENTS_LIMIT, requestedLimit);

  const { data, error } = await supabase
    .from("recommendation_events")
    .select(
      "id, user_id, model_version_id, tmdb_id, media_type, event_type, rank_position, content_similarity_score, collaborative_score, quality_score, hybrid_score, match_percentage, scoring_mode, context_filters, created_at",
    )
    .order("created_at", { ascending: false })
    .order("id", { ascending: false })
    .limit(safeLimit);

  if (error) {
    throw new Error(
      `Failed to load recent recommendation events: ${error.message}`,
    );
  }

  const rows = data ?? [];
  // Query retrieves the N most recent events in DESC order via idx_recommendation_events_user_created;
  // sort deterministically into chronological ASC order (created_at ASC, id ASC).
  return [...rows].sort((a, b) => {
    const msA = Date.parse(a.created_at);
    const msB = Date.parse(b.created_at);
    if (Number.isFinite(msA) && Number.isFinite(msB) && msA !== msB) {
      return msA - msB;
    }
    const tsCmp = a.created_at.localeCompare(b.created_at);
    if (tsCmp !== 0) {
      return tsCmp;
    }
    return a.id.localeCompare(b.id);
  });
}

/**
 * Reads only non-sensitive active model metadata from `public.public_model_versions`.
 * Private artifact paths and internal training metrics are never exposed.
 */
export async function fetchActivePublicModelMetadata(
  supabase: UserScopedSupabaseClient,
): Promise<PublicModelVersionViewRow | null> {
  const { data, error } = await supabase
    .from("public_model_versions")
    .select("id, version_tag, algorithm, framework, is_active, trained_at")
    .eq("is_active", true)
    .maybeSingle();

  if (error) {
    throw new Error(
      `Failed to read public model metadata: ${error.message}`,
    );
  }

  return data;
}
