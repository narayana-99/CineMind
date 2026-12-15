import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/events/route";
import { MAX_JSON_BODY_BYTES } from "@/lib/api/body-reader";
import { eventsApiResponseSchema } from "@/lib/api/events-contract";
import { handleEventsPost } from "@/lib/api/events-service";
import { SlidingWindowRateLimiter } from "@/lib/api/rate-limiter";
import {
  aggregateInteractionSignals,
  DEFAULT_INTERACTION_WEIGHTS,
  isBprPositiveEventType,
} from "@/lib/ml/interactions";
import { buildUserContentProfile } from "@/lib/ml/scoring";
import { MAX_EVENT_BATCH_SIZE } from "@/lib/supabase/queries";
import { SupabaseAuthServiceError } from "@/lib/supabase/server";

const mockGetAuthenticatedUser = vi.fn();
const mockCreateSupabaseServerClient = vi.fn();
const mockCreateSupabaseAdminClient = vi.fn();
const mockRecordRecommendationEvents = vi.fn();

vi.mock("@/lib/supabase/server", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/server")>(
    "@/lib/supabase/server",
  );
  return {
    ...actual,
    getAuthenticatedUser: () => mockGetAuthenticatedUser(),
    createSupabaseServerClient: () => mockCreateSupabaseServerClient(),
  };
});

vi.mock("@/lib/supabase/admin", () => ({
  createSupabaseAdminClient: () => mockCreateSupabaseAdminClient(),
}));

vi.mock("@/lib/supabase/queries", async () => {
  const actual = await vi.importActual<typeof import("@/lib/supabase/queries")>(
    "@/lib/supabase/queries",
  );
  return {
    ...actual,
    recordRecommendationEvents: (...args: unknown[]) =>
      mockRecordRecommendationEvents(...args),
  };
});

function makeJsonPost(
  body: unknown,
  headers: Record<string, string> = { "content-type": "application/json" },
): Request {
  const serialized = typeof body === "string" ? body : JSON.stringify(body);
  return new Request("http://localhost:3000/api/events", {
    method: "POST",
    headers,
    body: serialized,
  });
}

describe("Task 11.5B: Recommendation Interaction Events API (POST /api/events)", () => {
  const FIXED_NOW_MS = Date.parse("2026-12-13T12:00:00Z");
  const rlsClientSentinel = { rlsClient: true };

  beforeEach(() => {
    vi.clearAllMocks();
    mockGetAuthenticatedUser.mockResolvedValue({ id: "auth-user-77" });
    mockCreateSupabaseServerClient.mockResolvedValue(rlsClientSentinel);
    mockRecordRecommendationEvents.mockImplementation(
      async (_client, rows: Array<Record<string, unknown>>) =>
        rows.map((row, idx) => ({
          id: `evt-${idx + 1}`,
          ...row,
        })),
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe("Authentication, RLS & Abuse Protections", () => {
    it("returns 401 for unauthenticated requests and never accesses Supabase tables or service_role", async () => {
      mockGetAuthenticatedUser.mockResolvedValueOnce(null);

      const res = await POST(
        makeJsonPost({ tmdbId: 862, mediaType: "movie", eventType: "click" }),
      );
      expect(res.status).toBe(401);
      expect(res.headers.get("Cache-Control")).toBe("private, no-store");
      expect(res.headers.get("Vary")).toBe("Cookie");
      expect(await res.json()).toMatchObject({
        error: { code: "UNAUTHORIZED" },
      });
      expect(mockRecordRecommendationEvents).not.toHaveBeenCalled();
      expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
    });

    it("preserves Supabase Auth outages as 503 instead of downgrading to guest", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});
      mockGetAuthenticatedUser.mockRejectedValueOnce(
        new SupabaseAuthServiceError("Auth upstream 503"),
      );

      const res = await handleEventsPost(
        makeJsonPost({ tmdbId: 862, mediaType: "movie", eventType: "click" }),
        { now: () => FIXED_NOW_MS, rateLimiter: new SlidingWindowRateLimiter() },
      );
      expect(res.status).toBe(503);
      expect(await res.json()).toMatchObject({
        error: { code: "SUPABASE_AUTH_UNAVAILABLE" },
      });
      spyErr.mockRestore();
    });

    it("enforces authenticated rate limits with Retry-After header", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});
      const limiter = new SlidingWindowRateLimiter({
        authenticated: { maxRequests: 2, windowMs: 60_000 },
        now: () => FIXED_NOW_MS,
      });

      const ok1 = await handleEventsPost(
        makeJsonPost({ tmdbId: 862, mediaType: "movie", eventType: "impression" }),
        { rateLimiter: limiter, now: () => FIXED_NOW_MS },
      );
      const ok2 = await handleEventsPost(
        makeJsonPost({ tmdbId: 862, mediaType: "movie", eventType: "click" }),
        { rateLimiter: limiter, now: () => FIXED_NOW_MS },
      );
      const blocked = await handleEventsPost(
        makeJsonPost({ tmdbId: 862, mediaType: "movie", eventType: "like" }),
        { rateLimiter: limiter, now: () => FIXED_NOW_MS },
      );

      expect(ok1.status).toBe(201);
      expect(ok2.status).toBe(201);
      expect(blocked.status).toBe(429);
      expect(blocked.headers.get("Retry-After")).toBe("60");
      expect(await blocked.json()).toMatchObject({
        error: { code: "RATE_LIMITED" },
      });
      spyErr.mockRestore();
    });
  });

  describe("Strict Validation & Security Boundaries", () => {
    it("accepts valid single event and bounded batch while rejecting empty, >100, invalid fields, and client user IDs", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});

      // Single event with valid optional metadata
      const singleRes = await handleEventsPost(
        makeJsonPost({
          tmdbId: 27205,
          mediaType: "movie",
          eventType: "trailer_play",
          rankPosition: 1,
          contentSimilarityScore: 0.78,
          collaborativeScore: 0.84,
          qualityScore: 0.88,
          hybridScore: 0.81,
          matchPercentage: 93,
          scoringMode: "hybrid_cf_cb",
          contextFilters: {
            mediaType: "all",
            genreIds: [878],
            region: "IN",
          },
          createdAt: "2026-12-13T11:55:00Z",
        }),
        { now: () => FIXED_NOW_MS, rateLimiter: new SlidingWindowRateLimiter() },
      );

      expect(singleRes.status).toBe(201);
      expect(singleRes.headers.get("Cache-Control")).toBe("private, no-store");
      expect(singleRes.headers.get("Vary")).toBe("Cookie");
      const singleJson = await singleRes.json();
      expect(eventsApiResponseSchema.safeParse(singleJson).success).toBe(true);
      expect(singleJson).toMatchObject({
        acceptedCount: 1,
        atomicBatch: true,
        idempotencyGuarantee: "at_least_once_append_only",
      });
      expect("rejectedCount" in singleJson).toBe(false);
      expect("partialFailure" in singleJson).toBe(false);
      // Ensure response never exposes user_id UUID or artifact paths
      expect(JSON.stringify(singleJson)).not.toContain("auth-user-77");

      // Valid batch including repeated legitimate impressions (must NOT be discarded)
      const batchRes = await handleEventsPost(
        makeJsonPost({
          events: [
            { tmdbId: 862, mediaType: "movie", eventType: "impression" },
            { tmdbId: 862, mediaType: "movie", eventType: "impression" },
            { tmdbId: 70523, mediaType: "tv", eventType: "dismiss" },
          ],
        }),
        { now: () => FIXED_NOW_MS, rateLimiter: new SlidingWindowRateLimiter() },
      );
      expect(batchRes.status).toBe(201);
      expect((await batchRes.json()).acceptedCount).toBe(3);
      expect(mockRecordRecommendationEvents).toHaveBeenLastCalledWith(
        rlsClientSentinel,
        expect.arrayContaining([
          expect.objectContaining({
            user_id: "auth-user-77",
            tmdb_id: 862,
            event_type: "impression",
          }),
          expect.objectContaining({
            user_id: "auth-user-77",
            tmdb_id: 70523,
            media_type: "tv",
            event_type: "dismiss",
          }),
        ]),
      );

      // Rejection cases (all 400 / 413 / 415 without touching DB)
      mockRecordRecommendationEvents.mockClear();
      const invalidPayloads: unknown[] = [
        { events: [] }, // empty batch
        {
          events: Array.from(
            { length: MAX_EVENT_BATCH_SIZE + 1 },
            (_, i) => ({
              tmdbId: i + 1,
              mediaType: "movie",
              eventType: "impression",
            }),
          ),
        }, // > 100
        { tmdbId: 0, mediaType: "movie", eventType: "click" }, // invalid TMDB ID
        { tmdbId: 862, mediaType: "book", eventType: "click" }, // invalid mediaType
        { tmdbId: 862, mediaType: "movie", eventType: "bookmark" }, // unknown eventType
        { tmdbId: 862, mediaType: "movie", eventType: "like", userId: "spoof" }, // spoofed userId
        { tmdbId: 862, mediaType: "movie", eventType: "like", user_id: "spoof" }, // spoofed user_id
        { tmdbId: 862, mediaType: "movie", eventType: "like", id: "550e8400-e29b-41d4-a716-446655440000" }, // disallowed primary key
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
          contextFilters: { arbitrarySql: "DROP TABLE" },
        }, // arbitrary JSON metadata forbidden
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
          matchPercentage: 105,
        }, // out-of-range metadata
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
          createdAt: "not-a-timestamp",
        },
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
          createdAt: "2020-01-01T00:00:00Z", // > 365 days in past
        },
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
          createdAt: "2026-12-13T12:15:00Z", // > 5 min in future
        },
      ];

      for (const badPayload of invalidPayloads) {
        const badRes = await handleEventsPost(makeJsonPost(badPayload), {
          now: () => FIXED_NOW_MS,
          rateLimiter: new SlidingWindowRateLimiter(),
        });
        expect(badRes.status).toBe(400);
      }

      // Malformed JSON, unsupported type, oversized body
      expect(
        (
          await handleEventsPost(makeJsonPost("{bad"), {
            now: () => FIXED_NOW_MS,
          })
        ).status,
      ).toBe(400);
      expect(
        (
          await handleEventsPost(
            makeJsonPost(
              { tmdbId: 862, mediaType: "movie", eventType: "click" },
              { "content-type": "text/plain" },
            ),
            { now: () => FIXED_NOW_MS },
          )
        ).status,
      ).toBe(415);

      const huge = JSON.stringify({
        events: Array.from({ length: 100 }, (_, i) => ({
          tmdbId: i + 1,
          mediaType: "movie",
          eventType: "impression",
          contextFilters: {
            genreIds: Array.from({ length: 30 }, (__, g) => g + 1),
          },
        })),
      });
      // Pad slightly above 128 KiB to verify body limit
      const over128KiB = `${huge}${" ".repeat(Math.max(1, MAX_JSON_BODY_BYTES + 200 - huge.length))}`;
      expect(
        (
          await handleEventsPost(makeJsonPost(over128KiB), {
            now: () => FIXED_NOW_MS,
          })
        ).status,
      ).toBe(413);

      expect(mockRecordRecommendationEvents).not.toHaveBeenCalled();
      expect(mockCreateSupabaseAdminClient).not.toHaveBeenCalled();
      spyErr.mockRestore();
    });
  });

  describe("Append-Only Query Persistence, Failure Handling & Partial Outcomes", () => {
    it("performs append-only batch insert via queries.ts without update/delete", async () => {
      const { recordRecommendationEvents: actualRecordRecommendationEvents } =
        await vi.importActual<typeof import("@/lib/supabase/queries")>(
          "@/lib/supabase/queries",
        );

      const select = vi.fn().mockResolvedValue({
        data: [
          {
            id: "uuid-1",
            user_id: "auth-user-77",
            tmdb_id: 862,
            media_type: "movie",
            event_type: "impression",
            created_at: "2026-12-13T12:00:00Z",
          },
          {
            id: "uuid-2",
            user_id: "auth-user-77",
            tmdb_id: 862,
            media_type: "movie",
            event_type: "impression",
            created_at: "2026-12-13T12:00:01Z",
          },
        ],
        error: null,
      });
      const insert = vi.fn(() => ({ select }));
      const updateSpy = vi.fn();
      const deleteSpy = vi.fn();
      const from = vi.fn(() => ({
        insert,
        update: updateSpy,
        delete: deleteSpy,
      }));

      const saved = await actualRecordRecommendationEvents({ from } as never, [
        {
          user_id: "auth-user-77",
          tmdb_id: 862,
          media_type: "movie",
          event_type: "impression",
        },
        {
          user_id: "auth-user-77",
          tmdb_id: 862,
          media_type: "movie",
          event_type: "impression",
        },
      ]);

      expect(from).toHaveBeenCalledWith("recommendation_events");
      expect(insert).toHaveBeenCalledTimes(1);
      expect(updateSpy).not.toHaveBeenCalled();
      expect(deleteSpy).not.toHaveBeenCalled();
      expect(saved).toHaveLength(2);

      // Query layer rejects unexpected returned-row-count mismatches (smaller or larger)
      select.mockResolvedValueOnce({
        data: [
          {
            id: "uuid-only-1",
            user_id: "auth-user-77",
            tmdb_id: 862,
            media_type: "movie",
            event_type: "impression",
            created_at: "2026-12-13T12:00:00Z",
          },
        ],
        error: null,
      });
      await expect(
        actualRecordRecommendationEvents({ from } as never, [
          {
            user_id: "auth-user-77",
            tmdb_id: 862,
            media_type: "movie",
            event_type: "impression",
          },
          {
            user_id: "auth-user-77",
            tmdb_id: 862,
            media_type: "movie",
            event_type: "impression",
          },
        ]),
      ).rejects.toThrow("persistence count mismatch: expected 2, received 1");

      select.mockResolvedValueOnce({
        data: null,
        error: { message: "insert failed" },
      });
      await expect(
        actualRecordRecommendationEvents({ from } as never, [
          {
            user_id: "auth-user-77",
            tmdb_id: 862,
            media_type: "movie",
            event_type: "impression",
          },
        ]),
      ).rejects.toThrow("Failed to record recommendation events: insert failed");
    });

    it("maps database failures safely and treats returned-row-count mismatches as 500 integrity errors (never 207)", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});

      mockRecordRecommendationEvents.mockRejectedValueOnce(
        new Error(
          'Failed to record recommendation events: insert violates fk constraint "recommendation_events_model_version_id_fkey"',
        ),
      );
      const errRes = await handleEventsPost(
        makeJsonPost({ tmdbId: 862, mediaType: "movie", eventType: "like" }),
        { now: () => FIXED_NOW_MS, rateLimiter: new SlidingWindowRateLimiter() },
      );
      expect(errRes.status).toBe(500);
      const errText = JSON.stringify(await errRes.json());
      expect(errText).not.toContain("fk constraint");
      expect(errText).not.toContain("acceptedCount");

      // Returned row count < submitted count -> integrity failure (500), NEVER 207 or partial claim
      mockRecordRecommendationEvents.mockResolvedValueOnce([
        {
          id: "evt-1",
          tmdb_id: 1,
          media_type: "movie",
          event_type: "click",
          created_at: "2026-12-13T12:00:00Z",
        },
        {
          id: "evt-2",
          tmdb_id: 2,
          media_type: "movie",
          event_type: "click",
          created_at: "2026-12-13T12:00:00Z",
        },
      ]);
      const smallerMismatchRes = await handleEventsPost(
        makeJsonPost({
          events: [
            { tmdbId: 1, mediaType: "movie", eventType: "click" },
            { tmdbId: 2, mediaType: "movie", eventType: "click" },
            { tmdbId: 3, mediaType: "movie", eventType: "click" },
          ],
        }),
        { now: () => FIXED_NOW_MS, rateLimiter: new SlidingWindowRateLimiter() },
      );
      expect(smallerMismatchRes.status).toBe(500);
      expect(smallerMismatchRes.status).not.toBe(207);
      const smallerJson = await smallerMismatchRes.json();
      expect(smallerJson).toMatchObject({
        error: { code: "INTERNAL_SERVER_ERROR" },
      });
      expect(JSON.stringify(smallerJson)).not.toContain("acceptedCount");

      // Returned row count > submitted count -> integrity failure (500)
      mockRecordRecommendationEvents.mockResolvedValueOnce([
        {
          id: "evt-1",
          tmdb_id: 1,
          media_type: "movie",
          event_type: "click",
          created_at: "2026-12-13T12:00:00Z",
        },
        {
          id: "evt-2",
          tmdb_id: 2,
          media_type: "movie",
          event_type: "click",
          created_at: "2026-12-13T12:00:00Z",
        },
      ]);
      const largerMismatchRes = await handleEventsPost(
        makeJsonPost({ tmdbId: 1, mediaType: "movie", eventType: "click" }),
        { now: () => FIXED_NOW_MS, rateLimiter: new SlidingWindowRateLimiter() },
      );
      expect(largerMismatchRes.status).toBe(500);
      expect(await largerMismatchRes.json()).toMatchObject({
        error: { code: "INTERNAL_SERVER_ERROR" },
      });
      spyErr.mockRestore();
    });
  });

  describe("ML Interaction Semantics Preservation", () => {
    it("preserves exact interaction weights, BPR boundaries, and watchlist/dismiss separation", () => {
      expect(DEFAULT_INTERACTION_WEIGHTS).toEqual({
        like: 1.5,
        dislike: -1.2,
        mark_seen: 0.0,
        watchlist_add: 0.35,
        watchlist_remove: 0.0,
        trailer_play: 0.0,
        click: 0.0,
        impression: 0.0,
        dismiss: -0.3,
      });

      expect(isBprPositiveEventType("like")).toBe(true);
      for (const nonPos of [
        "dislike",
        "mark_seen",
        "watchlist_add",
        "watchlist_remove",
        "trailer_play",
        "click",
        "impression",
        "dismiss",
      ] as const) {
        expect(isBprPositiveEventType(nonPos)).toBe(false);
      }

      const item = {
        tmdbId: 862,
        mediaType: "movie" as const,
        title: "Toy Story",
        overview: "Woody and Buzz.",
        genreIds: [16, 35],
        originalLanguage: "en",
      };

      const agg = aggregateInteractionSignals([
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "watchlist_add",
          timestamp: "2026-12-13T10:00:00Z",
          item,
        },
        {
          tmdbId: 862,
          mediaType: "movie",
          eventType: "watchlist_remove",
          timestamp: "2026-12-13T10:05:00Z",
        },
        {
          tmdbId: 100,
          mediaType: "movie",
          eventType: "mark_seen",
          timestamp: "2026-12-13T10:10:00Z",
          item: { ...item, tmdbId: 100 },
        },
        {
          tmdbId: 200,
          mediaType: "movie",
          eventType: "dismiss",
          timestamp: "2026-12-13T10:15:00Z",
        },
      ]);

      expect(agg.seenExclusionKeys.has("movie:100")).toBe(true);
      expect(agg.dismissedSuppressionKeys.has("movie:200")).toBe(true);

      const profile = buildUserContentProfile({
        interactionSignals: [
          {
            tmdbId: 862,
            mediaType: "movie",
            eventType: "watchlist_add",
            timestamp: "2026-12-13T10:00:00Z",
            item,
          },
          {
            tmdbId: 862,
            mediaType: "movie",
            eventType: "watchlist_remove",
            timestamp: "2026-12-13T10:05:00Z",
          },
          {
            tmdbId: 100,
            mediaType: "movie",
            eventType: "impression",
            timestamp: "2026-12-13T10:10:00Z",
          },
          {
            tmdbId: 100,
            mediaType: "movie",
            eventType: "click",
            timestamp: "2026-12-13T10:11:00Z",
          },
          {
            tmdbId: 100,
            mediaType: "movie",
            eventType: "trailer_play",
            timestamp: "2026-12-13T10:12:00Z",
          },
        ],
        vocabulary: null,
      });

      // Zero-weight telemetry and canceled watchlist never fabricate positive or negative preference vectors
      expect(profile.positiveInteractions).toHaveLength(0);
      expect(profile.negativeInteractionCount).toBe(0);
    });
  });

  describe("Task 11.11.24 (P0): modelVersionId foreign-key error mapping", () => {
    it("maps invalid modelVersionId FK errors to HTTP 400 without leaking database schema details", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});
      const unknownModelUuid = "11111111-1111-4111-8111-111111111111";

      mockRecordRecommendationEvents.mockRejectedValueOnce({
        code: "23503",
        message:
          'insert or update on table "recommendation_events" violates foreign key constraint "recommendation_events_model_version_id_fkey"',
        details: `Key (model_version_id)=(${unknownModelUuid}) is not present in table "model_versions".`,
      });

      const res = await handleEventsPost(
        makeJsonPost({
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
          modelVersionId: unknownModelUuid,
        }),
        { rateLimiter: new SlidingWindowRateLimiter(), now: () => FIXED_NOW_MS },
      );

      expect(res.status).toBe(400);
      const bodyText = await res.text();
      expect(bodyText).not.toContain("model_versions");
      expect(bodyText).not.toContain(
        "recommendation_events_model_version_id_fkey",
      );
      expect(bodyText).not.toContain(unknownModelUuid);
      expect(JSON.parse(bodyText)).toEqual({
        error: {
          code: "INVALID_MODEL_VERSION",
          message: "Referenced model version does not exist or is unavailable.",
        },
      });
      spyErr.mockRestore();
    });

    it("persists events with valid modelVersionId (201) and keeps unrelated DB errors at 500 without leaking raw details", async () => {
      const spyErr = vi.spyOn(console, "error").mockImplementation(() => {});
      const validModelUuid = "22222222-2222-4222-8222-222222222222";

      const okRes = await handleEventsPost(
        makeJsonPost({
          tmdbId: 862,
          mediaType: "movie",
          eventType: "impression",
          modelVersionId: validModelUuid,
        }),
        { rateLimiter: new SlidingWindowRateLimiter(), now: () => FIXED_NOW_MS },
      );
      expect(okRes.status).toBe(201);
      expect(mockRecordRecommendationEvents).toHaveBeenCalledWith(
        rlsClientSentinel,
        expect.arrayContaining([
          expect.objectContaining({
            model_version_id: validModelUuid,
          }),
        ]),
      );

      mockRecordRecommendationEvents.mockRejectedValueOnce(
        new Error(
          'Failed to record recommendation events: connection refused to host "internal-db.local"',
        ),
      );

      const errRes = await handleEventsPost(
        makeJsonPost({
          tmdbId: 862,
          mediaType: "movie",
          eventType: "click",
        }),
        { rateLimiter: new SlidingWindowRateLimiter(), now: () => FIXED_NOW_MS },
      );

      expect(errRes.status).toBe(500);
      const errText = await errRes.text();
      expect(errText).not.toContain("internal-db.local");
      expect(errText).not.toContain("connection refused");
      expect(JSON.parse(errText)).toEqual({
        error: {
          code: "INTERNAL_SERVER_ERROR",
          message: "An unexpected server error occurred.",
        },
      });
      spyErr.mockRestore();
    });
  });
});
