import { z } from "zod";
import {
  hybridScoringModeSchema,
  interactionEventTypeSchema,
  mediaTypeSchema,
} from "@/lib/api/recommendations-contract";

export const MAX_RECOMMENDATION_EVENTS_BATCH = 100;
export const MAX_EVENT_PAST_AGE_MS = 365 * 24 * 60 * 60 * 1_000; // 365 days
export const MAX_EVENT_FUTURE_SKEW_MS = 5 * 60 * 1_000; // 5 minutes

const positiveTmdbIdSchema = z.number().int().positive().max(2_147_483_647);

// Strictly constrain JSONB context_filters to known DiscoveryFilters fields only.
export const strictEventContextFiltersSchema = z
  .object({
    mediaType: z.enum(["all", "movie", "tv"]).optional(),
    genreIds: z.array(positiveTmdbIdSchema).max(30).optional(),
    genreMode: z.enum(["and", "or"]).optional(),
    language: z
      .enum(["all", "en", "hi", "te", "ta", "ko", "ja", "es", "fr", "de"])
      .optional(),
    yearFrom: z.number().int().min(1880).max(2100).nullable().optional(),
    yearTo: z.number().int().min(1880).max(2100).nullable().optional(),
    minRating: z.number().finite().min(0).max(10).nullable().optional(),
    providerId: positiveTmdbIdSchema.nullable().optional(),
    region: z
      .enum(["IN", "US", "GB", "CA", "AU", "JP", "KR"])
      .optional(),
  })
  .strict()
  .refine(
    (f) =>
      f.yearFrom === undefined ||
      f.yearFrom === null ||
      f.yearTo === undefined ||
      f.yearTo === null ||
      f.yearFrom <= f.yearTo,
    {
      message: "contextFilters.yearFrom must be <= yearTo.",
      path: ["yearFrom"],
    },
  );

export function isTimestampWithinAllowedWindow(
  timestampIso: string,
  nowMs: number = Date.now(),
): boolean {
  const parsedMs = Date.parse(timestampIso);
  if (!Number.isFinite(parsedMs)) {
    return false;
  }
  if (parsedMs < nowMs - MAX_EVENT_PAST_AGE_MS) {
    return false;
  }
  if (parsedMs > nowMs + MAX_EVENT_FUTURE_SKEW_MS) {
    return false;
  }
  return true;
}

export function createRecommendationEventItemSchema(
  now: () => number = () => Date.now(),
) {
  return z
    .object({
      tmdbId: positiveTmdbIdSchema,
      mediaType: mediaTypeSchema,
      eventType: interactionEventTypeSchema,
      modelVersionId: z.string().uuid().nullable().optional(),
      rankPosition: z.number().int().min(1).max(1000).nullable().optional(),
      contentSimilarityScore: z
        .number()
        .finite()
        .min(-1)
        .max(1)
        .nullable()
        .optional(),
      collaborativeScore: z
        .number()
        .finite()
        .min(0)
        .max(1)
        .nullable()
        .optional(),
      qualityScore: z.number().finite().min(0).max(1).nullable().optional(),
      hybridScore: z.number().finite().min(0).max(2).nullable().optional(),
      matchPercentage: z
        .number()
        .int()
        .min(0)
        .max(100)
        .nullable()
        .optional(),
      scoringMode: hybridScoringModeSchema.optional(),
      contextFilters: strictEventContextFiltersSchema.optional(),
      createdAt: z
        .string()
        .trim()
        .min(1)
        .max(64)
        .refine((val) => isTimestampWithinAllowedWindow(val, now()), {
          message:
            "Event createdAt timestamp must be valid and within the allowed past/future window.",
        })
        .optional(),
    })
    .strict();
}

export function createEventsApiRequestSchema(
  now: () => number = () => Date.now(),
) {
  const itemSchema = createRecommendationEventItemSchema(now);
  const batchSchema = z
    .object({
      events: z
        .array(itemSchema)
        .min(1, "events batch must contain at least 1 event.")
        .max(
          MAX_RECOMMENDATION_EVENTS_BATCH,
          `events batch cannot exceed ${MAX_RECOMMENDATION_EVENTS_BATCH} events.`,
        ),
    })
    .strict();

  return z.union([itemSchema, batchSchema]);
}

export type RecommendationEventInputItem = z.infer<
  ReturnType<typeof createRecommendationEventItemSchema>
>;

export function parseEventsApiRequest(
  rawBody: unknown,
  now: () => number = () => Date.now(),
): readonly RecommendationEventInputItem[] {
  const schema = createEventsApiRequestSchema(now);
  const parsed = schema.parse(rawBody);
  return "events" in parsed ? parsed.events : [parsed];
}

export const persistedEventSummarySchema = z
  .object({
    id: z.string().min(1).max(128),
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
    eventType: interactionEventTypeSchema,
    createdAt: z.string().min(1),
  })
  .strict();

export const eventsApiResponseSchema = z
  .object({
    acceptedCount: z.number().int().min(1),
    atomicBatch: z.literal(true),
    idempotencyGuarantee: z.literal("at_least_once_append_only"),
    events: z.array(persistedEventSummarySchema).min(1),
  })
  .strict();

export type EventsApiResponse = z.infer<typeof eventsApiResponseSchema>;
