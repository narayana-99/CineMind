import { z } from "zod";
import {
  libraryProfileResponseSchema,
  profilePatchRequestSchema,
  seenUpsertRequestSchema,
  userPreferencesResponseSchema,
  watchlistUpsertRequestSchema,
} from "@/lib/api/library-contract";
import { mediaTypeSchema } from "@/lib/api/recommendations-contract";

export const MAX_SYNC_SEEN_ITEMS = 100;
export const MAX_SYNC_WATCHLIST_ITEMS = 100;
export const MAX_SYNC_PAYLOAD_BYTES = 128 * 1024; // 128 KiB request size ceiling

const positiveTmdbIdSchema = z.number().int().positive().max(2_147_483_647);

export const syncProfilePayloadSchema = profilePatchRequestSchema;
export type SyncProfilePayload = z.infer<typeof syncProfilePayloadSchema>;

export const syncFailedEntrySchema = z
  .object({
    tmdbId: positiveTmdbIdSchema,
    mediaType: mediaTypeSchema,
  })
  .strict();

export type SyncFailedEntry = z.infer<typeof syncFailedEntrySchema>;

export const syncCategoryErrorSchema = z
  .object({
    code: z.string().min(1),
    message: z.string().min(1),
  })
  .strict();

export const librarySyncRequestSchema = z
  .object({
    batchId: z.string().trim().min(1).max(64).optional(),
    profile: syncProfilePayloadSchema.optional(),
    seen: z.array(seenUpsertRequestSchema).max(MAX_SYNC_SEEN_ITEMS).optional(),
    watchlist: z
      .array(watchlistUpsertRequestSchema)
      .max(MAX_SYNC_WATCHLIST_ITEMS)
      .optional(),
  })
  .strict()
  .superRefine((value, ctx) => {
    const hasProfile = value.profile !== undefined;
    const hasSeen = (value.seen?.length ?? 0) > 0;
    const hasWatchlist = (value.watchlist?.length ?? 0) > 0;

    if (!hasProfile && !hasSeen && !hasWatchlist) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message:
          "Sync payload must include profile preferences or at least one seen or watchlist entry.",
        path: [],
      });
    }

    if (value.seen) {
      const seenKeys = new Set<string>();
      for (let i = 0; i < value.seen.length; i += 1) {
        const entry = value.seen[i];
        if (!entry) {
          continue;
        }
        const key = `${entry.mediaType}:${entry.tmdbId}`;
        if (seenKeys.has(key)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `Duplicate seen entry "${key}" within a single sync batch.`,
            path: ["seen", i],
          });
        } else {
          seenKeys.add(key);
        }
      }
    }

    if (value.watchlist) {
      const watchlistKeys = new Set<string>();
      for (let i = 0; i < value.watchlist.length; i += 1) {
        const entry = value.watchlist[i];
        if (!entry) {
          continue;
        }
        const key = `${entry.mediaType}:${entry.tmdbId}`;
        if (watchlistKeys.has(key)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            message: `Duplicate watchlist entry "${key}" within a single sync batch.`,
            path: ["watchlist", i],
          });
        } else {
          watchlistKeys.add(key);
        }
      }
    }
  });

export type LibrarySyncRequest = z.infer<typeof librarySyncRequestSchema>;

export const profileSyncOutcomeSchema = z
  .object({
    status: z.enum(["synced", "failed", "skipped"]),
    attempted: z.boolean(),
    updated: z.boolean(),
    username: libraryProfileResponseSchema.shape.username.optional(),
    preferences: userPreferencesResponseSchema.optional(),
    error: syncCategoryErrorSchema.optional(),
  })
  .strict();

export type ProfileSyncOutcome = z.infer<typeof profileSyncOutcomeSchema>;

export const collectionSyncOutcomeSchema = z
  .object({
    status: z.enum(["synced", "failed", "skipped"]),
    submittedCount: z.number().int().min(0),
    insertedCount: z.number().int().min(0),
    updatedCount: z.number().int().min(0),
    preservedCloudCount: z.number().int().min(0),
    failedEntries: z.array(syncFailedEntrySchema),
    error: syncCategoryErrorSchema.optional(),
  })
  .strict();

export type CollectionSyncOutcome = z.infer<typeof collectionSyncOutcomeSchema>;

export const librarySyncResponseSchema = z
  .object({
    batchId: z.string().min(1).nullable(),
    overallStatus: z.enum(["synced", "partial"]),
    profile: profileSyncOutcomeSchema,
    seen: collectionSyncOutcomeSchema,
    watchlist: collectionSyncOutcomeSchema,
  })
  .strict();

export type LibrarySyncResponse = z.infer<typeof librarySyncResponseSchema>;
