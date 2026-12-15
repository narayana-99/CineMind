import { z } from "zod";
import { ApiBadRequestError } from "@/lib/api/body-reader";
import { supportedRegionSchema } from "@/lib/api/recommendations-contract";

export const TMDB_MAX_INT32_ID = 2_147_483_647;
export const TMDB_LANGUAGE_PATTERN = /^[a-z]{2}(?:-[A-Z]{2})?$/;

export const tmdbPositiveIntIdSchema = z
  .number()
  .int()
  .positive()
  .max(TMDB_MAX_INT32_ID);

export const tmdbPositiveIntFromQuerySchema = z
  .string()
  .trim()
  .regex(/^\d+$/, "Expected a positive integer.")
  .transform((value) => Number(value))
  .refine(
    (num) => Number.isSafeInteger(num) && num >= 1 && num <= TMDB_MAX_INT32_ID,
    {
      message: "Expected a positive TMDB integer identifier.",
    },
  );

export const tmdbLanguageSchema = z
  .string()
  .trim()
  .regex(
    TMDB_LANGUAGE_PATTERN,
    'Invalid language code: expected ISO 639-1 or BCP-47 tag such as "en" or "en-US".',
  );

export const tmdbRegionSchema = z
  .string()
  .trim()
  .transform((value) => value.toUpperCase())
  .pipe(supportedRegionSchema);

/**
 * Extracts URL query parameters into a record while rejecting duplicate keys
 * (preventing HTTP parameter pollution), then parses through a strict Zod schema.
 */
export function parseStrictUrlQueryParams<TSchema extends z.ZodTypeAny>(
  url: URL,
  schema: TSchema,
): z.output<TSchema> {
  const rawEntries: Record<string, string> = {};

  for (const [key, value] of url.searchParams.entries()) {
    if (Object.hasOwn(rawEntries, key)) {
      throw new ApiBadRequestError(
        `Duplicate query parameter "${key}" is not allowed.`,
      );
    }
    rawEntries[key] = value;
  }

  return schema.parse(rawEntries);
}
