const ISO_DATE_PATTERN = /^(\d{4})-(\d{2})-(\d{2})$/;

/**
 * Returns `true` only when `releaseDate` is a valid ISO `YYYY-MM-DD` date
 * strictly in the future relative to `referenceDate` (default: today UTC).
 * Unknown, null, empty, or malformed release dates return `false`.
 */
export function isUnreleasedTitle(
  releaseDate: string | null | undefined,
  referenceDate: Date = new Date(),
): boolean {
  if (!releaseDate) {
    return false;
  }
  const trimmed = releaseDate.trim();
  const match = ISO_DATE_PATTERN.exec(trimmed);
  if (!match) {
    return false;
  }

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const parsed = new Date(Date.UTC(year, month - 1, day));
  if (
    parsed.getUTCFullYear() !== year ||
    parsed.getUTCMonth() !== month - 1 ||
    parsed.getUTCDate() !== day
  ) {
    return false;
  }

  const todayUtc = referenceDate.toISOString().slice(0, 10);
  return trimmed > todayUtc;
}
