import type {
  CanonicalGenreGroup,
  CanonicalGenreMapping,
  DiscoveryMediaFilter,
  GenreMatchMode,
  GenreOption,
  GenreSourceType,
  GenreSubVector,
  MediaType,
  TmdbGenreRaw,
} from "@/types/media";

/**
 * Approved dual-resolution weights for ML genre feature encoding:
 * - 70% exact TMDB genre identity dimensions (preserves Sci-Fi vs. Fantasy, Action vs. Adventure)
 * - 30% canonical cross-media bridge dimensions (connects Movie <-> TV compound genres)
 */
export const EXACT_GENRE_DIMENSION_WEIGHT = 0.7;
export const CANONICAL_GENRE_DIMENSION_WEIGHT = 0.3;

export interface KnownGenreDefinition {
  readonly id: number;
  readonly defaultName: string;
  readonly sourceType: GenreSourceType;
  readonly canonicalGroup: CanonicalGenreGroup;
  readonly movieIds: readonly number[];
  readonly tvIds: readonly number[];
  readonly rationale: string;
}

/**
 * Complete catalog of official TMDB Movie & TV genre identities.
 * Preserves every distinct raw ID and documents every cross-media canonical link.
 */
export const KNOWN_TMDB_GENRES: readonly KnownGenreDefinition[] = [
  // Cross-media compound bridge 1: Action / Adventure <-> Action & Adventure
  {
    id: 28,
    defaultName: "Action",
    sourceType: "movie",
    canonicalGroup: "action_adventure",
    movieIds: [28],
    tvIds: [10759],
    rationale: "TMDB TV combines Movie Action (28) and Adventure (12) into 10759.",
  },
  {
    id: 12,
    defaultName: "Adventure",
    sourceType: "movie",
    canonicalGroup: "action_adventure",
    movieIds: [12],
    tvIds: [10759],
    rationale: "TMDB TV combines Movie Action (28) and Adventure (12) into 10759.",
  },
  {
    id: 10759,
    defaultName: "Action & Adventure",
    sourceType: "tv",
    canonicalGroup: "action_adventure",
    movieIds: [28, 12],
    tvIds: [10759],
    rationale: "TV compound genre 10759 bridges to Movie Action (28) and Adventure (12).",
  },

  // Cross-media compound bridge 2: Science Fiction / Fantasy <-> Sci-Fi & Fantasy
  {
    id: 878,
    defaultName: "Science Fiction",
    sourceType: "movie",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [878],
    tvIds: [10765],
    rationale: "TMDB TV combines Movie Science Fiction (878) and Fantasy (14) into 10765.",
  },
  {
    id: 14,
    defaultName: "Fantasy",
    sourceType: "movie",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [14],
    tvIds: [10765],
    rationale: "TMDB TV combines Movie Science Fiction (878) and Fantasy (14) into 10765.",
  },
  {
    id: 10765,
    defaultName: "Sci-Fi & Fantasy",
    sourceType: "tv",
    canonicalGroup: "sci_fi_fantasy",
    movieIds: [878, 14],
    tvIds: [10765],
    rationale: "TV compound genre 10765 bridges to Movie Science Fiction (878) and Fantasy (14).",
  },

  // Cross-media compound bridge 3: War <-> War & Politics
  {
    id: 10752,
    defaultName: "War",
    sourceType: "movie",
    canonicalGroup: "war_politics",
    movieIds: [10752],
    tvIds: [10768],
    rationale: "TMDB TV combines War and Politics into 10768.",
  },
  {
    id: 10768,
    defaultName: "War & Politics",
    sourceType: "tv",
    canonicalGroup: "war_politics",
    movieIds: [10752],
    tvIds: [10768],
    rationale: "TV compound genre 10768 bridges to Movie War (10752).",
  },

  // Shared exact Movie & TV genres (identical TMDB IDs)
  {
    id: 16,
    defaultName: "Animation",
    sourceType: "shared",
    canonicalGroup: "animation",
    movieIds: [16],
    tvIds: [16],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 35,
    defaultName: "Comedy",
    sourceType: "shared",
    canonicalGroup: "comedy",
    movieIds: [35],
    tvIds: [35],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 80,
    defaultName: "Crime",
    sourceType: "shared",
    canonicalGroup: "crime",
    movieIds: [80],
    tvIds: [80],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 99,
    defaultName: "Documentary",
    sourceType: "shared",
    canonicalGroup: "documentary",
    movieIds: [99],
    tvIds: [99],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 18,
    defaultName: "Drama",
    sourceType: "shared",
    canonicalGroup: "drama",
    movieIds: [18],
    tvIds: [18],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 10751,
    defaultName: "Family",
    sourceType: "shared",
    canonicalGroup: "family",
    movieIds: [10751],
    tvIds: [10751],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 9648,
    defaultName: "Mystery",
    sourceType: "shared",
    canonicalGroup: "mystery",
    movieIds: [9648],
    tvIds: [9648],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },
  {
    id: 37,
    defaultName: "Western",
    sourceType: "shared",
    canonicalGroup: "western",
    movieIds: [37],
    tvIds: [37],
    rationale: "Shared TMDB genre ID across Movie and TV.",
  },

  // Format-specific Movie genres (no fabricated TV equivalent)
  {
    id: 36,
    defaultName: "History",
    sourceType: "movie",
    canonicalGroup: "history",
    movieIds: [36],
    tvIds: [],
    rationale: "Movie-only TMDB genre; preserved without inventing a TV mapping.",
  },
  {
    id: 27,
    defaultName: "Horror",
    sourceType: "movie",
    canonicalGroup: "horror",
    movieIds: [27],
    tvIds: [],
    rationale: "Movie-only TMDB genre; preserved distinct from Mystery/Thriller.",
  },
  {
    id: 10402,
    defaultName: "Music",
    sourceType: "movie",
    canonicalGroup: "music",
    movieIds: [10402],
    tvIds: [],
    rationale: "Movie-only TMDB genre.",
  },
  {
    id: 10749,
    defaultName: "Romance",
    sourceType: "movie",
    canonicalGroup: "romance",
    movieIds: [10749],
    tvIds: [],
    rationale: "Movie-only TMDB genre.",
  },
  {
    id: 53,
    defaultName: "Thriller",
    sourceType: "movie",
    canonicalGroup: "thriller",
    movieIds: [53],
    tvIds: [],
    rationale: "Movie-only TMDB genre; preserved distinct from Crime/Mystery.",
  },
  {
    id: 10770,
    defaultName: "TV Movie",
    sourceType: "movie",
    canonicalGroup: "tv_movie",
    movieIds: [10770],
    tvIds: [],
    rationale: "Movie-only TMDB format genre.",
  },

  // Format-specific TV genres (no fabricated Movie equivalent)
  {
    id: 10762,
    defaultName: "Kids",
    sourceType: "tv",
    canonicalGroup: "kids",
    movieIds: [],
    tvIds: [10762],
    rationale: "TV-only TMDB genre; kept distinct from Family (10751).",
  },
  {
    id: 10763,
    defaultName: "News",
    sourceType: "tv",
    canonicalGroup: "news",
    movieIds: [],
    tvIds: [10763],
    rationale: "TV-only TMDB genre.",
  },
  {
    id: 10764,
    defaultName: "Reality",
    sourceType: "tv",
    canonicalGroup: "reality",
    movieIds: [],
    tvIds: [10764],
    rationale: "TV-only TMDB genre.",
  },
  {
    id: 10766,
    defaultName: "Soap",
    sourceType: "tv",
    canonicalGroup: "soap",
    movieIds: [],
    tvIds: [10766],
    rationale: "TV-only TMDB genre.",
  },
  {
    id: 10767,
    defaultName: "Talk",
    sourceType: "tv",
    canonicalGroup: "talk",
    movieIds: [],
    tvIds: [10767],
    rationale: "TV-only TMDB genre.",
  },
];

const GENRE_BY_ID = new Map<number, KnownGenreDefinition>(
  KNOWN_TMDB_GENRES.map((entry) => [entry.id, entry]),
);

export const CANONICAL_GENRE_MAPPINGS: Readonly<
  Record<CanonicalGenreGroup, CanonicalGenreMapping>
> = {
  action_adventure: {
    canonicalGroup: "action_adventure",
    label: "Action & Adventure",
    movieIds: [28, 12],
    tvIds: [10759],
  },
  sci_fi_fantasy: {
    canonicalGroup: "sci_fi_fantasy",
    label: "Sci-Fi & Fantasy",
    movieIds: [878, 14],
    tvIds: [10765],
  },
  war_politics: {
    canonicalGroup: "war_politics",
    label: "War & Politics",
    movieIds: [10752],
    tvIds: [10768],
  },
  animation: {
    canonicalGroup: "animation",
    label: "Animation",
    movieIds: [16],
    tvIds: [16],
  },
  comedy: {
    canonicalGroup: "comedy",
    label: "Comedy",
    movieIds: [35],
    tvIds: [35],
  },
  crime: {
    canonicalGroup: "crime",
    label: "Crime",
    movieIds: [80],
    tvIds: [80],
  },
  documentary: {
    canonicalGroup: "documentary",
    label: "Documentary",
    movieIds: [99],
    tvIds: [99],
  },
  drama: {
    canonicalGroup: "drama",
    label: "Drama",
    movieIds: [18],
    tvIds: [18],
  },
  family: {
    canonicalGroup: "family",
    label: "Family",
    movieIds: [10751],
    tvIds: [10751],
  },
  horror: {
    canonicalGroup: "horror",
    label: "Horror",
    movieIds: [27],
    tvIds: [],
  },
  kids: {
    canonicalGroup: "kids",
    label: "Kids",
    movieIds: [],
    tvIds: [10762],
  },
  music: {
    canonicalGroup: "music",
    label: "Music",
    movieIds: [10402],
    tvIds: [],
  },
  mystery: {
    canonicalGroup: "mystery",
    label: "Mystery",
    movieIds: [9648],
    tvIds: [9648],
  },
  news: {
    canonicalGroup: "news",
    label: "News",
    movieIds: [],
    tvIds: [10763],
  },
  reality: {
    canonicalGroup: "reality",
    label: "Reality",
    movieIds: [],
    tvIds: [10764],
  },
  romance: {
    canonicalGroup: "romance",
    label: "Romance",
    movieIds: [10749],
    tvIds: [],
  },
  soap: {
    canonicalGroup: "soap",
    label: "Soap",
    movieIds: [],
    tvIds: [10766],
  },
  talk: {
    canonicalGroup: "talk",
    label: "Talk",
    movieIds: [],
    tvIds: [10767],
  },
  thriller: {
    canonicalGroup: "thriller",
    label: "Thriller",
    movieIds: [53],
    tvIds: [],
  },
  western: {
    canonicalGroup: "western",
    label: "Western",
    movieIds: [37],
    tvIds: [37],
  },
  history: {
    canonicalGroup: "history",
    label: "History",
    movieIds: [36],
    tvIds: [],
  },
  tv_movie: {
    canonicalGroup: "tv_movie",
    label: "TV Movie",
    movieIds: [10770],
    tvIds: [],
  },
};

export interface ResolvedEndpointGenres {
  readonly targetMediaType: MediaType;
  readonly mode: GenreMatchMode;
  readonly exactIds: readonly number[];
  readonly mappedIds: readonly number[];
  readonly canonicalGroups: readonly CanonicalGenreGroup[];
  readonly unknownIds: readonly number[];
  readonly queryValue: string | undefined;
}

export interface ResolvedMediaTypeGenres {
  readonly movie: ResolvedEndpointGenres | null;
  readonly tv: ResolvedEndpointGenres | null;
}

export class GenreMappingValidationError extends Error {
  public readonly code = "TMDB_INVALID_GENRE_INPUT";

  public constructor(message: string) {
    super(message);
    this.name = "GenreMappingValidationError";
  }
}

// ------------------------------------------------------------------------------
// Pure Lookup & Normalization Functions
// ------------------------------------------------------------------------------

export function getCanonicalGroupForGenreId(
  id: number,
): CanonicalGenreGroup | null {
  if (!Number.isInteger(id) || id <= 0) {
    return null;
  }
  return GENRE_BY_ID.get(id)?.canonicalGroup ?? null;
}

export function getGenreLabelById(
  id: number,
  catalogGenres?: readonly GenreOption[],
): string | null {
  if (!Number.isInteger(id) || id <= 0) {
    return null;
  }

  if (catalogGenres) {
    const customMatch = catalogGenres.find((genre) => genre.id === id);
    if (customMatch) {
      return customMatch.name;
    }
  }

  return GENRE_BY_ID.get(id)?.defaultName ?? null;
}

export function buildGenreOptionFromRaw(
  raw: TmdbGenreRaw,
  sourceType: GenreSourceType,
): GenreOption {
  const known = GENRE_BY_ID.get(raw.id);

  if (known) {
    return {
      id: raw.id,
      name: raw.name.trim() || known.defaultName,
      sourceType,
      canonicalGroup: known.canonicalGroup,
      movieIds: known.movieIds,
      tvIds: known.tvIds,
    };
  }

  // Fallback for unexpected future TMDB genre IDs without discarding original identity
  return {
    id: raw.id,
    name: raw.name.trim(),
    sourceType,
    canonicalGroup: "drama",
    movieIds: sourceType === "tv" ? [] : [raw.id],
    tvIds: sourceType === "movie" ? [] : [raw.id],
  };
}

export function mergeMovieAndTvGenres(
  movieGenres: readonly TmdbGenreRaw[],
  tvGenres: readonly TmdbGenreRaw[],
): readonly GenreOption[] {
  const merged = new Map<number, GenreOption>();

  for (const movieRaw of movieGenres) {
    merged.set(movieRaw.id, buildGenreOptionFromRaw(movieRaw, "movie"));
  }

  for (const tvRaw of tvGenres) {
    const existing = merged.get(tvRaw.id);
    if (existing) {
      const known = GENRE_BY_ID.get(tvRaw.id);
      merged.set(tvRaw.id, {
        id: tvRaw.id,
        name: existing.name || tvRaw.name.trim(),
        sourceType: "shared",
        canonicalGroup: existing.canonicalGroup,
        movieIds: known?.movieIds ?? [tvRaw.id],
        tvIds: known?.tvIds ?? [tvRaw.id],
      });
    } else {
      merged.set(tvRaw.id, buildGenreOptionFromRaw(tvRaw, "tv"));
    }
  }

  return Array.from(merged.values()).sort((a, b) => {
    const byName = a.name.localeCompare(b.name);
    return byName !== 0 ? byName : a.id - b.id;
  });
}

/**
 * Resolves user-selected TMDB genre IDs for a target TMDB endpoint (`/discover/movie`
 * or `/discover/tv`) while preserving original exact matches and bridging
 * documented cross-media compound genres (`878`/`14` <-> `10765`, `28`/`12` <-> `10759`, `10752` <-> `10768`).
 */
export function resolveGenreIdsForEndpoint(
  selectedIds: readonly number[],
  targetMediaType: MediaType,
  mode: GenreMatchMode,
): ResolvedEndpointGenres {
  if (targetMediaType !== "movie" && targetMediaType !== "tv") {
    throw new GenreMappingValidationError(
      `Invalid targetMediaType "${String(targetMediaType)}": expected "movie" or "tv".`,
    );
  }

  if (mode !== "and" && mode !== "or") {
    throw new GenreMappingValidationError(
      `Invalid genre match mode "${String(mode)}": expected "and" or "or".`,
    );
  }

  const exactSet = new Set<number>();
  const mappedSet = new Set<number>();
  const canonicalSet = new Set<CanonicalGenreGroup>();
  const unknownSet = new Set<number>();

  for (const id of selectedIds) {
    if (!Number.isInteger(id) || id <= 0) {
      throw new GenreMappingValidationError(
        `Invalid genre ID "${id}": expected a positive integer.`,
      );
    }

    const known = GENRE_BY_ID.get(id);
    if (!known) {
      unknownSet.add(id);
      continue;
    }

    canonicalSet.add(known.canonicalGroup);

    const targetIds =
      targetMediaType === "movie" ? known.movieIds : known.tvIds;
    const isNativeToTarget =
      known.sourceType === "shared" || known.sourceType === targetMediaType;

    if (isNativeToTarget) {
      exactSet.add(id);
    }

    for (const mappedId of targetIds) {
      mappedSet.add(mappedId);
    }
  }

  const exactIds = Array.from(exactSet);
  const mappedIds = Array.from(mappedSet);
  const isSingleCompoundCrossMediaExpansion =
    selectedIds.length === 1 && exactIds.length === 0 && mappedIds.length > 1;
  const separator =
    isSingleCompoundCrossMediaExpansion || mode === "or" ? "|" : ",";

  const queryValue =
    mappedIds.length > 0 ? mappedIds.join(separator) : undefined;

  return {
    targetMediaType,
    mode,
    exactIds,
    mappedIds,
    canonicalGroups: Array.from(canonicalSet),
    unknownIds: Array.from(unknownSet),
    queryValue,
  };
}

export function resolveGenresForMediaType(
  selectedIds: readonly number[],
  mediaType: DiscoveryMediaFilter,
  mode: GenreMatchMode,
): ResolvedMediaTypeGenres {
  if (mediaType !== "all" && mediaType !== "movie" && mediaType !== "tv") {
    throw new GenreMappingValidationError(
      `Invalid mediaType "${String(mediaType)}": expected "all", "movie", or "tv".`,
    );
  }

  return {
    movie:
      mediaType === "all" || mediaType === "movie"
        ? resolveGenreIdsForEndpoint(selectedIds, "movie", mode)
        : null,
    tv:
      mediaType === "all" || mediaType === "tv"
        ? resolveGenreIdsForEndpoint(selectedIds, "tv", mode)
        : null,
  };
}

// ------------------------------------------------------------------------------
// Dual-Resolution ML Genre Sub-Vector Builder (70% Exact / 30% Canonical)
// ------------------------------------------------------------------------------

function normalizeAndScaleVector(
  rawCounts: Readonly<Record<string, number>>,
  weight: number,
): Record<string, number> {
  const entries = Object.entries(rawCounts);
  if (entries.length === 0) {
    return {};
  }

  let sumSquares = 0;
  for (const [, value] of entries) {
    sumSquares += value * value;
  }

  const norm = Math.sqrt(sumSquares);
  if (norm <= 1e-12) {
    return {};
  }

  const scaled: Record<string, number> = {};
  for (const [key, value] of entries) {
    scaled[key] = (value / norm) * weight;
  }
  return scaled;
}

/**
 * Encodes a title's genre IDs into separate exact (`0.70`) and canonical (`0.30`)
 * sub-vectors plus their combined representation for Phase 3.3 hybrid ML scoring.
 */
export function encodeGenreSubVector(
  genreIds: readonly number[],
): GenreSubVector {
  const rawExact: Record<string, number> = {};
  const rawCanonical: Record<string, number> = {};

  for (const id of genreIds) {
    if (!Number.isInteger(id) || id <= 0) {
      continue;
    }

    rawExact[`genre:${id}`] = 1;

    const canonical = getCanonicalGroupForGenreId(id);
    if (canonical) {
      rawCanonical[`canon:${canonical}`] = 1;
    }
  }

  const exactDimensions = normalizeAndScaleVector(
    rawExact,
    EXACT_GENRE_DIMENSION_WEIGHT,
  );
  const canonicalDimensions = normalizeAndScaleVector(
    rawCanonical,
    CANONICAL_GENRE_DIMENSION_WEIGHT,
  );

  const combined: Record<string, number> = {
    ...exactDimensions,
    ...canonicalDimensions,
  };

  return {
    exactDimensions,
    canonicalDimensions,
    combined,
  };
}
