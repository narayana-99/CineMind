import type {
  MediaCastMember,
  MediaCrewMember,
  MediaDetails,
  MediaItem,
  MediaType,
  MediaVideo,
  OttProvider,
  ProviderCategory,
  RegionalWatchProviders,
  SearchResultItem,
  SupportedRegion,
  TmdbDetailsRaw,
  TmdbMovieRaw,
  TmdbMultiSearchRaw,
  TmdbPaginatedResponse,
  TmdbTvRaw,
  TmdbWatchProviderRaw,
  TmdbWatchProviderRegionRaw,
  TrailerInfo,
} from "@/types/media";

const YOUTUBE_KEY_PATTERN = /^[a-zA-Z0-9_-]{6,20}$/;

// ------------------------------------------------------------------------------
// Primitive & Key Helpers
// ------------------------------------------------------------------------------

export function parseReleaseYear(
  dateStr: string | undefined | null,
): number | null {
  if (!dateStr || dateStr.trim().length < 4) {
    return null;
  }
  const year = Number(dateStr.trim().slice(0, 4));
  if (!Number.isInteger(year) || year < 1800 || year > 2100) {
    return null;
  }
  return year;
}

export function isValidYouTubeKey(key: string): boolean {
  return YOUTUBE_KEY_PATTERN.test(key);
}

function safeFiniteNumber(
  value: number | undefined | null,
  fallback = 0,
): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function safeOptionalFiniteNumber(
  value: number | undefined | null,
): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function extractGenreIds(
  genreIds?: readonly number[],
  genres?: readonly { readonly id: number }[],
): readonly number[] {
  if (genreIds && genreIds.length > 0) {
    return genreIds;
  }
  if (genres && genres.length > 0) {
    return genres.map((genre) => genre.id);
  }
  return [];
}

// ------------------------------------------------------------------------------
// Media List & Search Normalizers
// ------------------------------------------------------------------------------

export function normalizeMovieItem(raw: TmdbMovieRaw): MediaItem {
  const releaseDate =
    raw.release_date && raw.release_date.trim().length > 0
      ? raw.release_date.trim()
      : null;

  const title = raw.title?.trim() || raw.original_title?.trim() || "";
  const originalTitle =
    raw.original_title?.trim() || raw.title?.trim() || title;

  return {
    tmdbId: raw.id,
    mediaType: "movie",
    title,
    originalTitle,
    overview: raw.overview ?? "",
    posterPath: raw.poster_path ?? null,
    backdropPath: raw.backdrop_path ?? null,
    releaseDate,
    releaseYear: parseReleaseYear(releaseDate),
    genreIds: extractGenreIds(raw.genre_ids, raw.genres),
    originalLanguage: raw.original_language?.trim() ?? "",
    voteAverage: safeFiniteNumber(raw.vote_average),
    voteCount: Math.max(0, Math.floor(safeFiniteNumber(raw.vote_count))),
    popularity: Math.max(0, safeFiniteNumber(raw.popularity)),
  };
}

export function normalizeTvItem(raw: TmdbTvRaw): MediaItem {
  const releaseDate =
    raw.first_air_date && raw.first_air_date.trim().length > 0
      ? raw.first_air_date.trim()
      : null;

  const title = raw.name?.trim() || raw.original_name?.trim() || "";
  const originalTitle =
    raw.original_name?.trim() || raw.name?.trim() || title;

  return {
    tmdbId: raw.id,
    mediaType: "tv",
    title,
    originalTitle,
    overview: raw.overview ?? "",
    posterPath: raw.poster_path ?? null,
    backdropPath: raw.backdrop_path ?? null,
    releaseDate,
    releaseYear: parseReleaseYear(releaseDate),
    genreIds: extractGenreIds(raw.genre_ids, raw.genres),
    originalLanguage: raw.original_language?.trim() ?? "",
    voteAverage: safeFiniteNumber(raw.vote_average),
    voteCount: Math.max(0, Math.floor(safeFiniteNumber(raw.vote_count))),
    popularity: Math.max(0, safeFiniteNumber(raw.popularity)),
  };
}

export function normalizeMultiSearchItem(
  raw: TmdbMultiSearchRaw,
): SearchResultItem | null {
  if (raw.media_type === "movie") {
    const releaseDate = raw.release_date?.trim() || null;
    const overview = raw.overview?.trim();
    return {
      id: raw.id,
      resultType: "movie",
      title: raw.title?.trim() || raw.name?.trim() || "",
      subtitle: overview && overview.length > 0 ? overview : null,
      posterOrProfilePath: raw.poster_path ?? null,
      releaseYear: parseReleaseYear(releaseDate),
      voteAverage: safeOptionalFiniteNumber(raw.vote_average),
    };
  }

  if (raw.media_type === "tv") {
    const releaseDate = raw.first_air_date?.trim() || null;
    const overview = raw.overview?.trim();
    return {
      id: raw.id,
      resultType: "tv",
      title: raw.name?.trim() || raw.title?.trim() || "",
      subtitle: overview && overview.length > 0 ? overview : null,
      posterOrProfilePath: raw.poster_path ?? null,
      releaseYear: parseReleaseYear(releaseDate),
      voteAverage: safeOptionalFiniteNumber(raw.vote_average),
    };
  }

  if (raw.media_type === "person") {
    const department = raw.known_for_department?.trim();
    return {
      id: raw.id,
      resultType: "person",
      title: raw.name?.trim() || "",
      subtitle: department && department.length > 0 ? department : null,
      posterOrProfilePath: raw.profile_path ?? null,
      releaseYear: null,
      voteAverage: null,
      ...(department ? { knownForDepartment: department } : {}),
    };
  }

  return null;
}

export function normalizeMediaItemToSearchResult(
  item: MediaItem,
): SearchResultItem {
  const overview = item.overview.trim();
  return {
    id: item.tmdbId,
    resultType: item.mediaType,
    title: item.title,
    subtitle: overview.length > 0 ? overview : null,
    posterOrProfilePath: item.posterPath,
    releaseYear: item.releaseYear,
    voteAverage: safeOptionalFiniteNumber(item.voteAverage),
  };
}

export function deduplicateMediaItems(
  items: readonly MediaItem[],
): MediaItem[] {
  const seen = new Set<string>();
  const unique: MediaItem[] = [];

  for (const item of items) {
    const key = `${item.mediaType}:${item.tmdbId}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(item);
    }
  }

  return unique;
}

export function deduplicateSearchResults(
  items: readonly SearchResultItem[],
): SearchResultItem[] {
  const seen = new Set<string>();
  const unique: SearchResultItem[] = [];

  for (const item of items) {
    const key = `${item.resultType}:${item.id}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(item);
    }
  }

  return unique;
}

export function compareMediaDeterministically(
  a: MediaItem,
  b: MediaItem,
): number {
  if (b.popularity !== a.popularity) {
    return b.popularity - a.popularity;
  }
  if (b.voteAverage !== a.voteAverage) {
    return b.voteAverage - a.voteAverage;
  }
  if (a.tmdbId !== b.tmdbId) {
    return a.tmdbId - b.tmdbId;
  }
  return a.mediaType.localeCompare(b.mediaType);
}

// ------------------------------------------------------------------------------
// Videos, Trailers, Credits & Watch Providers Normalizers
// ------------------------------------------------------------------------------

export function normalizeVideos(
  videos: TmdbDetailsRaw["videos"],
): readonly MediaVideo[] {
  const results = videos?.results ?? [];
  return results.map((video) => ({
    id: video.id,
    key: video.key,
    name: video.name,
    site: video.site,
    type: video.type,
    official: Boolean(video.official),
    publishedAt: video.published_at ?? null,
  }));
}

export function selectBestYouTubeTrailer(
  videos: TmdbDetailsRaw["videos"],
): TrailerInfo | null {
  const youtubeVideos = normalizeVideos(videos).filter(
    (v) => v.site.toLowerCase() === "youtube" && isValidYouTubeKey(v.key),
  );

  if (youtubeVideos.length === 0) {
    return null;
  }

  const candidates = [
    youtubeVideos.find((v) => v.official && v.type === "Trailer"),
    youtubeVideos.find((v) => v.type === "Trailer"),
    youtubeVideos.find((v) => v.official && v.type === "Teaser"),
    youtubeVideos.find((v) => v.type === "Teaser"),
    youtubeVideos.find((v) => v.type === "Clip"),
    youtubeVideos[0],
  ];

  const chosen = candidates.find((c) => c !== undefined);
  if (!chosen) {
    return null;
  }

  return {
    key: chosen.key,
    name: chosen.name,
    embedUrl: `https://www.youtube-nocookie.com/embed/${chosen.key}?rel=0&modestbranding=1`,
    official: chosen.official,
    videoType: chosen.type,
  };
}

export interface NormalizedCredits {
  readonly cast: readonly MediaCastMember[];
  readonly crew: readonly MediaCrewMember[];
  readonly directorsAndCreators: readonly string[];
}

export function normalizeCredits(
  credits: TmdbDetailsRaw["credits"],
  createdBy: TmdbDetailsRaw["created_by"],
  mediaType: MediaType,
): NormalizedCredits {
  const cast: MediaCastMember[] = (credits?.cast ?? [])
    .slice()
    .sort((a, b) => a.order - b.order)
    .slice(0, 12)
    .map((member) => ({
      id: member.id,
      name: member.name,
      character: member.character ?? "",
      profilePath: member.profile_path ?? null,
      order: member.order,
    }));

  const crew: MediaCrewMember[] = (credits?.crew ?? []).map((member) => ({
    id: member.id,
    name: member.name,
    job: member.job,
    department: member.department,
  }));

  const directorNames =
    mediaType === "movie"
      ? crew
          .filter((member) => member.job === "Director")
          .map((member) => member.name)
      : (createdBy ?? []).map((creator) => creator.name);

  return {
    cast,
    crew,
    directorsAndCreators: Array.from(new Set(directorNames)),
  };
}

function mapRawWatchProviders(
  rawList: readonly TmdbWatchProviderRaw[] | undefined,
  category: ProviderCategory,
  supportedMediaTypes: readonly MediaType[],
  region: SupportedRegion,
): OttProvider[] {
  if (!rawList || rawList.length === 0) {
    return [];
  }

  const seen = new Set<number>();
  const mapped: OttProvider[] = [];

  for (const provider of rawList) {
    if (seen.has(provider.provider_id)) {
      continue;
    }
    seen.add(provider.provider_id);

    mapped.push({
      providerId: provider.provider_id,
      providerName: provider.provider_name,
      logoPath: provider.logo_path ?? null,
      displayPriority:
        provider.display_priorities?.[region] ??
        provider.display_priority ??
        999,
      categories: [category],
      supportedMediaTypes,
    });
  }

  return mapped.sort((a, b) => {
    if (a.displayPriority !== b.displayPriority) {
      return a.displayPriority - b.displayPriority;
    }
    const byName = a.providerName.localeCompare(b.providerName);
    return byName !== 0 ? byName : a.providerId - b.providerId;
  });
}

export type RawWatchProvidersInput =
  | Readonly<Record<string, TmdbWatchProviderRegionRaw>>
  | { readonly results?: Readonly<Record<string, TmdbWatchProviderRegionRaw>> }
  | undefined
  | null;

function extractResultsMap(
  rawResults: RawWatchProvidersInput,
): Readonly<Record<string, TmdbWatchProviderRegionRaw>> | undefined {
  if (!rawResults) {
    return undefined;
  }
  if (
    "results" in rawResults &&
    rawResults.results !== undefined &&
    typeof rawResults.results === "object"
  ) {
    return rawResults.results as Readonly<
      Record<string, TmdbWatchProviderRegionRaw>
    >;
  }
  return rawResults as Readonly<Record<string, TmdbWatchProviderRegionRaw>>;
}

export function normalizeWatchProvidersForRegion(
  rawResults: RawWatchProvidersInput,
  region: SupportedRegion,
  mediaType?: MediaType,
): RegionalWatchProviders {
  const resultsMap = extractResultsMap(rawResults);
  const regional = resultsMap?.[region];
  const supportedMediaTypes: readonly MediaType[] = mediaType
    ? [mediaType]
    : ["movie", "tv"];

  if (!regional) {
    return {
      region,
      link: null,
      stream: [],
      rent: [],
      buy: [],
    };
  }

  return {
    region,
    link: regional.link && regional.link.trim().length > 0 ? regional.link : null,
    stream: mapRawWatchProviders(
      regional.flatrate,
      "stream",
      supportedMediaTypes,
      region,
    ),
    rent: mapRawWatchProviders(
      regional.rent,
      "rent",
      supportedMediaTypes,
      region,
    ),
    buy: mapRawWatchProviders(
      regional.buy,
      "buy",
      supportedMediaTypes,
      region,
    ),
  };
}

export function normalizeDetailsWatchProviders(
  raw: TmdbDetailsRaw["watch/providers"],
  mediaType: MediaType,
  region: SupportedRegion,
): RegionalWatchProviders {
  return normalizeWatchProvidersForRegion(raw, region, mediaType);
}

function normalizeRelatedMediaPage(
  pageData: TmdbPaginatedResponse<TmdbMovieRaw | TmdbTvRaw> | undefined,
  mediaType: MediaType,
): readonly MediaItem[] {
  const results = pageData?.results ?? [];
  return deduplicateMediaItems(
    results.map((item) =>
      mediaType === "movie"
        ? normalizeMovieItem(item as TmdbMovieRaw)
        : normalizeTvItem(item as TmdbTvRaw),
    ),
  );
}

export function normalizeSimilarTitles(
  rawSimilar: TmdbDetailsRaw["similar"],
  mediaType: MediaType,
): readonly MediaItem[] {
  return normalizeRelatedMediaPage(rawSimilar, mediaType);
}

export function normalizeRecommendations(
  rawRecommendations: TmdbDetailsRaw["recommendations"],
  mediaType: MediaType,
): readonly MediaItem[] {
  return normalizeRelatedMediaPage(rawRecommendations, mediaType);
}

export function normalizeMediaDetails(
  raw: TmdbDetailsRaw,
  mediaType: MediaType,
  region: SupportedRegion,
): MediaDetails {
  const rawDate = mediaType === "movie" ? raw.release_date : raw.first_air_date;
  const releaseDate =
    rawDate && rawDate.trim().length > 0 ? rawDate.trim() : null;
  const title =
    (mediaType === "movie" ? raw.title?.trim() : raw.name?.trim()) ||
    raw.title?.trim() ||
    raw.name?.trim() ||
    "";
  const originalTitle =
    (mediaType === "movie"
      ? raw.original_title?.trim()
      : raw.original_name?.trim()) ||
    raw.original_title?.trim() ||
    raw.original_name?.trim() ||
    title;

  const credits = normalizeCredits(raw.credits, raw.created_by, mediaType);
  const similarTitles = normalizeSimilarTitles(raw.similar, mediaType);
  const recommendations = normalizeRecommendations(
    raw.recommendations,
    mediaType,
  );
  const similarRecommendations = deduplicateMediaItems([
    ...recommendations,
    ...similarTitles,
  ]);

  const runtimeMinutes =
    mediaType === "movie"
      ? (raw.runtime ?? null)
      : (raw.episode_run_time?.[0] ?? null);

  return {
    tmdbId: raw.id,
    mediaType,
    title,
    originalTitle,
    overview: raw.overview ?? "",
    posterPath: raw.poster_path ?? null,
    backdropPath: raw.backdrop_path ?? null,
    releaseDate,
    releaseYear: parseReleaseYear(releaseDate),
    genreIds: (raw.genres ?? []).map((g) => g.id),
    originalLanguage: raw.original_language?.trim() ?? "",
    voteAverage: safeFiniteNumber(raw.vote_average),
    voteCount: Math.max(0, Math.floor(safeFiniteNumber(raw.vote_count))),
    popularity: Math.max(0, safeFiniteNumber(raw.popularity)),
    tagline: raw.tagline && raw.tagline.trim().length > 0 ? raw.tagline : null,
    runtimeMinutes,
    numberOfSeasons: raw.number_of_seasons ?? null,
    numberOfEpisodes: raw.number_of_episodes ?? null,
    status: raw.status ?? null,
    genres: (raw.genres ?? []).map((g) => ({ id: g.id, name: g.name })),
    trailer: selectBestYouTubeTrailer(raw.videos),
    watchProviders: normalizeDetailsWatchProviders(
      raw["watch/providers"],
      mediaType,
      region,
    ),
    cast: credits.cast,
    directorsAndCreators: credits.directorsAndCreators,
    similarTitles,
    recommendations,
    similarRecommendations,
  };
}
