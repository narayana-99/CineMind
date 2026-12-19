// ==============================================================================
// CineMind Shared Domain, TMDB, ML, and Database Type Definitions
// ==============================================================================

export type MediaType = "movie" | "tv";
export type DiscoveryMediaFilter = "all" | MediaType;
export type TrendingTimeWindow = "day" | "week";
export type FeedbackType = "like" | "neutral" | "dislike";
export type GenreMatchMode = "and" | "or";

export type DiscoverySortBy =
  | "popularity.desc"
  | "vote_average.desc"
  | "release_date.desc"
  | "vote_count.desc";

export type RecommendationSortBy =
  | "hybrid"
  | "popularity"
  | "rating"
  | "newest";

export type SupportedRegion = "IN" | "US" | "GB" | "CA" | "AU" | "JP" | "KR";

export type SupportedLanguageCode =
  | "all"
  | "en"
  | "hi"
  | "te"
  | "ta"
  | "ml"
  | "kn"
  | "bn"
  | "ko"
  | "ja"
  | "es"
  | "fr"
  | "de";

// ------------------------------------------------------------------------------
// Environment & API Contracts
// ------------------------------------------------------------------------------

export interface EnvStatus {
  readonly tmdbConfigured: boolean;
  readonly supabaseConfigured: boolean;
  readonly mlArtifactsConfigured: boolean;
  readonly missingKeys: readonly string[];
}

export interface ApiErrorPayload {
  readonly code: string;
  readonly message: string;
  readonly details?: Readonly<Record<string, string>>;
}

export interface ApiErrorResponse {
  readonly error: ApiErrorPayload;
}

export type TmdbErrorCode =
  | "MISSING_TMDB_READ_ACCESS_TOKEN"
  | "TMDB_INVALID_REQUEST"
  | "TMDB_INVALID_CREDENTIALS"
  | "TMDB_NOT_FOUND"
  | "TMDB_RATE_LIMITED"
  | "TMDB_TIMEOUT"
  | "TMDB_UPSTREAM_ERROR"
  | "TMDB_MALFORMED_RESPONSE";

// ------------------------------------------------------------------------------
// Genres & Canonical Cross-Media Mapping
// ------------------------------------------------------------------------------

export type GenreSourceType = "movie" | "tv" | "shared";

export type CanonicalGenreGroup =
  | "action_adventure"
  | "sci_fi_fantasy"
  | "war_politics"
  | "animation"
  | "comedy"
  | "crime"
  | "documentary"
  | "drama"
  | "family"
  | "horror"
  | "kids"
  | "music"
  | "mystery"
  | "news"
  | "reality"
  | "romance"
  | "soap"
  | "talk"
  | "thriller"
  | "western"
  | "history"
  | "tv_movie";

export interface GenreOption {
  readonly id: number;
  readonly name: string;
  readonly sourceType: GenreSourceType;
  readonly canonicalGroup: CanonicalGenreGroup;
  readonly movieIds: readonly number[];
  readonly tvIds: readonly number[];
}

export interface CanonicalGenreMapping {
  readonly canonicalGroup: CanonicalGenreGroup;
  readonly label: string;
  readonly movieIds: readonly number[];
  readonly tvIds: readonly number[];
}

// ------------------------------------------------------------------------------
// OTT Watch Providers
// ------------------------------------------------------------------------------

export type ProviderCategory = "stream" | "rent" | "buy";

export interface OttProvider {
  readonly providerId: number;
  readonly providerName: string;
  readonly logoPath: string | null;
  readonly displayPriority: number;
  readonly categories: readonly ProviderCategory[];
  readonly supportedMediaTypes: readonly MediaType[];
}

export interface RegionalWatchProviders {
  readonly region: SupportedRegion;
  readonly link: string | null;
  readonly stream: readonly OttProvider[];
  readonly rent: readonly OttProvider[];
  readonly buy: readonly OttProvider[];
}

// ------------------------------------------------------------------------------
// Normalized Media, Search, Credits & Trailers
// ------------------------------------------------------------------------------

export interface MediaItem {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly originalTitle: string;
  readonly overview: string;
  readonly posterPath: string | null;
  readonly backdropPath: string | null;
  readonly releaseDate: string | null;
  readonly releaseYear: number | null;
  readonly genreIds: readonly number[];
  readonly originalLanguage: string;
  readonly voteAverage: number;
  readonly voteCount: number;
  readonly popularity: number;
}

export interface MediaCastMember {
  readonly id: number;
  readonly name: string;
  readonly character: string;
  readonly profilePath: string | null;
  readonly order: number;
}

export interface MediaCrewMember {
  readonly id: number;
  readonly name: string;
  readonly job: string;
  readonly department: string;
}

export type VideoType =
  | "Trailer"
  | "Teaser"
  | "Clip"
  | "Featurette"
  | "Behind the Scenes"
  | "Bloopers";

export interface MediaVideo {
  readonly id: string;
  readonly key: string;
  readonly name: string;
  readonly site: string;
  readonly type: VideoType | string;
  readonly official: boolean;
  readonly publishedAt: string | null;
}

export interface TrailerInfo {
  readonly key: string;
  readonly name: string;
  readonly embedUrl: string;
  readonly official: boolean;
  readonly videoType: string;
}

export interface MediaDetails extends MediaItem {
  readonly tagline: string | null;
  readonly runtimeMinutes: number | null;
  readonly numberOfSeasons: number | null;
  readonly numberOfEpisodes: number | null;
  readonly status: string | null;
  readonly genres: readonly { readonly id: number; readonly name: string }[];
  readonly trailer: TrailerInfo | null;
  readonly watchProviders: RegionalWatchProviders;
  readonly cast: readonly MediaCastMember[];
  readonly directorsAndCreators: readonly string[];
  readonly similarTitles: readonly MediaItem[];
  readonly recommendations: readonly MediaItem[];
  readonly similarRecommendations: readonly MediaItem[];
}

export interface SearchResultItem {
  readonly id: number;
  readonly resultType: MediaType | "person";
  readonly title: string;
  readonly subtitle: string | null;
  readonly posterOrProfilePath: string | null;
  readonly releaseYear: number | null;
  readonly voteAverage: number | null;
  readonly knownForDepartment?: string;
}

// ------------------------------------------------------------------------------
// Raw TMDB REST API v3 Response Shapes
// ------------------------------------------------------------------------------

export interface TmdbPaginatedResponse<T> {
  readonly page: number;
  readonly results: readonly T[];
  readonly total_pages: number;
  readonly total_results: number;
}

export interface PaginatedMediaResult<T> {
  readonly page: number;
  readonly totalPages: number;
  readonly totalResults: number;
  readonly results: readonly T[];
}

export interface TmdbGenreRaw {
  readonly id: number;
  readonly name: string;
}

export interface TmdbMovieRaw {
  readonly id: number;
  readonly title: string;
  readonly original_title: string;
  readonly overview: string;
  readonly poster_path: string | null;
  readonly backdrop_path: string | null;
  readonly release_date?: string;
  readonly genre_ids?: readonly number[];
  readonly genres?: readonly TmdbGenreRaw[];
  readonly original_language: string;
  readonly vote_average: number;
  readonly vote_count: number;
  readonly popularity: number;
}

export interface TmdbTvRaw {
  readonly id: number;
  readonly name: string;
  readonly original_name: string;
  readonly overview: string;
  readonly poster_path: string | null;
  readonly backdrop_path: string | null;
  readonly first_air_date?: string;
  readonly genre_ids?: readonly number[];
  readonly genres?: readonly TmdbGenreRaw[];
  readonly original_language: string;
  readonly vote_average: number;
  readonly vote_count: number;
  readonly popularity: number;
}

export interface TmdbMultiSearchRaw {
  readonly id: number;
  readonly media_type: "movie" | "tv" | "person";
  readonly title?: string;
  readonly name?: string;
  readonly overview?: string;
  readonly poster_path?: string | null;
  readonly profile_path?: string | null;
  readonly release_date?: string;
  readonly first_air_date?: string;
  readonly vote_average?: number;
  readonly known_for_department?: string;
}

export interface TmdbWatchProviderRaw {
  readonly provider_id: number;
  readonly provider_name: string;
  readonly logo_path: string | null;
  readonly display_priority?: number;
  readonly display_priorities?: Readonly<Record<string, number>>;
}

export interface TmdbWatchProviderRegionRaw {
  readonly link?: string;
  readonly flatrate?: readonly TmdbWatchProviderRaw[];
  readonly rent?: readonly TmdbWatchProviderRaw[];
  readonly buy?: readonly TmdbWatchProviderRaw[];
}

export interface TmdbDetailsRaw {
  readonly id: number;
  readonly title?: string;
  readonly name?: string;
  readonly original_title?: string;
  readonly original_name?: string;
  readonly overview: string;
  readonly tagline?: string | null;
  readonly poster_path: string | null;
  readonly backdrop_path: string | null;
  readonly release_date?: string;
  readonly first_air_date?: string;
  readonly runtime?: number | null;
  readonly episode_run_time?: readonly number[];
  readonly number_of_seasons?: number | null;
  readonly number_of_episodes?: number | null;
  readonly status?: string | null;
  readonly genres?: readonly TmdbGenreRaw[];
  readonly original_language: string;
  readonly vote_average: number;
  readonly vote_count: number;
  readonly popularity: number;
  readonly videos?: {
    readonly results: readonly {
      readonly id: string;
      readonly key: string;
      readonly name: string;
      readonly site: string;
      readonly type: string;
      readonly official: boolean;
      readonly published_at?: string;
    }[];
  };
  readonly credits?: {
    readonly cast: readonly {
      readonly id: number;
      readonly name: string;
      readonly character?: string;
      readonly profile_path: string | null;
      readonly order: number;
    }[];
    readonly crew: readonly {
      readonly id: number;
      readonly name: string;
      readonly job: string;
      readonly department: string;
    }[];
  };
  readonly created_by?: readonly {
    readonly id: number;
    readonly name: string;
  }[];
  readonly "watch/providers"?: {
    readonly results: Readonly<Record<string, TmdbWatchProviderRegionRaw>>;
  };
  readonly similar?: TmdbPaginatedResponse<TmdbMovieRaw | TmdbTvRaw>;
  readonly recommendations?: TmdbPaginatedResponse<TmdbMovieRaw | TmdbTvRaw>;
}

// ------------------------------------------------------------------------------
// Filters, User Preferences, Seen History & Watchlist
// ------------------------------------------------------------------------------

export interface DiscoveryFilters {
  readonly mediaType: DiscoveryMediaFilter;
  readonly genreIds: readonly number[];
  readonly genreMode: GenreMatchMode;
  readonly language: SupportedLanguageCode;
  readonly yearFrom: number | null;
  readonly yearTo: number | null;
  readonly minRating: number | null;
  readonly providerId: number | null;
  readonly region: SupportedRegion;
  readonly originCountry?: string | null;
  readonly sortBy?: DiscoverySortBy;
}

export interface UserPreferences {
  readonly preferredGenres: readonly number[];
  readonly preferredLanguages: readonly string[];
  readonly region: SupportedRegion;
  readonly onboardingCompleted: boolean;
}

export interface UserRecommendationPreferences extends UserPreferences {
  readonly enableCollaborativePersonalization: boolean;
  readonly discoveryBlendRatio: number;
}

export interface SeenMediaEntry {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly posterPath: string | null;
  readonly genreIds: readonly number[];
  readonly overview: string;
  readonly originalLanguage: string;
  readonly voteAverage: number;
  readonly feedback: FeedbackType;
  readonly watchedAt: string;
}

export interface WatchlistEntry {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly title: string;
  readonly posterPath: string | null;
  readonly genreIds: readonly number[];
  readonly addedAt: string;
}

export interface GuestLibraryStorage {
  readonly seen: readonly SeenMediaEntry[];
  readonly watchlist: readonly WatchlistEntry[];
  readonly prefs: UserPreferences;
}

// ------------------------------------------------------------------------------
// Hybrid ML Feature Vectors, Collaborative Filtering, Scoring & Explainability
// ------------------------------------------------------------------------------

export type SparseVector = Readonly<Record<string, number>>;

export interface TfIdfVector {
  readonly terms: SparseVector;
  readonly l2Norm: number;
}

export interface GenreSubVector {
  readonly exactDimensions: SparseVector;
  readonly canonicalDimensions: SparseVector;
  readonly combined: SparseVector;
}

export interface LanguageSubVector {
  readonly dimensions: SparseVector;
}

export interface MediaFeatureVector {
  readonly compositeKey: string;
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly genre: GenreSubVector;
  readonly text: TfIdfVector;
  readonly language: LanguageSubVector;
  readonly denseOrSparseCombined: SparseVector;
  readonly l2Norm: number;
}

export interface UserTasteProfile {
  readonly explicitPreferenceVector: SparseVector;
  readonly implicitHistoryCentroid: SparseVector;
  readonly negativeHistoryCentroid: SparseVector;
  readonly combinedVector: SparseVector;
  readonly combinedNorm: number;
  readonly hasExplicitPreferences: boolean;
  readonly hasPositiveHistory: boolean;
  readonly isColdStart: boolean;
}

export interface ContentSimilarityBreakdown {
  readonly genreSimilarity: number;
  readonly tfidfSimilarity: number;
  readonly languageMatch: number;
  readonly combinedContentSimilarity: number;
}

export type CollaborativeSource = "bpr_mf" | "unavailable_cold_start";

export interface CollaborativeFilteringScore {
  readonly rawBprScore: number | null;
  readonly normalizedScore: number | null;
  readonly isEligible: boolean;
  readonly source: CollaborativeSource;
}

export type HybridScoringMode =
  | "hybrid_cf_cb"
  | "content_only_fallback"
  | "cold_start_bayesian";

export interface MlComponentScores {
  readonly contentSimilarityScore: number;
  readonly contentBreakdown?: ContentSimilarityBreakdown;
  readonly collaborativeScore: number | null;
  readonly collaborativeDetails?: CollaborativeFilteringScore;
  readonly qualityScore: number;
  readonly popularityScore: number;
  readonly bayesianQualityScore?: number;
  readonly hybridScore: number;
  readonly scoringMode: HybridScoringMode;
  /**
   * Relative recommendation-fit indicator (72-99) across the evaluated
   * candidate pool. Not a calibrated probability.
   */
  readonly matchPercentage: number;
}

export interface MatchContributionBreakdown {
  readonly topGenreIds: readonly number[];
  readonly topGenreNames: readonly string[];
  readonly topSemanticTerms: readonly string[];
  readonly topSeenMatchTitle: string | null;
  readonly topSeenContribution: number;
  readonly collaborativeContribution: number | null;
  readonly primaryDriver:
    | "collaborative_bpr"
    | "history_and_genre"
    | "explicit_preferences"
    | "semantic_overlap"
    | "cold_start_quality";
}

export interface RecommendationReason {
  readonly summary: string;
  readonly breakdown: MatchContributionBreakdown;
}

export interface RecommendedMediaItem extends MediaItem {
  readonly scores: MlComponentScores;
  readonly explanation: RecommendationReason;
}

export interface RecommendRequestPayload {
  readonly filters: DiscoveryFilters;
  readonly preferences: UserRecommendationPreferences;
  readonly seenHistory: readonly SeenMediaEntry[];
}

export interface RecommendResponsePayload {
  readonly spotlight: RecommendedMediaItem | null;
  readonly recommendations: readonly RecommendedMediaItem[];
  readonly totalCandidatesEvaluated: number;
  readonly excludedSeenCount: number;
  readonly isColdStart: boolean;
  readonly collaborativeActive: boolean;
  readonly modelVersionTag: string | null;
}

// ------------------------------------------------------------------------------
// Recommendation Events & Model Versioning Metadata
// ------------------------------------------------------------------------------

export type RecommendationInteractionType =
  | "impression"
  | "click"
  | "trailer_play"
  | "mark_seen"
  | "like"
  | "dislike"
  | "watchlist_add"
  | "watchlist_remove"
  | "dismiss";

export interface RecommendationEvent {
  readonly tmdbId: number;
  readonly mediaType: MediaType;
  readonly eventType: RecommendationInteractionType;
  readonly rankPosition: number | null;
  readonly contentSimilarityScore: number | null;
  readonly collaborativeScore: number | null;
  readonly qualityScore: number | null;
  readonly hybridScore: number | null;
  readonly matchPercentage: number | null;
  readonly scoringMode: HybridScoringMode;
  readonly modelVersionId: string | null;
  readonly contextFilters: Partial<DiscoveryFilters>;
  readonly createdAt: string;
}

export type ModelFramework = "pytorch_bpr_mf" | "hybrid_ts_content";

export type TrainingDataSource =
  | "movielens_25m"
  | "tmdb_metadata"
  | "cinemind_interactions";

export interface ModelEvaluationMetrics {
  readonly ndcgAt10?: number;
  readonly recallAt20?: number;
  readonly hitRateAt10?: number;
  readonly auc?: number;
  readonly catalogCoverage?: number;
}

export interface ModelVersionMetadata {
  readonly id: string;
  readonly versionTag: string;
  readonly algorithm: string;
  readonly framework: ModelFramework;
  readonly trainingSources: readonly TrainingDataSource[];
  readonly embeddingDim: number | null;
  readonly userCount: number | null;
  readonly itemCount: number | null;
  readonly artifactPath: string | null;
  readonly metrics: ModelEvaluationMetrics;
  readonly isActive: boolean;
  readonly trainedAt: string;
  readonly createdAt: string;
  readonly updatedAt: string;
}

/**
 * Safe subset of model metadata exposed via `public.public_model_versions`.
 * Omits private `artifact_path`, `training_sources`, counts, and internal metrics.
 */
export interface PublicModelMetadata {
  readonly id: string;
  readonly versionTag: string;
  readonly algorithm: string;
  readonly framework: string;
  readonly isActive: boolean;
  readonly trainedAt: string;
}

// ------------------------------------------------------------------------------
// Supabase PostgreSQL Table Row Shapes
// ------------------------------------------------------------------------------

export interface ProfileRow {
  readonly id: string;
  readonly username: string | null;
  readonly preferred_genres: readonly number[];
  readonly preferred_languages: readonly string[];
  readonly region: string;
  readonly onboarding_completed: boolean;
  readonly updated_at: string;
}

export interface SeenMovieRow {
  readonly id: string;
  readonly user_id: string;
  readonly tmdb_id: number;
  readonly media_type: MediaType;
  readonly title: string;
  readonly poster_path: string | null;
  readonly genre_ids: readonly number[];
  readonly overview: string | null;
  readonly original_language: string | null;
  readonly vote_average: number | null;
  readonly feedback: FeedbackType;
  readonly watched_at: string;
}

export interface WatchlistRow {
  readonly id: string;
  readonly user_id: string;
  readonly tmdb_id: number;
  readonly media_type: MediaType;
  readonly title: string;
  readonly poster_path: string | null;
  readonly genre_ids: readonly number[];
  readonly added_at: string;
}

export interface ModelVersionRow {
  readonly id: string;
  readonly version_tag: string;
  readonly algorithm: string;
  readonly framework: string;
  readonly training_sources: readonly string[];
  readonly embedding_dim: number | null;
  readonly user_count: number | null;
  readonly item_count: number | null;
  readonly artifact_path: string | null;
  readonly metrics: ModelEvaluationMetrics;
  readonly is_active: boolean;
  readonly trained_at: string;
  readonly created_at: string;
  readonly updated_at: string;
}

export interface PublicModelVersionRow {
  readonly id: string;
  readonly version_tag: string;
  readonly algorithm: string;
  readonly framework: string;
  readonly is_active: boolean;
  readonly trained_at: string;
}

export interface RecommendationEventRow {
  readonly id: string;
  readonly user_id: string;
  readonly model_version_id: string | null;
  readonly tmdb_id: number;
  readonly media_type: MediaType;
  readonly event_type: RecommendationInteractionType;
  readonly rank_position: number | null;
  readonly content_similarity_score: number | null;
  readonly collaborative_score: number | null;
  readonly quality_score: number | null;
  readonly hybrid_score: number | null;
  readonly match_percentage: number | null;
  readonly scoring_mode: HybridScoringMode;
  readonly context_filters: Partial<DiscoveryFilters>;
  readonly created_at: string;
}
