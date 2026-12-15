import type {
  DiscoveryFilters,
  FeedbackType,
  HybridScoringMode,
  MediaType,
  ModelEvaluationMetrics,
  RecommendationInteractionType,
} from "@/types/media";

type JsonObject = Record<string, unknown>;

export type ProfileTableRow = {
  id: string;
  username: string | null;
  preferred_genres: number[];
  preferred_languages: string[];
  region: string;
  onboarding_completed: boolean;
  updated_at: string;
};

export type ProfileTableInsert = {
  id: string;
  username?: string | null;
  preferred_genres?: number[];
  preferred_languages?: string[];
  region?: string;
  onboarding_completed?: boolean;
  updated_at?: string;
};

export type ProfileTableUpdate = {
  username?: string | null;
  preferred_genres?: number[];
  preferred_languages?: string[];
  region?: string;
  onboarding_completed?: boolean;
  updated_at?: string;
};

export type SeenMovieTableRow = {
  id: string;
  user_id: string;
  tmdb_id: number;
  media_type: MediaType;
  title: string;
  poster_path: string | null;
  genre_ids: number[];
  overview: string | null;
  original_language: string | null;
  vote_average: number | null;
  feedback: FeedbackType;
  watched_at: string;
};

export type SeenMovieTableInsert = {
  id?: string;
  user_id: string;
  tmdb_id: number;
  media_type: MediaType;
  title: string;
  poster_path?: string | null;
  genre_ids?: number[];
  overview?: string | null;
  original_language?: string | null;
  vote_average?: number | null;
  feedback?: FeedbackType;
  watched_at?: string;
};

export type SeenMovieTableUpdate = {
  title?: string;
  poster_path?: string | null;
  genre_ids?: number[];
  overview?: string | null;
  original_language?: string | null;
  vote_average?: number | null;
  feedback?: FeedbackType;
  watched_at?: string;
};

export type WatchlistTableRow = {
  id: string;
  user_id: string;
  tmdb_id: number;
  media_type: MediaType;
  title: string;
  poster_path: string | null;
  genre_ids: number[];
  added_at: string;
};

export type WatchlistTableInsert = {
  id?: string;
  user_id: string;
  tmdb_id: number;
  media_type: MediaType;
  title: string;
  poster_path?: string | null;
  genre_ids?: number[];
  added_at?: string;
};

export type WatchlistTableUpdate = {
  title?: string;
  poster_path?: string | null;
  genre_ids?: number[];
  added_at?: string;
};

export type ModelVersionTableRow = {
  id: string;
  version_tag: string;
  algorithm: string;
  framework: string;
  training_sources: string[];
  embedding_dim: number | null;
  user_count: number | null;
  item_count: number | null;
  artifact_path: string | null;
  metrics: ModelEvaluationMetrics & JsonObject;
  is_active: boolean;
  trained_at: string;
  created_at: string;
  updated_at: string;
};

export type ModelVersionTableInsert = {
  id?: string;
  version_tag: string;
  algorithm: string;
  framework?: string;
  training_sources?: string[];
  embedding_dim?: number | null;
  user_count?: number | null;
  item_count?: number | null;
  artifact_path?: string | null;
  metrics?: ModelEvaluationMetrics & JsonObject;
  is_active?: boolean;
  trained_at?: string;
  created_at?: string;
  updated_at?: string;
};

export type ModelVersionTableUpdate = {
  version_tag?: string;
  algorithm?: string;
  framework?: string;
  training_sources?: string[];
  embedding_dim?: number | null;
  user_count?: number | null;
  item_count?: number | null;
  artifact_path?: string | null;
  metrics?: ModelEvaluationMetrics & JsonObject;
  is_active?: boolean;
  trained_at?: string;
  updated_at?: string;
};

export type PublicModelVersionViewRow = {
  id: string;
  version_tag: string;
  algorithm: string;
  framework: string;
  is_active: boolean;
  trained_at: string;
};

export type RecommendationEventTableRow = {
  id: string;
  user_id: string;
  model_version_id: string | null;
  tmdb_id: number;
  media_type: MediaType;
  event_type: RecommendationInteractionType;
  rank_position: number | null;
  content_similarity_score: number | null;
  collaborative_score: number | null;
  quality_score: number | null;
  hybrid_score: number | null;
  match_percentage: number | null;
  scoring_mode: HybridScoringMode;
  context_filters: Partial<DiscoveryFilters> & JsonObject;
  created_at: string;
};

export type RecommendationEventTableInsert = {
  id?: string;
  user_id: string;
  model_version_id?: string | null;
  tmdb_id: number;
  media_type: MediaType;
  event_type: RecommendationInteractionType;
  rank_position?: number | null;
  content_similarity_score?: number | null;
  collaborative_score?: number | null;
  quality_score?: number | null;
  hybrid_score?: number | null;
  match_percentage?: number | null;
  scoring_mode?: HybridScoringMode;
  context_filters?: Partial<DiscoveryFilters> & JsonObject;
  created_at?: string;
};

export type Database = {
  public: {
    Tables: {
      profiles: {
        Row: ProfileTableRow;
        Insert: ProfileTableInsert;
        Update: ProfileTableUpdate;
        Relationships: [];
      };
      seen_movies: {
        Row: SeenMovieTableRow;
        Insert: SeenMovieTableInsert;
        Update: SeenMovieTableUpdate;
        Relationships: [];
      };
      watchlist: {
        Row: WatchlistTableRow;
        Insert: WatchlistTableInsert;
        Update: WatchlistTableUpdate;
        Relationships: [];
      };
      model_versions: {
        Row: ModelVersionTableRow;
        Insert: ModelVersionTableInsert;
        Update: ModelVersionTableUpdate;
        Relationships: [];
      };
      recommendation_events: {
        Row: RecommendationEventTableRow;
        Insert: RecommendationEventTableInsert;
        Update: never;
        Relationships: [
          {
            foreignKeyName: "recommendation_events_model_version_id_fkey";
            columns: ["model_version_id"];
            isOneToOne: false;
            referencedRelation: "model_versions";
            referencedColumns: ["id"];
          },
        ];
      };
    };
    Views: {
      public_model_versions: {
        Row: PublicModelVersionViewRow;
        Relationships: [];
      };
    };
    Functions: {
      activate_model_version: {
        Args: {
          p_version_tag: string;
        };
        Returns: ModelVersionTableRow;
      };
    };
  };
};
