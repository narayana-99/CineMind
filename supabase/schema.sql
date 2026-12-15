-- ==============================================================================
-- CineMind Database Schema & Row Level Security (Supabase / PostgreSQL)
-- Idempotent migration: safe to execute repeatedly.
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ------------------------------------------------------------------------------
-- 1. Shared Updated-At Trigger Function
-- ------------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = public
AS $$
BEGIN
  NEW.updated_at = NOW();
  RETURN NEW;
END;
$$;

-- ------------------------------------------------------------------------------
-- 2. User Profiles Table
-- ------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS public.profiles (
  id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  username TEXT,
  preferred_genres INT[] NOT NULL DEFAULT '{}',
  preferred_languages TEXT[] NOT NULL DEFAULT '{}',
  region TEXT NOT NULL DEFAULT 'IN',
  onboarding_completed BOOLEAN NOT NULL DEFAULT FALSE,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

DROP TRIGGER IF EXISTS set_profiles_updated_at ON public.profiles;
CREATE TRIGGER set_profiles_updated_at
  BEFORE UPDATE ON public.profiles
  FOR EACH ROW
  EXECUTE FUNCTION public.set_updated_at();

-- Automatically provision a profile row whenever a new auth.users record is created
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
BEGIN
  INSERT INTO public.profiles (id, username)
  VALUES (
    NEW.id,
    COALESCE(
      NEW.raw_user_meta_data ->> 'full_name',
      NEW.raw_user_meta_data ->> 'name',
      split_part(COALESCE(NEW.email, ''), '@', 1)
    )
  )
  ON CONFLICT (id) DO NOTHING;

  RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
CREATE TRIGGER on_auth_user_created
  AFTER INSERT ON auth.users
  FOR EACH ROW
  EXECUTE FUNCTION public.handle_new_user();

ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "profiles_select_own" ON public.profiles;
CREATE POLICY "profiles_select_own"
  ON public.profiles
  FOR SELECT
  USING (auth.uid() = id);

DROP POLICY IF EXISTS "profiles_insert_own" ON public.profiles;
CREATE POLICY "profiles_insert_own"
  ON public.profiles
  FOR INSERT
  WITH CHECK (auth.uid() = id);

DROP POLICY IF EXISTS "profiles_update_own" ON public.profiles;
CREATE POLICY "profiles_update_own"
  ON public.profiles
  FOR UPDATE
  USING (auth.uid() = id)
  WITH CHECK (auth.uid() = id);

GRANT SELECT, INSERT, UPDATE
  ON TABLE public.profiles TO authenticated;

-- ------------------------------------------------------------------------------
-- 3. Seen Movies & Web Series Table
-- ------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS public.seen_movies (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  tmdb_id INT NOT NULL,
  media_type TEXT NOT NULL CHECK (media_type IN ('movie', 'tv')),
  title TEXT NOT NULL,
  poster_path TEXT,
  genre_ids INT[] NOT NULL DEFAULT '{}',
  overview TEXT,
  original_language TEXT,
  vote_average NUMERIC(3,1),
  feedback TEXT NOT NULL CHECK (feedback IN ('like', 'neutral', 'dislike')) DEFAULT 'neutral',
  watched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT seen_movies_user_media_unique UNIQUE (user_id, tmdb_id, media_type)
);

CREATE INDEX IF NOT EXISTS idx_seen_movies_user_watched
  ON public.seen_movies (user_id, watched_at DESC);

ALTER TABLE public.seen_movies ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "seen_movies_select_own" ON public.seen_movies;
CREATE POLICY "seen_movies_select_own"
  ON public.seen_movies
  FOR SELECT
  USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "seen_movies_insert_own" ON public.seen_movies;
CREATE POLICY "seen_movies_insert_own"
  ON public.seen_movies
  FOR INSERT
  WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "seen_movies_update_own" ON public.seen_movies;
CREATE POLICY "seen_movies_update_own"
  ON public.seen_movies
  FOR UPDATE
  USING (auth.uid() = user_id)
  WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "seen_movies_delete_own" ON public.seen_movies;
CREATE POLICY "seen_movies_delete_own"
  ON public.seen_movies
  FOR DELETE
  USING (auth.uid() = user_id);

GRANT SELECT, INSERT, UPDATE, DELETE
  ON TABLE public.seen_movies TO authenticated;

-- ------------------------------------------------------------------------------
-- 4. Watchlist Table
-- ------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS public.watchlist (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  tmdb_id INT NOT NULL,
  media_type TEXT NOT NULL CHECK (media_type IN ('movie', 'tv')),
  title TEXT NOT NULL,
  poster_path TEXT,
  genre_ids INT[] NOT NULL DEFAULT '{}',
  added_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT watchlist_user_media_unique UNIQUE (user_id, tmdb_id, media_type)
);

CREATE INDEX IF NOT EXISTS idx_watchlist_user_added
  ON public.watchlist (user_id, added_at DESC);

ALTER TABLE public.watchlist ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "watchlist_select_own" ON public.watchlist;
CREATE POLICY "watchlist_select_own"
  ON public.watchlist
  FOR SELECT
  USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "watchlist_insert_own" ON public.watchlist;
CREATE POLICY "watchlist_insert_own"
  ON public.watchlist
  FOR INSERT
  WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "watchlist_update_own" ON public.watchlist;
CREATE POLICY "watchlist_update_own"
  ON public.watchlist
  FOR UPDATE
  USING (auth.uid() = user_id)
  WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "watchlist_delete_own" ON public.watchlist;
CREATE POLICY "watchlist_delete_own"
  ON public.watchlist
  FOR DELETE
  USING (auth.uid() = user_id);

GRANT SELECT, INSERT, UPDATE, DELETE
  ON TABLE public.watchlist TO authenticated;

-- ------------------------------------------------------------------------------
-- 5. ML Model Versions Registry Table (Additive Migration)
-- ------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS public.model_versions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  version_tag TEXT NOT NULL UNIQUE,
  algorithm TEXT NOT NULL,
  framework TEXT NOT NULL DEFAULT 'pytorch_bpr_mf',
  training_sources TEXT[] NOT NULL DEFAULT '{}',
  embedding_dim INT CHECK (embedding_dim IS NULL OR embedding_dim > 0),
  user_count INT CHECK (user_count IS NULL OR user_count >= 0),
  item_count INT CHECK (item_count IS NULL OR item_count >= 0),
  artifact_path TEXT,
  metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
  is_active BOOLEAN NOT NULL DEFAULT FALSE,
  trained_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_model_versions_trained_at
  ON public.model_versions (trained_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_model_versions_single_active
  ON public.model_versions (is_active)
  WHERE is_active = TRUE;

DROP TRIGGER IF EXISTS set_model_versions_updated_at ON public.model_versions;
CREATE TRIGGER set_model_versions_updated_at
  BEFORE UPDATE ON public.model_versions
  FOR EACH ROW
  EXECUTE FUNCTION public.set_updated_at();

ALTER TABLE public.model_versions ENABLE ROW LEVEL SECURITY;

-- Restrict base table access from anon/authenticated clients so private
-- artifact_path and detailed training metadata are never exposed publicly.
-- Only service_role (administrative ML publishing) accesses public.model_versions.
DROP POLICY IF EXISTS "model_versions_select_public" ON public.model_versions;
REVOKE ALL ON public.model_versions FROM anon, authenticated;
GRANT SELECT, INSERT, UPDATE
  ON TABLE public.model_versions TO service_role;

-- Safe read-only projection exposing only non-sensitive model metadata.
CREATE OR REPLACE VIEW public.public_model_versions AS
SELECT
  id,
  version_tag,
  algorithm,
  framework,
  is_active,
  trained_at
FROM public.model_versions;

REVOKE ALL ON public.public_model_versions FROM PUBLIC;
GRANT SELECT ON public.public_model_versions TO anon, authenticated;

-- Atomic single-transaction activation RPC restricted exclusively to service_role.
-- Validates existence before mutating state and swaps is_active cleanly under
-- idx_model_versions_single_active without ever leaving zero active versions.
CREATE OR REPLACE FUNCTION public.activate_model_version(p_version_tag TEXT)
RETURNS public.model_versions
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, pg_catalog, pg_temp
AS $$
DECLARE
  v_target public.model_versions;
BEGIN
  IF p_version_tag IS NULL OR length(trim(p_version_tag)) = 0 THEN
    RAISE EXCEPTION 'Model version tag must not be empty.'
      USING ERRCODE = '22023';
  END IF;

  PERFORM pg_catalog.pg_advisory_xact_lock(
    pg_catalog.hashtext('public.model_versions.activate')
  );

  SELECT * INTO v_target
  FROM public.model_versions
  WHERE version_tag = trim(p_version_tag)
  FOR UPDATE;

  IF NOT FOUND THEN
    RAISE EXCEPTION 'Model version % does not exist.', p_version_tag
      USING ERRCODE = 'P0002';
  END IF;

  UPDATE public.model_versions
  SET is_active = FALSE
  WHERE is_active = TRUE
    AND id <> v_target.id;

  UPDATE public.model_versions
  SET is_active = TRUE
  WHERE id = v_target.id
  RETURNING * INTO v_target;

  RETURN v_target;
END;
$$;

REVOKE ALL ON FUNCTION public.activate_model_version(TEXT) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.activate_model_version(TEXT) TO service_role;

-- ------------------------------------------------------------------------------
-- 6. Recommendation Events & Interaction Telemetry Table (Additive Migration)
-- ------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS public.recommendation_events (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  model_version_id UUID REFERENCES public.model_versions(id) ON DELETE SET NULL,
  tmdb_id INT NOT NULL,
  media_type TEXT NOT NULL CHECK (media_type IN ('movie', 'tv')),
  event_type TEXT NOT NULL CHECK (
    event_type IN (
      'impression',
      'click',
      'trailer_play',
      'mark_seen',
      'like',
      'dislike',
      'watchlist_add',
      'watchlist_remove',
      'dismiss'
    )
  ),
  rank_position INT CHECK (rank_position IS NULL OR rank_position >= 1),
  content_similarity_score NUMERIC(6,5),
  collaborative_score NUMERIC(8,5),
  quality_score NUMERIC(5,4),
  hybrid_score NUMERIC(6,5),
  match_percentage INT CHECK (match_percentage IS NULL OR (match_percentage BETWEEN 0 AND 100)),
  scoring_mode TEXT NOT NULL DEFAULT 'content_only_fallback' CHECK (
    scoring_mode IN ('hybrid_cf_cb', 'content_only_fallback', 'cold_start_bayesian')
  ),
  context_filters JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_recommendation_events_user_created
  ON public.recommendation_events (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_recommendation_events_media_event
  ON public.recommendation_events (tmdb_id, media_type, event_type);

CREATE INDEX IF NOT EXISTS idx_recommendation_events_model_version
  ON public.recommendation_events (model_version_id, created_at DESC);

ALTER TABLE public.recommendation_events ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "recommendation_events_select_own" ON public.recommendation_events;
CREATE POLICY "recommendation_events_select_own"
  ON public.recommendation_events
  FOR SELECT
  USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "recommendation_events_insert_own" ON public.recommendation_events;
CREATE POLICY "recommendation_events_insert_own"
  ON public.recommendation_events
  FOR INSERT
  WITH CHECK (auth.uid() = user_id);

-- Append-only telemetry: intentionally drop any client-side DELETE policy.
-- Full account deletion cascades automatically via user_id ON DELETE CASCADE.
DROP POLICY IF EXISTS "recommendation_events_delete_own" ON public.recommendation_events;

GRANT SELECT, INSERT
  ON TABLE public.recommendation_events TO authenticated;
