-- ==============================================================================
-- DESTRUCTIVE ROLLBACK SCRIPT — DEVELOPMENT & STAGING TEARDOWN ONLY
-- ==============================================================================
-- WARNING:
-- - Executing this file PERMANENTLY DESTROYS ALL CineMind application tables,
--   user profiles, seen watch histories, watchlists, append-only telemetry
--   (`recommendation_events`), and `model_versions` registry rows.
-- - NEVER execute this in production or against any database holding live users
--   or analytics telemetry; production issues should be resolved using
--   forward-fix migrations or point-in-time database backups/snapshots.
-- - Explicit operator review is required before executing any statement below.
-- - Preserves Supabase-managed `auth.users` and `pgcrypto` extension.
-- ==============================================================================

BEGIN;

-- 1. Auth hook trigger & provisioning function
DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
DROP FUNCTION IF EXISTS public.handle_new_user();

-- 2. Dependent telemetry referencing `public.model_versions` and `auth.users`
DROP TABLE IF EXISTS public.recommendation_events;

-- 3. Model-version activation RPC & safe projection view referencing `public.model_versions`
DROP FUNCTION IF EXISTS public.activate_model_version(TEXT);
DROP VIEW IF EXISTS public.public_model_versions;

-- 4. Base ML model registry table & its trigger
DROP TRIGGER IF EXISTS set_model_versions_updated_at ON public.model_versions;
DROP TABLE IF EXISTS public.model_versions;

-- 5. User library tables
DROP TABLE IF EXISTS public.watchlist;
DROP TABLE IF EXISTS public.seen_movies;

-- 6. User profiles table & its trigger
DROP TRIGGER IF EXISTS set_profiles_updated_at ON public.profiles;
DROP TABLE IF EXISTS public.profiles;

-- 7. Shared trigger helper (dropped after all dependent triggers & tables)
DROP FUNCTION IF EXISTS public.set_updated_at();

COMMIT;
