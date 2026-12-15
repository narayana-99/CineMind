# CineMind Supabase Schema, Migrations & Rollback Guide

This directory holds the SQL schema artifacts for CineMind. **No live Supabase project or remote database has been connected or baselined yet.**

## 1. Files in This Directory

- `schema.sql`: Canonical single-file bootstrap script for initializing a brand-new Supabase PostgreSQL database via the Dashboard SQL Editor.
- `migrations/20261213192000_initial_schema.sql`: Initial timestamped migration baseline matching `schema.sql` 1:1 for future Supabase CLI (`supabase db push`) workflows.
- `rollback.dev.sql`: **Destructive** dependency-ordered teardown script intended **strictly for disposable development/staging resets** after explicit operator review.

## 2. Bootstrap vs. Migration Baseline Relationship

1. **Choose one deployment path on a fresh database**:
   - **SQL Editor bootstrap path**: Run `supabase/schema.sql` once on an empty project. If you later adopt Supabase CLI migrations on that same project, record the baseline rather than re-running `20261213192000_initial_schema.sql` unbaselined (`supabase migration repair --status applied 20261213192000`).
   - **Supabase CLI migration path**: On a brand-new project with no prior SQL executed, apply `supabase/migrations/20261213192000_initial_schema.sql` cleanly as the first migration.
2. **Repeatability Limits of `schema.sql`**:
   - Although `schema.sql` uses `IF NOT EXISTS`, `CREATE OR REPLACE`, and `DROP ... IF EXISTS`, it is **not** a universal schema-diff engine:
     - `CREATE TABLE IF NOT EXISTS` does not add or alter columns on pre-existing tables.
     - `CREATE OR REPLACE VIEW public.public_model_versions` fails if existing column names/types/order are incompatibly changed without `DROP VIEW`.
     - Re-running `DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users` requires elevated `auth.users` trigger privileges and briefly drops/recreates the trigger outside an explicit transaction block.
   - Always treat `schema.sql` as the initial bootstrap (and use additive timestamped migrations for future schema changes).

## 3. Security Model Notes Verified Against Source

- `public.set_updated_at()` sets `SET search_path = public` explicitly while preserving `RETURNS TRIGGER` behavior for `set_profiles_updated_at` and `set_model_versions_updated_at`.
- `public.profiles` enables RLS with `SELECT`, `INSERT`, and `UPDATE` policies (`auth.uid() = id`) and intentionally defines **no `DELETE` policy**:
  - Anonymous users cannot read, insert, update, or delete profiles.
  - Authenticated users cannot delete their own `profiles` row directly via PostgREST (`DELETE` blocked by RLS default-deny).
  - Account deletion occurs through Supabase Auth (`auth.users` removal), cascading cleanly via `ON DELETE CASCADE` to `profiles`, `seen_movies`, `watchlist`, and `recommendation_events`.
- `public.recommendation_events` allows `SELECT` and `INSERT` (`auth.uid() = user_id`) with no `UPDATE` or `DELETE` policy (append-only telemetry).
- `public.model_versions` revokes all access from `anon` and `authenticated`; `public.public_model_versions` exposes only non-sensitive metadata (`id`, `version_tag`, `algorithm`, `framework`, `is_active`, `trained_at`); `public.activate_model_version(TEXT)` uses `pg_advisory_xact_lock`, `FOR UPDATE`, fixed `search_path`, and `service_role`-only execution.

## 4. Rollback Plan & Production Guidance

- `rollback.dev.sql` drops objects in strict reverse dependency order:
  1. `on_auth_user_created` trigger & `handle_new_user()`
  2. `recommendation_events` (depends on `model_versions` and `auth.users`)
  3. `activate_model_version(TEXT)` RPC & `public_model_versions` view (both depend on `model_versions`)
  4. `set_model_versions_updated_at` trigger & `model_versions`
  5. `watchlist` and `seen_movies`
  6. `set_profiles_updated_at` trigger & `profiles`
  7. `set_updated_at()` helper function (last, after all triggers are dropped)
- **Production Rule**: Never run destructive `DROP TABLE` rollbacks on production databases containing user accounts, watch histories, or `recommendation_events` telemetry. Use forward-fix migrations and point-in-time backups/snapshots instead.
