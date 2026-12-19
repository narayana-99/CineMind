# CineMind

Global Movie and TV/Web-Series Discovery & Hybrid Recommendation Platform built with Next.js App Router, strict TypeScript, Tailwind CSS, Supabase (PostgreSQL + Auth + RLS), TMDB API v3, and an in-process Hybrid ML Recommendation Engine.

## Implemented Architecture

| Layer | Implementation | Key Modules |
| :--- | :--- | :--- |
| **Frontend & App Router** | Next.js 16 (App Router), React 19, Tailwind CSS v4, dark cinematic UI, responsive mobile/tablet/desktop layouts | `app/page.tsx`, `app/movie/[id]/page.tsx`, `app/tv/[id]/page.tsx`, `app/library/page.tsx`, `app/auth/*`, `app/error.tsx`, `app/not-found.tsx` |
| **TMDB Catalog & Streaming** | Server-only TMDB v3 client (`TMDB_READ_ACCESS_TOKEN` Bearer auth), trending/popular/top-rated/discover, multi-search, details, trailers, and regional OTT providers (`Stream`, `Rent`, `Buy`, JustWatch links) | `lib/tmdb/client.ts`, `lib/tmdb/catalog.ts`, `lib/tmdb/search.ts`, `lib/tmdb/providers.ts`, `lib/tmdb/genres.ts`, `lib/tmdb/genre-map.ts` |
| **Hybrid ML Recommender** | In-process TypeScript content-based TF-IDF + 70/30 cross-media genre + language + Bayesian vote-count shrinkage + calibrated PyTorch BPR collaborative fold-in + deterministic cold-start fallback | `lib/ml/recommend-server.ts`, `lib/ml/recommender.ts`, `lib/ml/scoring.ts`, `lib/ml/collaborative.ts`, `lib/ml/artifacts.ts`, `lib/ml/explainer.ts` |
| **Supabase Auth, DB & RLS** | Email/Password + Google OAuth PKCE, per-user RLS isolation (`profiles`, `seen_movies`, `watchlist`, `recommendation_events`), read-only `public_model_versions` view, atomic `activate_model_version` RPC | `lib/supabase/server.ts`, `lib/supabase/client.ts`, `lib/supabase/queries.ts`, `lib/supabase/admin.ts`, `supabase/schema.sql`, `supabase/migrations/` |
| **Guest Persistence & Sync** | LocalStorage guest watchlist, seen history, preferences, and verified idempotent guest-to-cloud synchronization on sign-in | `lib/guest/library-storage.ts`, `lib/guest/sync-client.ts`, `hooks/use-user-library.ts` |
| **API Security & Rate Limits** | Strict Zod request validation, 128 KiB bounded body reads, CSRF/Origin enforcement, sliding-window rate limiter (process-local in dev, optional Upstash Redis REST in production) | `lib/api/rate-limiter.ts`, `lib/api/origin-guard.ts`, `lib/api/body-reader.ts`, `lib/api/error-mapper.ts` |

## API Routes

| Endpoint | Method(s) | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `/api/recommendations` | `POST` | Optional (BPR auth-only) | Hybrid / cold-start movie & TV recommendations with filters, sorting, and pagination |
| `/api/events` | `POST` | Authenticated | Append-only user interaction telemetry (`impression`, `click`, `trailer_play`, `mark_seen`, `like`, `dislike`, `watchlist_add`, `watchlist_remove`, `dismiss`) |
| `/api/library/profile` | `GET`, `PATCH` | Authenticated | Read and update taste preferences (`preferredGenres`, `preferredLanguages`, `region`, `onboardingCompleted`) |
| `/api/library/seen` | `GET`, `POST`, `DELETE` | Authenticated | Paginated seen history & feedback (`like`, `neutral`, `dislike`) |
| `/api/library/watchlist` | `GET`, `POST`, `DELETE` | Authenticated | Paginated watchlist CRUD |
| `/api/library/sync` | `POST` | Authenticated | Idempotent guest-to-cloud library merge |
| `/api/tmdb/search` | `GET` | Public (rate-limited) | TMDB `movie`, `tv`, and `multi` search |
| `/api/tmdb/details` | `GET` | Public (rate-limited) | Movie or TV details, cast, trailer, similar titles, and regional providers |
| `/api/tmdb/genres` | `GET` | Public (rate-limited) | Movie, TV, or unified canonical genre options |
| `/api/tmdb/providers` | `GET` | Public (rate-limited) | Regional watch-provider availability (`IN`, `US`, `GB`, `CA`, `AU`, `JP`, `KR`) |
| `/api/tmdb/discovery/discover` | `GET` | Public (rate-limited) | Direct filtered & sorted TMDB `/discover` proxy |
| `/auth/callback` | `GET` | Public | Server-side Supabase OAuth PKCE code exchange |

## Hybrid ML Pipeline

- **Catalog Separation:** TMDB provides the global movie & TV discovery catalog; MovieLens 25M is used strictly for offline BPR collaborative filtering training. Newly released or unmapped TMDB titles remain eligible via content-based TF-IDF, genre, language, and Bayesian quality scoring.
- **Offline Training & Artifact Bundles (`ml/`):**
  - `ml/data/artifacts/bpr-ml25m-v1.1.0/`: 64-dim PyTorch BPR item embeddings (`51,203` mapped items) + `25,000`-term TMDB-enriched TF-IDF vocabulary (`manifest.json`, `item_index.json`, `item_factors.bin`, `tfidf_vocab.json`), SHA-256 verified at runtime by `lib/ml/artifacts.ts`.
  - `ml/data/artifacts/bpr-ml25m-v1.0.0/`: Frozen baseline rollback bundle (`7,366`-term vocabulary).
  - **Production Deployment Options (do not commit to Git):**
    - Persistent Node / Docker host: mount artifacts read-only and set `ML_ARTIFACTS_DIR=/app/ml/data/artifacts`.
    - Serverless / Vercel: store the bundle in object storage (e.g., S3, R2, or Vercel Blob), fetch to a readable local path during startup, or omit `ML_ARTIFACTS_DIR` to serve content-based recommendations directly.
  - **Graceful Fallback:** If `ML_ARTIFACTS_DIR` is unset or an artifact fails verification, CineMind never crashes and automatically degrades to content-based (`content_only_fallback`) and Bayesian cold-start (`cold_start_bayesian`) recommendations.

## Local Setup

1. Install Node.js dependencies:
   ```bash
   npm install
   ```
2. Configure `.env.local` from `.env.example` (never commit `.env.local`).
3. Apply `supabase/schema.sql` (or `supabase/migrations/20261213192000_initial_schema.sql`) to your Supabase project.
4. Run checks and start the dev server:
   ```bash
   npm run typecheck
   npm run lint
   npm test
   npm run dev
   ```

## Environment Variables (Names Only)

Never commit secret values or expose server-only variables with `NEXT_PUBLIC_`.

| Variable | Scope | Required for Beta | Purpose |
| :--- | :--- | :--- | :--- |
| `NEXT_PUBLIC_SUPABASE_URL` | Public / SSR | Yes (for Auth/Cloud Sync) | Supabase project URL |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Public / SSR | Yes (for Auth/Cloud Sync) | Supabase publishable anon key (enforces RLS) |
| `NEXT_PUBLIC_SITE_URL` | Public / SSR | Yes | Canonical deployed origin (e.g. `https://your-app.vercel.app`) for OAuth redirects |
| `TMDB_READ_ACCESS_TOKEN` | Server-only | Yes | TMDB API v3 Bearer Read Access Token |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-only | Admin CLI only | Reserved strictly for `scripts/ml-admin.mjs` model publishing (not needed for normal user traffic) |
| `ML_ARTIFACTS_DIR` | Server-only | Optional | Local/server path to versioned ML artifact root (`ml/data/artifacts`); omit to run content-based/cold-start only |
| `ALLOWED_APP_ORIGINS` | Server-only | Recommended | Comma-separated canonical origins for CSRF & OAuth redirect validation |
| `ENFORCE_PRODUCTION_ORIGINS` | Server-only | Recommended (`true`) | Fails closed when production origins are unconfigured |
| `UPSTASH_REDIS_REST_URL` | Server-only | Recommended for multi-instance | Upstash Redis REST URL for distributed rate limiting |
| `UPSTASH_REDIS_REST_TOKEN` | Server-only | Recommended for multi-instance | Upstash Redis REST Bearer token |
| `RATE_LIMIT_STORE_REQUIRED` | Server-only | Optional (`false` single-node, `true` serverless) | Fails closed if distributed rate-limit store is unconfigured |
| `RATE_LIMIT_FAIL_OPEN` | Server-only | Optional (`false`) | Keep `false` unless explicitly opting into fail-open during Redis outages |
| `RATE_LIMIT_SALT` | Server-only | Recommended | Secret HMAC salt for rate-limit keys across instances |
| `RATE_LIMIT_TRUST_PROXY` | Server-only | Recommended (`vercel` / `cloudflare` / `reverse_proxy`) | Trusted proxy mode for guest IP extraction |
| `RATE_LIMIT_TRUSTED_PROXY_COUNT` | Server-only | Optional (`1`) | Right-hand trusted proxy hop count (`1..10`) |

## Free-Tier Public Beta Deployment Checklist

1. **Dedicated Supabase Free-Tier Project:**
   - Provision a separate Supabase project for beta/production (do not reuse development test data).
   - Run `supabase/migrations/20261213192000_initial_schema.sql` in SQL Editor.
   - Configure Supabase Auth **Site URL** and **Redirect URLs** (`https://<your-domain>/auth/callback`), plus Google OAuth credentials if enabled.
2. **Distributed Rate Limiting (Recommended on Serverless Free Tier):**
   - Create a free Upstash Redis database and set `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, `RATE_LIMIT_SALT`, and `RATE_LIMIT_TRUST_PROXY=vercel` (or matching proxy mode).
   - If running on a single Node container, in-memory sliding-window limiting works out of the box with `RATE_LIMIT_STORE_REQUIRED=false`.
3. **Hosting & Environment Configuration (e.g., Vercel Hobby / Free Node Host):**
   - Set `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `NEXT_PUBLIC_SITE_URL`, `TMDB_READ_ACCESS_TOKEN`, `ALLOWED_APP_ORIGINS`, and `ENFORCE_PRODUCTION_ORIGINS=true`.
   - Leave `ML_ARTIFACTS_DIR` unset on serverless unless bundling `ml/data/artifacts` (~17 MB for `v1.1.0`) or deploying on a persistent Node/Docker host; if enabling BPR, register & activate `bpr-ml25m-v1.1.0` via `scripts/ml-admin.mjs`.
4. **Post-Deploy Beta Smoke Verification:**
   - Load `/` in guest mode (Hero, Trending, Popular, Search, Filters, Sorting, Pagination).
   - Visit `/movie/157336` and `/tv/1396` (Details, Trailer, Regional Watch Providers & outbound links).
   - Sign up / sign in, save onboarding preferences, add watchlist & seen/like items, refresh `/library`, and verify guest-to-cloud sync and logout.
