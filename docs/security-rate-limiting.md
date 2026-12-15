# CineMind Rate Limiting, Proxy Trust, and Origin Security Architecture

This document defines the multi-user security architecture implemented across CineMind's Next.js App Router API routes and authentication flows (`lib/api/rate-limiter.ts`, `lib/api/origin-guard.ts`, `lib/api/error-mapper.ts`, `lib/env.server.ts`, and `lib/auth/callback-handler.ts`).

## 1. Rate-Limiting Architecture & Policies

All mutating and catalog API endpoints share the async `RateLimitStore` interface (`consume(key, tier)`):

| Endpoint Scope | Namespace | Authenticated Quota | Guest Quota |
| --- | --- | --- | --- |
| `POST /api/recommendations` | `recommendations` | 60 req / 60s | 20 req / 60s |
| `POST /api/events` | `events` | 120 req / 60s | N/A (`401`) |
| `GET /api/library/*` | `library_read` | 120 req / 60s | N/A (`401`) |
| `POST/PATCH/DELETE /api/library/*` | `library_write` | 60 req / 60s | N/A (`401`) |
| `POST /api/library/sync` | `library_sync` | 30 req / 60s | N/A (`401`) |
| `GET /api/tmdb/*` | `tmdb_search`, `tmdb_details`, `tmdb_genres`, `tmdb_providers` | 60 req / 60s | 20 req / 60s |

### Store Backends

1. **Distributed Store (`UpstashRedisRateLimiter`)**:
   - Enabled automatically via `createEndpointRateLimiter()` whenever both `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` are set.
   - Uses native `fetch` with `cache: "no-store"` and bounded `AbortSignal.timeout` (zero external Redis npm packages required).
   - Executes a single atomic Redis Lua sorted-set sliding-window script (`ZREMRANGEBYSCORE`, `ZCARD`, `ZADD`, `PEXPIRE`) under keys scoped by `cinemind:rl:<namespace>:<identityKey>`.
   - Failure handling defaults strictly to **`fail_closed`**, throwing `RateLimitBackendUnavailableError` (mapped by `error-mapper.ts` to HTTP `503 RATE_LIMIT_UNAVAILABLE` with `Cache-Control: private, no-store`). Opting into fail-open requires setting `RATE_LIMIT_FAIL_OPEN=true`, which still logs sanitized unavailability telemetry.
   - Set `RATE_LIMIT_STORE_REQUIRED=true` in deployed multi-instance environments so missing distributed store configuration fails explicitly with HTTP `503` instead of falling back silently.
2. **Process-Local Fallback (`SlidingWindowRateLimiter`)**:
   - Used for local development, offline unit tests, and explicitly single-instance deployments when distributed store env vars are absent and `RATE_LIMIT_STORE_REQUIRED` is `false`.
   - Bounded by LRU `maxKeys = 10,000` with expired-bucket pruning before eviction.

## 2. Guest vs. Authenticated Identity Isolation & Trusted Proxy Handling

- **Key Isolation**: Authenticated requests always key on `auth:<hmac>` derived from verified Supabase `user.id`. Guests always key on `guest:ip:<hmac>` (never colliding with `auth:`).
- **Privacy-Conscious Hashing**: Identifiers are keyed using HMAC-SHA256 (`RATE_LIMIT_SALT`, or an ephemeral CSPRNG secret when unset in dev/test) so raw IPv4/IPv6 addresses and user UUIDs are never stored in memory or Redis keys.
- **Strict IP Validation**: `normalizeIpAddress()` validates candidates via `node:net` `isIP()`, strips optional `:port` suffixes, rejects control characters/stuffing, and canonicalizes IPv4-mapped IPv6 (`::ffff:a.b.c.d` -> `a.b.c.d`).
- **Trusted Proxy Boundary (`RATE_LIMIT_TRUST_PROXY`)**:
  - `none` (default): Forwarding headers (`X-Forwarded-For`, `X-Real-IP`, `CF-Connecting-IP`, `X-Vercel-Forwarded-For`) are completely ignored so untrusted clients cannot spoof arbitrary keys.
  - `reverse_proxy`: Extracts client IP from `X-Forwarded-For` counting **`RATE_LIMIT_TRUSTED_PROXY_COUNT` hops from the right** (default `1`), ignoring spoofed leftmost hops injected by clients.
  - `cloudflare`: Extracts strictly from `CF-Connecting-IP`.
  - `vercel`: Extracts from `X-Vercel-Forwarded-For` (rightmost trusted hop) or `X-Real-IP`.
  - `real_ip`: Extracts strictly from `X-Real-IP`.

## 3. Enforcement Ordering

State-changing routes enforce checks in low-cost-first order:

1. `validateMutationOriginAndHost(request)` (`403 FORBIDDEN_ORIGIN`, zero body reads or DB calls)
2. Verified authentication resolution (`401 UNAUTHORIZED` on private routes) and identity-keyed rate-limit check (`429 RATE_LIMITED` with `Retry-After`)
3. `readBoundedJsonBody(request)` (`128 KiB` streaming limit, `415`/`413`/`400`) and strict Zod schema validation
4. Authenticated RLS queries / TMDB catalog execution

Abusive or rate-limited requests never trigger `128 KiB` JSON buffering, Zod parsing, or downstream catalog/database queries.

## 4. Production Origin & CSRF Protection

- **Server Runtime Allowlist (`ALLOWED_APP_ORIGINS`)**: Comma-separated list of normalized origins (`https://...`). When configured, it overrides the local `http://localhost:3000` default so build-time `NEXT_PUBLIC_*` fallback values never leave localhost whitelisted in production.
- **Strict Enforcement Flag (`ENFORCE_PRODUCTION_ORIGINS=true`)**: Fails closed (`403 FORBIDDEN_ORIGIN`) if neither `ALLOWED_APP_ORIGINS` nor `NEXT_PUBLIC_SITE_URL` is configured.
- **Anti-Spoofing Guarantees**: `X-Forwarded-Host`, `X-Forwarded-Proto`, and `Forwarded` are ignored by both `validateMutationOriginAndHost()` and `resolveCanonicalOriginForRedirect()` (`/auth/callback`).
- **Response Headers**: All API errors, mutations, and OAuth callback redirects emit `Cache-Control: private, no-store` and `Vary: Cookie`.
