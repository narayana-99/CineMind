import "server-only";

import crypto from "node:crypto";
import { isIP } from "node:net";
import { getServerEnv, type TrustedProxyMode } from "@/lib/env.server";

export type RateLimitTier = "authenticated" | "guest";

export type RateLimitFailureMode = "fail_closed" | "fail_open";

export interface RateLimitTierPolicy {
  readonly maxRequests: number;
  readonly windowMs: number;
}

export interface SlidingWindowRateLimiterOptions {
  readonly authenticated?: RateLimitTierPolicy;
  readonly guest?: RateLimitTierPolicy;
  readonly maxKeys?: number;
  readonly namespace?: string;
  readonly now?: () => number;
}

export interface RateLimitDecision {
  readonly allowed: boolean;
  readonly tier: RateLimitTier;
  readonly key: string;
  readonly limit: number;
  readonly remaining: number;
  readonly resetAtMs: number;
  readonly retryAfterSeconds: number;
}

export interface RateLimitStore {
  consume(
    key: string,
    tier: RateLimitTier,
  ): RateLimitDecision | Promise<RateLimitDecision>;
  clear?(): void;
}

export interface EndpointRateLimiter extends RateLimitStore {
  consume(
    key: string,
    tier: RateLimitTier,
  ): RateLimitDecision | Promise<RateLimitDecision>;
  clear(): void;
}

export interface RateLimitIdentityInput {
  readonly authenticatedUserId: string | null;
  readonly remoteIp?: string | null;
  readonly headers?: Headers | Readonly<Record<string, string | undefined>>;
  /**
   * Explicit override for proxy header trust:
   * - `true` enables `reverse_proxy` mode using rightmost `X-Forwarded-For` hops
   * - `false` forces untrusted mode (ignores forwarding headers)
   * - `undefined` defers to server runtime config (`RATE_LIMIT_TRUST_PROXY`)
   */
  readonly trustProxyHeaders?: boolean;
  readonly trustedProxyMode?: TrustedProxyMode;
  readonly trustedProxyCount?: number;
  readonly salt?: string;
}

export interface ResolvedRateLimitIdentity {
  readonly tier: RateLimitTier;
  readonly key: string;
}

export interface UpstashRedisRateLimiterOptions {
  readonly url: string;
  readonly token: string;
  readonly namespace?: string;
  readonly authenticated?: RateLimitTierPolicy;
  readonly guest?: RateLimitTierPolicy;
  readonly timeoutMs?: number;
  readonly failureMode?: RateLimitFailureMode;
  readonly fetchFn?: typeof fetch;
  readonly now?: () => number;
  readonly logger?: (
    message: string,
    details: Readonly<Record<string, unknown>>,
  ) => void;
}

export interface EndpointRateLimiterOptions {
  readonly namespace: string;
  readonly authenticated?: RateLimitTierPolicy;
  readonly guest?: RateLimitTierPolicy;
  readonly maxKeys?: number;
  readonly timeoutMs?: number;
  readonly now?: () => number;
}

export class RateLimitBackendUnavailableError extends Error {
  public readonly code = "RATE_LIMIT_UNAVAILABLE";

  public constructor(
    message = "Rate limiting protection is temporarily unavailable. Please retry shortly.",
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "RateLimitBackendUnavailableError";
  }
}

export const DEFAULT_AUTHENTICATED_POLICY: RateLimitTierPolicy = {
  maxRequests: 60,
  windowMs: 60_000,
};

export const DEFAULT_GUEST_POLICY: RateLimitTierPolicy = {
  maxRequests: 20,
  windowMs: 60_000,
};

export const DEFAULT_MAX_LIMITER_KEYS = 10_000;
const DEFAULT_UPSTASH_TIMEOUT_MS = 2_000;
const MAX_FORWARDED_HOPS = 32;

const PROCESS_EPHEMERAL_SALT = crypto.randomBytes(32).toString("hex");
let hasWarnedMissingProductionStore = false;
let hasWarnedMissingProductionProxy = false;

const SLIDING_WINDOW_LUA = `
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
local cutoff = now - window
redis.call("ZREMRANGEBYSCORE", key, "-inf", cutoff)
local count = redis.call("ZCARD", key)
if count < limit then
  redis.call("ZADD", key, now, member)
  redis.call("PEXPIRE", key, window)
  return {1, limit - count - 1, 0}
end
local earliest = redis.call("ZRANGE", key, 0, 0, "WITHSCORES")
local retryAfterSec = math.ceil(window / 1000)
if earliest[2] ~= nil then
  local resetMs = tonumber(earliest[2]) + window - now
  retryAfterSec = math.max(1, math.ceil(resetMs / 1000))
end
redis.call("PEXPIRE", key, window)
return {0, 0, retryAfterSec}
`.trim();

interface BucketState {
  readonly tier: RateLimitTier;
  readonly timestamps: number[];
  lastSeenAtMs: number;
}

function getEffectiveRateLimitSalt(overrideSalt?: string): string {
  if (overrideSalt && overrideSalt.length > 0) {
    return overrideSalt;
  }
  return getServerEnv().rateLimitSalt ?? PROCESS_EPHEMERAL_SALT;
}

function hashIdentifier(value: string, overrideSalt?: string): string {
  return crypto
    .createHmac("sha256", getEffectiveRateLimitSalt(overrideSalt))
    .update(value)
    .digest("hex")
    .slice(0, 24);
}

function readHeaderValue(
  headers:
    | Headers
    | Readonly<Record<string, string | undefined>>
    | undefined,
  headerName: string,
): string | undefined {
  if (!headers) {
    return undefined;
  }
  if (headers instanceof Headers) {
    return headers.get(headerName) ?? undefined;
  }
  const lowerTarget = headerName.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === lowerTarget) {
      return v;
    }
  }
  return undefined;
}

/**
 * Validates and canonicalizes IPv4/IPv6 client addresses while rejecting malformed strings,
 * control characters, header stuffing, and IPv4-mapped IPv6 bypass variants.
 */
export function normalizeIpAddress(raw: string | null | undefined): string | null {
  if (!raw) {
    return null;
  }
  const trimmed = raw.trim();
  if (
    trimmed.length === 0 ||
    trimmed.length > 64 ||
    /[\s,\r\n\0]/.test(trimmed)
  ) {
    return null;
  }

  let candidate = trimmed;
  if (candidate.startsWith("[")) {
    const closingIdx = candidate.indexOf("]");
    if (closingIdx <= 1) {
      return null;
    }
    const portSuffix = candidate.slice(closingIdx + 1);
    if (portSuffix.length > 0 && !/^:\d{1,5}$/.test(portSuffix)) {
      return null;
    }
    candidate = candidate.slice(1, closingIdx);
  } else {
    const ipv4WithPort = /^(\d{1,3}(?:\.\d{1,3}){3}):(\d{1,5})$/.exec(
      candidate,
    );
    if (ipv4WithPort) {
      candidate = ipv4WithPort[1]!;
    }
  }

  const version = isIP(candidate);
  if (version === 0) {
    return null;
  }

  const lower = candidate.toLowerCase();
  if (lower.startsWith("::ffff:")) {
    const v4Candidate = lower.slice("::ffff:".length);
    if (isIP(v4Candidate) === 4) {
      return v4Candidate;
    }
  }

  return lower;
}

function extractRightmostForwardedIp(
  headerValue: string | undefined,
  trustedProxyCount: number,
): string | null {
  if (!headerValue) {
    return null;
  }
  const rawParts = headerValue.split(",");
  if (rawParts.length === 0 || rawParts.length > MAX_FORWARDED_HOPS) {
    return null;
  }

  const count = Math.max(1, Math.min(10, Math.floor(trustedProxyCount)));
  if (rawParts.length < count) {
    return null;
  }

  // Validate the target client hop and every proxy-appended hop to its right.
  const targetIndex = rawParts.length - count;
  for (let i = rawParts.length - 1; i >= targetIndex; i--) {
    const normalized = normalizeIpAddress(rawParts[i]);
    if (!normalized) {
      return null;
    }
    if (i === targetIndex) {
      return normalized;
    }
  }

  return null;
}

/**
 * Extracts client IP strictly according to an explicit server-configured proxy mode.
 * Never trusts forwarding headers when mode is `"none"`, and reads `X-Forwarded-For`
 * from the right so client-injected leftmost hops cannot spoof rate-limit buckets.
 */
export function extractTrustedProxyClientIp(
  headers:
    | Headers
    | Readonly<Record<string, string | undefined>>
    | undefined,
  options: {
    readonly mode: TrustedProxyMode;
    readonly trustedProxyCount?: number;
  },
): string | null {
  const count = options.trustedProxyCount ?? 1;

  switch (options.mode) {
    case "none":
      return null;
    case "cloudflare":
      return normalizeIpAddress(readHeaderValue(headers, "cf-connecting-ip"));
    case "vercel":
      return (
        extractRightmostForwardedIp(
          readHeaderValue(headers, "x-vercel-forwarded-for"),
          count,
        ) ?? normalizeIpAddress(readHeaderValue(headers, "x-real-ip"))
      );
    case "real_ip":
      return normalizeIpAddress(readHeaderValue(headers, "x-real-ip"));
    case "reverse_proxy":
      return extractRightmostForwardedIp(
        readHeaderValue(headers, "x-forwarded-for"),
        count,
      );
    default:
      return null;
  }
}

function maybeWarnProductionAnonymousFallback(mode: TrustedProxyMode): void {
  if (
    process.env.NODE_ENV === "production" &&
    mode === "none" &&
    !hasWarnedMissingProductionProxy
  ) {
    hasWarnedMissingProductionProxy = true;
    console.warn(
      "[cinemind:rate-limit] Guest request resolved to shared anonymous bucket because RATE_LIMIT_TRUST_PROXY is disabled and no direct remoteIp was provided.",
    );
  }
}

/**
 * Resolves a rate-limit identity key guaranteed never to mix guest and authenticated traffic:
 * - Authenticated callers use a salted HMAC of their verified Supabase user UUID (`auth:...`).
 * - Guests use a salted HMAC of their validated direct or trusted-proxy client IP (`guest:ip:...`).
 * - Proxy forwarding headers are ignored unless trusted proxy handling is explicitly enabled.
 */
export function resolveRateLimitIdentity(
  input: RateLimitIdentityInput,
): ResolvedRateLimitIdentity {
  if (input.authenticatedUserId && input.authenticatedUserId.trim().length > 0) {
    return {
      tier: "authenticated",
      key: `auth:${hashIdentifier(input.authenticatedUserId.trim(), input.salt)}`,
    };
  }

  const serverEnv = getServerEnv();
  const effectiveMode: TrustedProxyMode =
    input.trustedProxyMode ??
    (input.trustProxyHeaders === false
      ? "none"
      : input.trustProxyHeaders === true
        ? "reverse_proxy"
        : serverEnv.rateLimitTrustProxy);
  const effectiveProxyCount =
    input.trustedProxyCount ?? serverEnv.rateLimitTrustedProxyCount;

  const directIp = normalizeIpAddress(input.remoteIp);
  const trustedProxyIp =
    effectiveMode !== "none"
      ? extractTrustedProxyClientIp(input.headers, {
          mode: effectiveMode,
          trustedProxyCount: effectiveProxyCount,
        })
      : null;
  const resolvedIp = directIp ?? trustedProxyIp;

  if (!resolvedIp) {
    maybeWarnProductionAnonymousFallback(effectiveMode);
    return {
      tier: "guest",
      key: "guest:anonymous",
    };
  }

  return {
    tier: "guest",
    key: `guest:ip:${hashIdentifier(resolvedIp, input.salt)}`,
  };
}

/**
 * Bounded single-process sliding-window rate limiter intended for local development,
 * automated tests, and explicitly single-instance environments.
 * Multi-instance production deployments should configure an external Redis/Upstash
 * store implementing `RateLimitStore`.
 */
export class SlidingWindowRateLimiter implements RateLimitStore {
  private readonly policies: Record<RateLimitTier, RateLimitTierPolicy>;
  private readonly maxKeys: number;
  private readonly namespace: string;
  private readonly now: () => number;
  private readonly buckets = new Map<string, BucketState>();

  public constructor(options: SlidingWindowRateLimiterOptions = {}) {
    this.policies = {
      authenticated: options.authenticated ?? DEFAULT_AUTHENTICATED_POLICY,
      guest: options.guest ?? DEFAULT_GUEST_POLICY,
    };
    this.maxKeys = Math.max(
      1,
      Math.floor(options.maxKeys ?? DEFAULT_MAX_LIMITER_KEYS),
    );
    this.namespace = options.namespace ?? "default";
    this.now = options.now ?? (() => Date.now());
  }

  public get size(): number {
    return this.buckets.size;
  }

  public get scopeNamespace(): string {
    return this.namespace;
  }

  public clear(): void {
    this.buckets.clear();
  }

  private pruneExpiredEntries(currentMs: number): void {
    for (const [bucketKey, bucket] of this.buckets.entries()) {
      const policy = this.policies[bucket.tier];
      const windowStart = currentMs - policy.windowMs;
      while (
        bucket.timestamps.length > 0 &&
        bucket.timestamps[0]! <= windowStart
      ) {
        bucket.timestamps.shift();
      }
      if (bucket.timestamps.length === 0) {
        this.buckets.delete(bucketKey);
      }
    }
  }

  /**
   * Performs atomic single-process sliding-window check and consumption.
   */
  public consume(key: string, tier: RateLimitTier): RateLimitDecision {
    const currentMs = this.now();
    const policy = this.policies[tier];
    const windowStart = currentMs - policy.windowMs;

    let bucket = this.buckets.get(key);
    if (bucket) {
      while (
        bucket.timestamps.length > 0 &&
        bucket.timestamps[0]! <= windowStart
      ) {
        bucket.timestamps.shift();
      }
      this.buckets.delete(key);
      this.buckets.set(key, bucket);
    } else {
      if (this.buckets.size >= this.maxKeys) {
        this.pruneExpiredEntries(currentMs);
      }
      while (this.buckets.size >= this.maxKeys) {
        const oldestKey = this.buckets.keys().next().value;
        if (oldestKey === undefined) {
          break;
        }
        this.buckets.delete(oldestKey);
      }
      bucket = {
        tier,
        timestamps: [],
        lastSeenAtMs: currentMs,
      };
      this.buckets.set(key, bucket);
    }

    bucket.lastSeenAtMs = currentMs;

    if (bucket.timestamps.length >= policy.maxRequests) {
      const oldestInWindow = bucket.timestamps[0] ?? currentMs;
      const resetAtMs = oldestInWindow + policy.windowMs;
      const retryAfterSeconds = Math.max(
        1,
        Math.ceil((resetAtMs - currentMs) / 1_000),
      );

      return {
        allowed: false,
        tier,
        key,
        limit: policy.maxRequests,
        remaining: 0,
        resetAtMs,
        retryAfterSeconds,
      };
    }

    bucket.timestamps.push(currentMs);
    const oldestActive = bucket.timestamps[0] ?? currentMs;
    const resetAtMs = oldestActive + policy.windowMs;

    return {
      allowed: true,
      tier,
      key,
      limit: policy.maxRequests,
      remaining: Math.max(0, policy.maxRequests - bucket.timestamps.length),
      resetAtMs,
      retryAfterSeconds: 0,
    };
  }
}

/**
 * Dependency-free distributed sliding-window rate limiter backed by a Redis/Upstash
 * HTTP REST API executing a single atomic sorted-set Lua script (`EVAL`) per request.
 */
export class UpstashRedisRateLimiter implements RateLimitStore {
  private readonly endpointUrl: string;
  private readonly bearerToken: string;
  private readonly namespace: string;
  private readonly policies: Record<RateLimitTier, RateLimitTierPolicy>;
  private readonly timeoutMs: number;
  private readonly failureMode: RateLimitFailureMode;
  private readonly fetchFn: typeof fetch;
  private readonly now: () => number;
  private readonly logger: (
    message: string,
    details: Readonly<Record<string, unknown>>,
  ) => void;

  public constructor(options: UpstashRedisRateLimiterOptions) {
    this.endpointUrl = options.url.replace(/\/+$/, "");
    this.bearerToken = options.token;
    this.namespace = options.namespace ?? "default";
    this.policies = {
      authenticated: options.authenticated ?? DEFAULT_AUTHENTICATED_POLICY,
      guest: options.guest ?? DEFAULT_GUEST_POLICY,
    };
    this.timeoutMs = Math.max(
      250,
      Math.min(10_000, Math.floor(options.timeoutMs ?? DEFAULT_UPSTASH_TIMEOUT_MS)),
    );
    this.failureMode = options.failureMode ?? "fail_closed";
    this.fetchFn = options.fetchFn ?? fetch;
    this.now = options.now ?? (() => Date.now());
    this.logger =
      options.logger ??
      ((msg, details) => console.error(msg, details));
  }

  public async consume(
    key: string,
    tier: RateLimitTier,
  ): Promise<RateLimitDecision> {
    const policy = this.policies[tier];
    const currentMs = this.now();
    const scopedKey = `cinemind:rl:${this.namespace}:${key}`;
    const memberToken = `${currentMs}-${crypto.randomUUID()}`;

    try {
      const response = await this.fetchFn(this.endpointUrl, {
        method: "POST",
        cache: "no-store",
        headers: {
          Authorization: `Bearer ${this.bearerToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify([
          "EVAL",
          SLIDING_WINDOW_LUA,
          "1",
          scopedKey,
          String(currentMs),
          String(policy.windowMs),
          String(policy.maxRequests),
          memberToken,
        ]),
        signal: AbortSignal.timeout(this.timeoutMs),
      });

      if (!response.ok) {
        throw new RateLimitBackendUnavailableError(
          `Distributed rate-limit backend returned HTTP ${response.status}.`,
        );
      }

      const payload = (await response.json()) as {
        readonly result?: unknown;
        readonly error?: unknown;
      };

      if (payload.error !== undefined && payload.error !== null) {
        throw new RateLimitBackendUnavailableError(
          "Distributed rate-limit backend reported an execution error.",
        );
      }

      if (
        !Array.isArray(payload.result) ||
        payload.result.length < 3 ||
        typeof payload.result[0] !== "number" ||
        typeof payload.result[1] !== "number" ||
        typeof payload.result[2] !== "number"
      ) {
        throw new RateLimitBackendUnavailableError(
          "Distributed rate-limit backend returned an invalid decision tuple.",
        );
      }

      const allowed = payload.result[0] === 1;
      const remaining = Math.max(0, Math.floor(payload.result[1]));
      const retryAfterSeconds = allowed
        ? 0
        : Math.max(1, Math.ceil(payload.result[2]));

      return {
        allowed,
        tier,
        key,
        limit: policy.maxRequests,
        remaining,
        resetAtMs: allowed
          ? currentMs + policy.windowMs
          : currentMs + retryAfterSeconds * 1_000,
        retryAfterSeconds,
      };
    } catch (error) {
      const reason =
        error instanceof RateLimitBackendUnavailableError
          ? error.message
          : error instanceof Error
            ? error.name
            : "UnknownError";

      if (this.failureMode === "fail_open") {
        this.logger("[cinemind:rate-limit] Distributed store unavailable; fail_open enabled.", {
          namespace: this.namespace,
          tier,
          reason,
        });
        return {
          allowed: true,
          tier,
          key,
          limit: policy.maxRequests,
          remaining: 0,
          resetAtMs: currentMs + policy.windowMs,
          retryAfterSeconds: 0,
        };
      }

      this.logger("[cinemind:rate-limit] Distributed store unavailable; failing closed.", {
        namespace: this.namespace,
        tier,
        reason,
      });

      if (error instanceof RateLimitBackendUnavailableError) {
        throw error;
      }
      throw new RateLimitBackendUnavailableError(
        "Rate limiting protection is temporarily unavailable. Please retry shortly.",
        { cause: error },
      );
    }
  }
}

/**
 * Runtime-adaptive endpoint rate limiter:
 * - Uses `UpstashRedisRateLimiter` whenever `UPSTASH_REDIS_REST_URL` and
 *   `UPSTASH_REDIS_REST_TOKEN` are configured.
 * - Throws `RateLimitBackendUnavailableError` (HTTP 503) if `RATE_LIMIT_STORE_REQUIRED=true`
 *   and distributed credentials are absent.
 * - Falls back to bounded in-memory `SlidingWindowRateLimiter` in local dev/tests.
 */
export function createEndpointRateLimiter(
  options: EndpointRateLimiterOptions,
): EndpointRateLimiter {
  const localLimiter = new SlidingWindowRateLimiter(options);
  let cachedRedisKey: string | null = null;
  let cachedRedisLimiter: UpstashRedisRateLimiter | null = null;

  return {
    clear(): void {
      localLimiter.clear();
    },
    consume(key: string, tier: RateLimitTier) {
      const serverEnv = getServerEnv();
      const failureMode: RateLimitFailureMode = serverEnv.rateLimitFailOpen
        ? "fail_open"
        : "fail_closed";

      if (serverEnv.upstashRedisRestUrl && serverEnv.upstashRedisRestToken) {
        const cacheSignature = `${serverEnv.upstashRedisRestUrl}|${serverEnv.upstashRedisRestToken}|${failureMode}`;
        if (cachedRedisLimiter === null || cachedRedisKey !== cacheSignature) {
          cachedRedisKey = cacheSignature;
          cachedRedisLimiter = new UpstashRedisRateLimiter({
            url: serverEnv.upstashRedisRestUrl,
            token: serverEnv.upstashRedisRestToken,
            namespace: options.namespace,
            authenticated: options.authenticated,
            guest: options.guest,
            timeoutMs: options.timeoutMs,
            failureMode,
            now: options.now,
          });
        }
        return cachedRedisLimiter.consume(key, tier);
      }

      if (serverEnv.rateLimitStoreRequired) {
        throw new RateLimitBackendUnavailableError(
          "Distributed rate-limit store is required in this environment but is not configured.",
        );
      }

      if (
        process.env.NODE_ENV === "production" &&
        !hasWarnedMissingProductionStore
      ) {
        hasWarnedMissingProductionStore = true;
        console.warn(
          "[cinemind:rate-limit] Running in-memory process-local SlidingWindowRateLimiter without UPSTASH_REDIS_REST_URL/UPSTASH_REDIS_REST_TOKEN. Configure a distributed store before multi-instance deployment.",
        );
      }

      return localLimiter.consume(key, tier);
    },
  };
}

export const defaultRecommendationRateLimiter = createEndpointRateLimiter({
  namespace: "recommendations",
});
