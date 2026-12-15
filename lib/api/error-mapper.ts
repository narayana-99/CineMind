import "server-only";

import { NextResponse } from "next/server";
import { ZodError } from "zod";
import { ApiHttpError } from "@/lib/api/body-reader";
import { RateLimitBackendUnavailableError } from "@/lib/api/rate-limiter";
import { SupabaseNotConfiguredError } from "@/lib/env";
import { ServerSecretMissingError } from "@/lib/env.server";
import { RecommenderValidationError } from "@/lib/ml/recommender";
import { SupabaseAuthServiceError } from "@/lib/supabase/server";
import {
  EphemeralVocabularyForbiddenError,
  InvalidFrozenVocabularyError,
} from "@/lib/ml/vectorizer";
import {
  TmdbInvalidCredentialsError,
  TmdbMalformedResponseError,
  TmdbNotFoundError,
  TmdbRateLimitError,
  TmdbTimeoutError,
  TmdbUpstreamError,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import { GenreMappingValidationError } from "@/lib/tmdb/genre-map";
import type { ApiErrorResponse } from "@/types/media";

export interface MappedApiErrorResult {
  readonly statusCode: number;
  readonly body: ApiErrorResponse;
  readonly retryAfterSeconds?: number;
  readonly allowedMethods?: readonly string[];
}

export interface ApiErrorLogContext {
  readonly route?: string;
  readonly requestId?: string;
  readonly privateNoStore?: boolean;
  readonly varyByCookie?: boolean;
  readonly logger?: (message: string, details: Readonly<Record<string, unknown>>) => void;
}

export const PRIVATE_API_SECURITY_HEADERS = {
  "Cache-Control": "private, no-store",
  Vary: "Cookie",
} as const;

/**
 * Applies `Cache-Control` and `Vary: Cookie` consistently without disturbing
 * `Set-Cookie`, `Content-Type`, `Retry-After`, or `Allow` headers.
 */
export function applyApiSecurityHeaders<T>(
  response: NextResponse<T>,
  options: {
    readonly privateNoStore?: boolean;
    readonly varyByCookie?: boolean;
  } = {},
): NextResponse<T> {
  response.headers.set(
    "Cache-Control",
    options.privateNoStore === false ? "no-store" : "private, no-store",
  );

  if (options.varyByCookie !== false) {
    const existingVary = response.headers.get("Vary");
    if (!existingVary) {
      response.headers.set("Vary", "Cookie");
    } else {
      const tokens = existingVary
        .split(",")
        .map((t) => t.trim())
        .filter((t) => t.length > 0);
      if (!tokens.some((t) => t.toLowerCase() === "cookie")) {
        response.headers.set("Vary", [...tokens, "Cookie"].join(", "));
      }
    }
  }

  return response;
}

/**
 * Redacts credentials, Bearer JWTs, filesystem paths, and SHA-256 digests so
 * server logs never emit secret values or internal directory structures.
 */
export function redactDiagnosticText(raw: string): string {
  return raw
    .replace(/Bearer\s+[A-Za-z0-9\-._~+/]+=*/gi, "Bearer [REDACTED]")
    .replace(/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?/g, "[REDACTED_JWT]")
    .replace(
      /(TMDB_READ_ACCESS_TOKEN|SUPABASE_SERVICE_ROLE_KEY|NEXT_PUBLIC_SUPABASE_ANON_KEY|ML_ARTIFACTS_DIR|UPSTASH_REDIS_REST_TOKEN|UPSTASH_REDIS_REST_URL|RATE_LIMIT_SALT)\s*[:=]\s*[^\s,;]+/gi,
      "$1=[REDACTED]",
    )
    .replace(/[A-Za-z]:\\(?:[^\s"'`,;]+)/g, "[REDACTED_PATH]")
    .replace(/(?:\/(?:app|Users|home|var|etc|tmp|mnt|srv)\/[^\s"'`,;]+)/g, "[REDACTED_PATH]")
    .replace(/\b[a-f0-9]{64}\b/gi, "[REDACTED_HASH]");
}

export function mapErrorToSafeApiPayload(error: unknown): MappedApiErrorResult {
  if (error instanceof ApiHttpError) {
    return {
      statusCode: error.statusCode,
      body: {
        error: {
          code: error.code,
          message: error.message,
        },
      },
      retryAfterSeconds: error.retryAfterSeconds,
      allowedMethods: error.allowedMethods,
    };
  }

  if (error instanceof ZodError) {
    const firstIssue = error.issues[0];
    const fieldHint =
      firstIssue && firstIssue.path.length > 0
        ? `Invalid field "${firstIssue.path.join(".")}".`
        : "Request payload failed validation.";
    return {
      statusCode: 400,
      body: {
        error: {
          code: "INVALID_REQUEST",
          message: fieldHint,
        },
      },
    };
  }

  if (
    error instanceof RecommenderValidationError ||
    error instanceof GenreMappingValidationError ||
    error instanceof TmdbValidationError
  ) {
    return {
      statusCode: 400,
      body: {
        error: {
          code: "INVALID_REQUEST",
          message: "Invalid recommendation or discovery parameters.",
        },
      },
    };
  }

  if (error instanceof ServerSecretMissingError) {
    if (error.code === "MISSING_TMDB_READ_ACCESS_TOKEN") {
      return {
        statusCode: 503,
        body: {
          error: {
            code: "TMDB_NOT_CONFIGURED",
            message: "Media catalog service is not configured on this server.",
          },
        },
      };
    }

    return {
      statusCode: 500,
      body: {
        error: {
          code: "INTERNAL_SERVER_ERROR",
          message: "Server configuration is incomplete.",
        },
      },
    };
  }

  if (error instanceof RateLimitBackendUnavailableError) {
    return {
      statusCode: 503,
      body: {
        error: {
          code: error.code,
          message:
            "Rate limiting protection is temporarily unavailable. Please retry shortly.",
        },
      },
    };
  }

  if (error instanceof SupabaseNotConfiguredError) {
    return {
      statusCode: 503,
      body: {
        error: {
          code: "SUPABASE_NOT_CONFIGURED",
          message: "Database authentication service is not configured.",
        },
      },
    };
  }

  if (error instanceof SupabaseAuthServiceError) {
    return {
      statusCode: 503,
      body: {
        error: {
          code: "SUPABASE_AUTH_UNAVAILABLE",
          message: "Authentication service is temporarily unavailable.",
        },
      },
    };
  }

  if (error instanceof TmdbInvalidCredentialsError) {
    return {
      statusCode: 502,
      body: {
        error: {
          code: "TMDB_INVALID_CREDENTIALS",
          message: "Media catalog credentials were rejected by upstream provider.",
        },
      },
    };
  }

  if (error instanceof TmdbNotFoundError) {
    return {
      statusCode: 404,
      body: {
        error: {
          code: "TMDB_NOT_FOUND",
          message: "Requested catalog resource was not found.",
        },
      },
    };
  }

  if (error instanceof TmdbRateLimitError) {
    const retryAfterSeconds = Math.max(
      1,
      Math.ceil((error.retryAfterMs ?? 5_000) / 1_000),
    );
    return {
      statusCode: 429,
      body: {
        error: {
          code: "TMDB_RATE_LIMITED",
          message: "Media catalog provider rate limit exceeded. Please retry shortly.",
        },
      },
      retryAfterSeconds,
    };
  }

  if (error instanceof TmdbTimeoutError) {
    return {
      statusCode: 504,
      body: {
        error: {
          code: "TMDB_TIMEOUT",
          message: "Media catalog request timed out. Please retry shortly.",
        },
      },
    };
  }

  if (error instanceof TmdbMalformedResponseError) {
    return {
      statusCode: 502,
      body: {
        error: {
          code: "TMDB_MALFORMED_RESPONSE",
          message: "Media catalog provider returned an unexpected response.",
        },
      },
    };
  }

  if (error instanceof TmdbUpstreamError) {
    return {
      statusCode: 502,
      body: {
        error: {
          code: "TMDB_UPSTREAM_ERROR",
          message: "Media catalog service is temporarily unavailable.",
        },
      },
    };
  }

  if (
    error instanceof EphemeralVocabularyForbiddenError ||
    error instanceof InvalidFrozenVocabularyError
  ) {
    return {
      statusCode: 500,
      body: {
        error: {
          code: "INTERNAL_SERVER_ERROR",
          message: "Recommendation feature configuration error.",
        },
      },
    };
  }

  return {
    statusCode: 500,
    body: {
      error: {
        code: "INTERNAL_SERVER_ERROR",
        message: "An unexpected server error occurred.",
      },
    },
  };
}

/**
 * Logs redacted diagnostic details server-side and constructs a safe `NextResponse`
 * with `Cache-Control: no-store` and optional `Retry-After`.
 */
export function mapApiErrorToNextResponse(
  error: unknown,
  context: ApiErrorLogContext = {},
): NextResponse<ApiErrorResponse> {
  const mapped = mapErrorToSafeApiPayload(error);

  const rawErrorMessage =
    error instanceof Error ? error.message : String(error ?? "Unknown error");
  const logFn = context.logger ?? console.error;

  logFn("[CineMind API Error]", {
    route: context.route ?? "unknown",
    requestId: context.requestId ?? null,
    statusCode: mapped.statusCode,
    code: mapped.body.error.code,
    errorName: error instanceof Error ? error.name : typeof error,
    detail: redactDiagnosticText(rawErrorMessage),
  });

  const headers: Record<string, string> = {
    "Cache-Control": context.privateNoStore ? "private, no-store" : "no-store",
  };
  if (mapped.retryAfterSeconds !== undefined) {
    headers["Retry-After"] = String(mapped.retryAfterSeconds);
  }
  if (mapped.allowedMethods && mapped.allowedMethods.length > 0) {
    headers.Allow = mapped.allowedMethods.join(", ");
  }

  const response = NextResponse.json(mapped.body, {
    status: mapped.statusCode,
    headers,
  });

  if (context.varyByCookie) {
    applyApiSecurityHeaders(response, {
      privateNoStore: context.privateNoStore ?? false,
      varyByCookie: true,
    });
  }

  return response;
}
