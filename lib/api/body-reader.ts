import "server-only";

export const MAX_JSON_BODY_BYTES = 128 * 1024; // 128 KiB

export class ApiHttpError extends Error {
  public readonly statusCode: number;
  public readonly code: string;
  public readonly retryAfterSeconds?: number;
  public readonly allowedMethods?: readonly string[];

  public constructor(
    statusCode: number,
    code: string,
    message: string,
    retryAfterSeconds?: number,
    options?: ErrorOptions,
    allowedMethods?: readonly string[],
  ) {
    super(message, options);
    this.name = "ApiHttpError";
    this.statusCode = statusCode;
    this.code = code;
    this.retryAfterSeconds = retryAfterSeconds;
    this.allowedMethods = allowedMethods;
  }
}

export class ApiBodyTooLargeError extends ApiHttpError {
  public constructor(maxBytes: number = MAX_JSON_BODY_BYTES) {
    super(
      413,
      "PAYLOAD_TOO_LARGE",
      `Request body exceeds maximum allowed size of ${maxBytes} bytes.`,
    );
    this.name = "ApiBodyTooLargeError";
  }
}

export class ApiUnsupportedContentTypeError extends ApiHttpError {
  public constructor() {
    super(
      415,
      "UNSUPPORTED_MEDIA_TYPE",
      "Content-Type header must be application/json.",
    );
    this.name = "ApiUnsupportedContentTypeError";
  }
}

export class ApiInvalidJsonError extends ApiHttpError {
  public constructor(
    message = "Request body contains invalid JSON.",
    code = "INVALID_JSON",
  ) {
    super(400, code, message);
    this.name = "ApiInvalidJsonError";
  }
}

export class ApiRateLimitedError extends ApiHttpError {
  public constructor(
    retryAfterSeconds: number,
    message = "Too many recommendation requests. Please retry shortly.",
  ) {
    super(
      429,
      "RATE_LIMITED",
      message,
      Math.max(1, Math.ceil(retryAfterSeconds)),
    );
    this.name = "ApiRateLimitedError";
  }
}

export class ApiBadRequestError extends ApiHttpError {
  public constructor(
    message = "Invalid request parameters.",
    code = "INVALID_REQUEST",
  ) {
    super(400, code, message);
    this.name = "ApiBadRequestError";
  }
}

export class ApiUnauthorizedError extends ApiHttpError {
  public constructor(
    message = "Authentication is required.",
    code = "UNAUTHORIZED",
  ) {
    super(401, code, message);
    this.name = "ApiUnauthorizedError";
  }
}

export class ApiForbiddenError extends ApiHttpError {
  public constructor(
    message = "Request rejected by security policy.",
    code = "FORBIDDEN",
  ) {
    super(403, code, message);
    this.name = "ApiForbiddenError";
  }
}

export class ApiMethodNotAllowedError extends ApiHttpError {
  public constructor(
    allowedMethods: readonly string[] = [],
    message = "HTTP method is not allowed for this endpoint.",
  ) {
    super(
      405,
      "METHOD_NOT_ALLOWED",
      message,
      undefined,
      undefined,
      allowedMethods,
    );
    this.name = "ApiMethodNotAllowedError";
  }
}

function isJsonContentType(contentTypeHeader: string | null): boolean {
  if (!contentTypeHeader) {
    return false;
  }
  const mediaType = contentTypeHeader.split(";")[0]?.trim().toLowerCase();
  return mediaType === "application/json" || mediaType === "text/json";
}

function parseAdvisoryContentLength(header: string | null): number | null {
  if (!header) {
    return null;
  }
  const trimmed = header.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const value = Number(trimmed);
  return Number.isSafeInteger(value) && value >= 0 ? value : null;
}

/**
 * Streams and parses a JSON request body while strictly enforcing a byte ceiling
 * (`128 KiB` default) independently of potentially missing, malformed, or
 * misleading `Content-Length` headers, cancelling the stream immediately on overflow.
 */
export async function readBoundedJsonBody(
  request: Pick<Request, "headers" | "body">,
  maxBytes: number = MAX_JSON_BODY_BYTES,
): Promise<unknown> {
  if (!isJsonContentType(request.headers.get("content-type"))) {
    throw new ApiUnsupportedContentTypeError();
  }

  const advisoryLength = parseAdvisoryContentLength(
    request.headers.get("content-length"),
  );
  if (advisoryLength !== null && advisoryLength > maxBytes) {
    if (request.body) {
      await request.body.cancel("Content-Length exceeded limit").catch(() => {});
    }
    throw new ApiBodyTooLargeError(maxBytes);
  }

  if (!request.body) {
    throw new ApiInvalidJsonError(
      "Request body must not be empty.",
      "EMPTY_BODY",
    );
  }

  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (!value || value.byteLength === 0) {
        continue;
      }

      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel("Body size limit exceeded").catch(() => {});
        throw new ApiBodyTooLargeError(maxBytes);
      }

      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  if (totalBytes === 0) {
    throw new ApiInvalidJsonError(
      "Request body must not be empty.",
      "EMPTY_BODY",
    );
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  let decodedText: string;
  try {
    decodedText = new TextDecoder("utf-8", { fatal: true }).decode(combined);
  } catch {
    throw new ApiInvalidJsonError("Request body is not valid UTF-8 text.");
  }

  if (decodedText.trim().length === 0) {
    throw new ApiInvalidJsonError(
      "Request body must not be empty.",
      "EMPTY_BODY",
    );
  }

  try {
    return JSON.parse(decodedText);
  } catch {
    throw new ApiInvalidJsonError("Malformed JSON in request body.");
  }
}
