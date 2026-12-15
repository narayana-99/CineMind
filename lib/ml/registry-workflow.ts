import "server-only";

import fs from "node:fs/promises";
import path from "node:path";
import { createClient } from "@supabase/supabase-js";
import { getPublicEnv, getSupabasePublicConfig, parseOptionalNonEmptyString } from "@/lib/env";
import { getServerEnv } from "@/lib/env.server";
import {
  artifactManifestSchema,
  type ArtifactManifest,
  type ArtifactLoadResult,
  isValidVersionTag,
  loadMlArtifactBundle,
  MANIFEST_FILE_NAME,
} from "@/lib/ml/artifacts";
import {
  activateModelVersion,
  type CineMindAdminClient,
  createSupabaseAdminClient,
  publishModelVersion,
} from "@/lib/supabase/admin";
import { fetchActivePublicModelMetadata } from "@/lib/supabase/queries";
import type {
  Database,
  ModelVersionTableInsert,
  ModelVersionTableRow,
  PublicModelVersionViewRow,
} from "@/lib/supabase/types";

export const ML_ADMIN_COMMANDS = [
  "validate",
  "dry-run",
  "status",
  "register",
  "activate",
  "rollback",
  "deactivate",
] as const;

export type MlAdminCommandName = (typeof ML_ADMIN_COMMANDS)[number];

export type MlAdminErrorCode =
  | "MISSING_COMMAND"
  | "UNKNOWN_COMMAND"
  | "INVALID_CLI_ARGS"
  | "SECRET_IN_CLI_ARGS"
  | "INVALID_VERSION_TAG"
  | "ARTIFACTS_INVALID"
  | "ARTIFACTS_UNAVAILABLE"
  | "UNTRAINED_MODEL"
  | "MISSING_SUPABASE_CONFIG"
  | "MISSING_SERVICE_ROLE_KEY"
  | "DUPLICATE_MODEL_VERSION"
  | "ACTIVE_VERSION_IMMUTABLE"
  | "MODEL_NOT_REGISTERED"
  | "REGISTRATION_FAILED"
  | "ACTIVATION_FAILED"
  | "DEACTIVATION_FAILED"
  | "STATUS_READ_FAILED";

export interface ParsedMlAdminCommand {
  readonly command: MlAdminCommandName | "help";
  readonly versionTag?: string;
  readonly artifactsDir?: string;
  readonly updateExisting: boolean;
  readonly json: boolean;
}

export interface SafePublicRegistryRow {
  readonly id: string;
  readonly versionTag: string;
  readonly algorithm: string;
  readonly framework: string;
  readonly embeddingDim: number | null;
  readonly itemCount: number | null;
  readonly trainingSources: readonly string[];
  readonly isActive: boolean;
  readonly trainedAt: string;
}

export interface MlAdminResult {
  readonly ok: boolean;
  readonly command: MlAdminCommandName | "help";
  readonly errorCode?: MlAdminErrorCode;
  readonly message: string;
  readonly dryRun: boolean;
  readonly writeExecuted: boolean;
  readonly versionTag?: string;
  readonly artifactsDirConfigured: boolean;
  readonly supabasePublicConfigured: boolean;
  readonly serviceRoleConfigured: boolean;
  readonly artifactValidation?: {
    readonly status: ArtifactLoadResult["status"];
    readonly versionTag: string;
    readonly trained: boolean;
    readonly algorithm: string;
    readonly framework: string;
    readonly embeddingDim: number;
    readonly itemCount: number;
    readonly vocabTermCount: number;
    readonly trainingSources: readonly string[];
  };
  readonly registryPayload?: ModelVersionTableInsert;
  readonly registryStatus?: {
    readonly source: "admin_table" | "public_view" | "unavailable";
    readonly activeVersionTag: string | null;
    readonly totalVersions: number;
    readonly versions: readonly SafePublicRegistryRow[];
  };
  readonly mutatedRow?: SafePublicRegistryRow | null;
  readonly deactivatedCount?: number;
}

export interface MlAdminDependencies {
  readonly loadBundle?: typeof loadMlArtifactBundle;
  readonly readManifest?: (
    artifactsRoot: string,
    versionTag: string,
  ) => Promise<ArtifactManifest>;
  readonly createAdminClient?: () => CineMindAdminClient | null;
  readonly publishVersion?: typeof publishModelVersion;
  readonly activateVersion?: typeof activateModelVersion;
  readonly readPublicActiveMetadata?: () => Promise<PublicModelVersionViewRow | null>;
  readonly env?: {
    readonly mlArtifactsDir?: string | null;
    readonly supabaseUrl?: string | null;
    readonly supabaseAnonKey?: string | null;
    readonly hasServiceRoleKey?: boolean;
    readonly serviceRoleKeySecret?: string | null;
    readonly tmdbTokenSecret?: string | null;
  };
}

const FORBIDDEN_SECRET_FLAGS = new Set([
  "--service-role-key",
  "--supabase-service-role-key",
  "--service-key",
  "--key",
  "--token",
  "--tmdb-token",
  "--secret",
  "--password",
  "--api-key",
  "--auth",
]);

const VERSION_REQUIRED_COMMANDS = new Set<MlAdminCommandName>([
  "validate",
  "dry-run",
  "register",
  "activate",
  "rollback",
]);

/**
 * Redacts potential secrets, JWTs, Supabase keys, or environment credentials from
 * operational logs and error diagnostics.
 */
export function redactOperationalSecrets(
  input: string,
  extraSecrets: readonly (string | null | undefined)[] = [],
): string {
  let out = input;

  for (const secret of extraSecrets) {
    if (secret && secret.length >= 6) {
      out = out.split(secret).join("[REDACTED]");
    }
  }

  out = out.replace(/sb_secret_[A-Za-z0-9_-]{8,}/g, "[REDACTED_SUPABASE_SECRET]");
  out = out.replace(/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}\.?[A-Za-z0-9_-]*/g, "[REDACTED_JWT]");
  out = out.replace(/(Bearer\s+)[A-Za-z0-9._-]{8,}/gi, "$1[REDACTED]");

  return out;
}

function containsInlineSecretValue(arg: string): boolean {
  const env = getServerEnv();
  const candidates = [env.supabaseServiceRoleKey, env.tmdbReadAccessToken];
  for (const secret of candidates) {
    if (secret && secret.length >= 6 && arg.includes(secret)) {
      return true;
    }
  }
  return (
    /sb_secret_/i.test(arg) ||
    /\beyJ[A-Za-z0-9_-]{10,}\./.test(arg) ||
    /(?:service[_-]?role[_-]?key|api[_-]?key|token|secret)=/i.test(arg)
  );
}

/**
 * Strictly validates CLI arguments for the BPR model-registry administration utility.
 * Never permits passing credentials or secrets via CLI flags.
 */
export function parseMlAdminCommandArgs(
  argv: readonly string[],
):
  | { readonly ok: true; readonly parsed: ParsedMlAdminCommand }
  | { readonly ok: false; readonly errorCode: MlAdminErrorCode; readonly message: string } {
  if (argv.length === 0) {
    return {
      ok: false,
      errorCode: "MISSING_COMMAND",
      message: `Missing command. Expected one of: ${ML_ADMIN_COMMANDS.join(", ")}, or --help.`,
    };
  }

  if (argv.includes("--help") || argv.includes("-h")) {
    return {
      ok: true,
      parsed: {
        command: "help",
        updateExisting: false,
        json: false,
      },
    };
  }

  for (const rawArg of argv) {
    const flagPart = rawArg.split("=")[0]?.toLowerCase() ?? "";
    if (FORBIDDEN_SECRET_FLAGS.has(flagPart) || containsInlineSecretValue(rawArg)) {
      return {
        ok: false,
        errorCode: "SECRET_IN_CLI_ARGS",
        message:
          "Refusing CLI credentials: SUPABASE_SERVICE_ROLE_KEY must only be provided via the server process environment.",
      };
    }
  }

  const commandRaw = argv[0]?.trim() ?? "";
  if (!(ML_ADMIN_COMMANDS as readonly string[]).includes(commandRaw)) {
    return {
      ok: false,
      errorCode: "UNKNOWN_COMMAND",
      message: `Unsupported command "${commandRaw}". Allowed commands: ${ML_ADMIN_COMMANDS.join(", ")}.`,
    };
  }
  const command = commandRaw as MlAdminCommandName;

  let versionTag: string | undefined;
  let artifactsDir: string | undefined;
  let updateExisting = false;
  let json = false;
  const seenFlags = new Set<string>();

  for (let i = 1; i < argv.length; i++) {
    const token = argv[i]!;
    if (!token.startsWith("--")) {
      return {
        ok: false,
        errorCode: "INVALID_CLI_ARGS",
        message: `Unexpected positional argument "${token}". Use named flags such as --version <tag>.`,
      };
    }

    const eqIdx = token.indexOf("=");
    const flag = eqIdx === -1 ? token : token.slice(0, eqIdx);
    const inlineVal = eqIdx === -1 ? undefined : token.slice(eqIdx + 1);

    if (seenFlags.has(flag)) {
      return {
        ok: false,
        errorCode: "INVALID_CLI_ARGS",
        message: `Duplicate flag "${flag}" is not allowed.`,
      };
    }
    seenFlags.add(flag);

    if (flag === "--json") {
      if (inlineVal !== undefined) {
        return {
          ok: false,
          errorCode: "INVALID_CLI_ARGS",
          message: "--json does not accept a value.",
        };
      }
      json = true;
      continue;
    }

    if (flag === "--update-existing") {
      if (command !== "register") {
        return {
          ok: false,
          errorCode: "INVALID_CLI_ARGS",
          message: "--update-existing is only supported with the register command.",
        };
      }
      if (inlineVal !== undefined) {
        return {
          ok: false,
          errorCode: "INVALID_CLI_ARGS",
          message: "--update-existing does not accept a value.",
        };
      }
      updateExisting = true;
      continue;
    }

    if (flag === "--version" || flag === "--artifacts-dir") {
      let value = inlineVal;
      if (value === undefined) {
        const nextToken = argv[i + 1];
        if (!nextToken || nextToken.startsWith("--")) {
          return {
            ok: false,
            errorCode: "INVALID_CLI_ARGS",
            message: `Flag "${flag}" requires a value.`,
          };
        }
        value = nextToken;
        i++;
      }

      const trimmed = value.trim();
      if (trimmed.length === 0) {
        return {
          ok: false,
          errorCode: "INVALID_CLI_ARGS",
          message: `Flag "${flag}" must not be empty.`,
        };
      }

      if (flag === "--version") {
        if (!isValidVersionTag(trimmed)) {
          return {
            ok: false,
            errorCode: "INVALID_VERSION_TAG",
            message: `Invalid model version tag "${trimmed}".`,
          };
        }
        versionTag = trimmed;
      } else {
        artifactsDir = trimmed;
      }
      continue;
    }

    return {
      ok: false,
      errorCode: "INVALID_CLI_ARGS",
      message: `Unknown CLI flag "${flag}".`,
    };
  }

  if (VERSION_REQUIRED_COMMANDS.has(command) && !versionTag) {
    return {
      ok: false,
      errorCode: "INVALID_CLI_ARGS",
      message: `Command "${command}" requires --version <tag>.`,
    };
  }

  if (!VERSION_REQUIRED_COMMANDS.has(command) && versionTag) {
    return {
      ok: false,
      errorCode: "INVALID_CLI_ARGS",
      message: `Command "${command}" does not accept --version.`,
    };
  }

  return {
    ok: true,
    parsed: {
      command,
      versionTag,
      artifactsDir,
      updateExisting,
      json,
    },
  };
}

async function readManifestFromBundleDir(
  artifactsRoot: string,
  versionTag: string,
): Promise<ArtifactManifest> {
  const realRoot = await fs.realpath(path.resolve(artifactsRoot));
  const realVersionDir = await fs.realpath(path.resolve(realRoot, versionTag));
  const manifestPath = await fs.realpath(path.resolve(realVersionDir, MANIFEST_FILE_NAME));
  const rawJson = JSON.parse(await fs.readFile(manifestPath, "utf8")) as unknown;
  return artifactManifestSchema.parse(rawJson);
}

/**
 * Builds deterministic, strictly non-active `model_versions` registration metadata
 * from a validated artifact manifest without exposing machine-specific local paths.
 */
export function buildInactiveRegistryPayloadFromManifest(
  manifest: ArtifactManifest,
): ModelVersionTableInsert {
  const metricsPayload: Record<string, number> = {};
  if (manifest.metrics) {
    if (manifest.metrics.ndcgAt10 !== undefined) {
      metricsPayload.ndcgAt10 = manifest.metrics.ndcgAt10;
    }
    if (manifest.metrics.recallAt20 !== undefined) {
      metricsPayload.recallAt20 = manifest.metrics.recallAt20;
    }
    if (manifest.metrics.hitRateAt10 !== undefined) {
      metricsPayload.hitRateAt10 = manifest.metrics.hitRateAt10;
    }
    if (manifest.metrics.auc !== undefined) {
      metricsPayload.auc = manifest.metrics.auc;
    }
    if (manifest.metrics.catalogCoverage !== undefined) {
      metricsPayload.catalogCoverage = manifest.metrics.catalogCoverage;
    }
  }

  return {
    version_tag: manifest.versionTag,
    algorithm: manifest.algorithm,
    framework: manifest.framework,
    training_sources: [...manifest.trainingDataset.sources],
    embedding_dim: manifest.modelConfig.embeddingDim,
    user_count: null,
    item_count: manifest.artifacts.itemFactors.itemCount,
    // Portable relative reference inside the configured ML_ARTIFACTS_DIR root.
    artifact_path: path.posix.join("ml", "data", "artifacts", manifest.versionTag),
    metrics: metricsPayload as NonNullable<ModelVersionTableInsert["metrics"]>,
    is_active: false,
    trained_at: manifest.createdAt,
  };
}

function toSafeRegistryRow(row: ModelVersionTableRow): SafePublicRegistryRow {
  return {
    id: row.id,
    versionTag: row.version_tag,
    algorithm: row.algorithm,
    framework: row.framework,
    embeddingDim: row.embedding_dim,
    itemCount: row.item_count,
    trainingSources: [...row.training_sources],
    isActive: row.is_active,
    trainedAt: row.trained_at,
  };
}

function toSafeViewRow(row: PublicModelVersionViewRow): SafePublicRegistryRow {
  return {
    id: row.id,
    versionTag: row.version_tag,
    algorithm: row.algorithm,
    framework: row.framework,
    embeddingDim: null,
    itemCount: null,
    trainingSources: [],
    isActive: row.is_active,
    trainedAt: row.trained_at,
  };
}

function resolveEnvFlags(
  parsed: ParsedMlAdminCommand,
  deps: MlAdminDependencies,
): {
  readonly artifactsRoot: string | null;
  readonly artifactsDirConfigured: boolean;
  readonly supabasePublicConfigured: boolean;
  readonly serviceRoleConfigured: boolean;
  readonly secretsToRedact: readonly (string | null | undefined)[];
} {
  const publicEnv = getPublicEnv();
  const serverEnv = getServerEnv();

  const overrideDir = parseOptionalNonEmptyString(parsed.artifactsDir);
  const envDir =
    deps.env?.mlArtifactsDir !== undefined
      ? parseOptionalNonEmptyString(deps.env.mlArtifactsDir ?? undefined)
      : serverEnv.mlArtifactsDir;
  const artifactsRoot = overrideDir ?? envDir;

  const supabaseUrl =
    deps.env?.supabaseUrl !== undefined ? deps.env.supabaseUrl : publicEnv.supabaseUrl;
  const supabaseAnonKey =
    deps.env?.supabaseAnonKey !== undefined
      ? deps.env.supabaseAnonKey
      : publicEnv.supabaseAnonKey;
  const serviceRoleConfigured =
    deps.env?.hasServiceRoleKey !== undefined
      ? deps.env.hasServiceRoleKey
      : serverEnv.supabaseServiceRoleKey !== null;

  return {
    artifactsRoot,
    artifactsDirConfigured: artifactsRoot !== null,
    supabasePublicConfigured: Boolean(supabaseUrl && supabaseAnonKey),
    serviceRoleConfigured,
    secretsToRedact: [
      deps.env?.serviceRoleKeySecret ?? serverEnv.supabaseServiceRoleKey,
      deps.env?.tmdbTokenSecret ?? serverEnv.tmdbReadAccessToken,
      supabaseAnonKey,
    ],
  };
}

async function defaultReadPublicActiveMetadata(): Promise<PublicModelVersionViewRow | null> {
  const publicConfig = getSupabasePublicConfig();
  if (!publicConfig) {
    return null;
  }
  const supabase = createClient<Database>(publicConfig.url, publicConfig.anonKey, {
    auth: {
      persistSession: false,
      autoRefreshToken: false,
      detectSessionInUrl: false,
    },
  });
  return fetchActivePublicModelMetadata(supabase);
}

async function readRegistryStatusSummary(
  envFlags: ReturnType<typeof resolveEnvFlags>,
  deps: MlAdminDependencies,
): Promise<MlAdminResult["registryStatus"]> {
  if (!envFlags.supabasePublicConfigured) {
    return {
      source: "unavailable",
      activeVersionTag: null,
      totalVersions: 0,
      versions: [],
    };
  }

  const adminClient = (deps.createAdminClient ?? createSupabaseAdminClient)();
  if (adminClient) {
    const { data, error } = await adminClient
      .from("model_versions")
      .select("*")
      .order("trained_at", { ascending: false });

    if (error) {
      throw new Error(error.message);
    }

    const rows = (data ?? []).map(toSafeRegistryRow);
    const active = rows.find((r) => r.isActive) ?? null;
    return {
      source: "admin_table",
      activeVersionTag: active?.versionTag ?? null,
      totalVersions: rows.length,
      versions: rows,
    };
  }

  const activePublic = await (
    deps.readPublicActiveMetadata ?? defaultReadPublicActiveMetadata
  )();
  const rows = activePublic ? [toSafeViewRow(activePublic)] : [];
  return {
    source: "public_view",
    activeVersionTag: activePublic?.version_tag ?? null,
    totalVersions: rows.length,
    versions: rows,
  };
}

/**
 * Executes a single BPR model administration workflow (`validate`, `dry-run`,
 * `status`, `register`, `activate`, `rollback`, `deactivate`).
 *
 * Guarantees:
 * - Registration (`register`) always writes `is_active: false`.
 * - Activation (`activate` / `rollback`) refuses missing/invalid local artifacts
 *   or unregistered version tags and never writes without explicit command selection.
 */
export async function executeMlAdminWorkflow(
  parsed: ParsedMlAdminCommand,
  deps: MlAdminDependencies = {},
): Promise<MlAdminResult> {
  const envFlags = resolveEnvFlags(parsed, deps);

  if (parsed.command === "help") {
    return {
      ok: true,
      command: "help",
      message:
        "Commands: validate | dry-run | status | register | activate | rollback | deactivate",
      dryRun: true,
      writeExecuted: false,
      artifactsDirConfigured: envFlags.artifactsDirConfigured,
      supabasePublicConfigured: envFlags.supabasePublicConfigured,
      serviceRoleConfigured: envFlags.serviceRoleConfigured,
    };
  }

  const baseStatus = {
    command: parsed.command,
    versionTag: parsed.versionTag,
    artifactsDirConfigured: envFlags.artifactsDirConfigured,
    supabasePublicConfigured: envFlags.supabasePublicConfigured,
    serviceRoleConfigured: envFlags.serviceRoleConfigured,
  } as const;

  if (parsed.command === "status") {
    try {
      const registryStatus = await readRegistryStatusSummary(envFlags, deps);
      return {
        ok: true,
        ...baseStatus,
        dryRun: true,
        writeExecuted: false,
        message:
          registryStatus?.source === "unavailable"
            ? "Supabase public configuration is not set; registry status unavailable."
            : `Registry inspected (${registryStatus?.totalVersions ?? 0} visible row(s); active=${registryStatus?.activeVersionTag ?? "none"}).`,
        registryStatus,
      };
    } catch (error) {
      return {
        ok: false,
        ...baseStatus,
        dryRun: true,
        writeExecuted: false,
        errorCode: "STATUS_READ_FAILED",
        message: redactOperationalSecrets(
          `Failed to read model registry status: ${error instanceof Error ? error.message : "Unknown error"}`,
          envFlags.secretsToRedact,
        ),
      };
    }
  }

  if (parsed.command === "deactivate") {
    if (!envFlags.supabasePublicConfigured) {
      return {
        ok: false,
        ...baseStatus,
        dryRun: false,
        writeExecuted: false,
        errorCode: "MISSING_SUPABASE_CONFIG",
        message: "Supabase URL or anon configuration is missing.",
      };
    }

    const adminClient = (deps.createAdminClient ?? createSupabaseAdminClient)();
    if (!adminClient) {
      return {
        ok: false,
        ...baseStatus,
        dryRun: false,
        writeExecuted: false,
        errorCode: "MISSING_SERVICE_ROLE_KEY",
        message:
          "SUPABASE_SERVICE_ROLE_KEY is required in the process environment to deactivate active models.",
      };
    }

    try {
      const { data: activeRows, error: readErr } = await adminClient
        .from("model_versions")
        .select("id, version_tag")
        .eq("is_active", true);

      if (readErr) {
        throw new Error(readErr.message);
      }

      if (!activeRows || activeRows.length === 0) {
        return {
          ok: true,
          ...baseStatus,
          dryRun: false,
          writeExecuted: false,
          deactivatedCount: 0,
          message:
            "No active ML model version is currently set; content-based fallback already active.",
        };
      }

      const { data: updatedRows, error: updateErr } = await adminClient
        .from("model_versions")
        .update({ is_active: false })
        .eq("is_active", true)
        .select("id");

      if (updateErr) {
        throw new Error(updateErr.message);
      }

      return {
        ok: true,
        ...baseStatus,
        dryRun: false,
        writeExecuted: true,
        deactivatedCount: updatedRows?.length ?? activeRows.length,
        message:
          "Deactivated active ML model version(s). Collaborative inference is disabled and content-based fallback is active.",
      };
    } catch (error) {
      return {
        ok: false,
        ...baseStatus,
        dryRun: false,
        writeExecuted: false,
        errorCode: "DEACTIVATION_FAILED",
        message: redactOperationalSecrets(
          `Failed to deactivate active model version: ${error instanceof Error ? error.message : "Unknown error"}`,
          envFlags.secretsToRedact,
        ),
      };
    }
  }

  // Remaining commands require `--version <tag>` and valid local artifacts
  const versionTag = parsed.versionTag!;
  if (!isValidVersionTag(versionTag)) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: parsed.command === "validate" || parsed.command === "dry-run",
      writeExecuted: false,
      errorCode: "INVALID_VERSION_TAG",
      message: "Model version tag failed allowlist validation.",
    };
  }

  if (!envFlags.artifactsRoot) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: parsed.command === "validate" || parsed.command === "dry-run",
      writeExecuted: false,
      errorCode: "ARTIFACTS_UNAVAILABLE",
      message:
        "ML artifact directory is not configured (set ML_ARTIFACTS_DIR or pass --artifacts-dir).",
    };
  }

  const loadBundle = deps.loadBundle ?? loadMlArtifactBundle;
  const bundleResult = await loadBundle(versionTag, {
    artifactsRoot: envFlags.artifactsRoot,
    bypassCache: true,
  });

  if (bundleResult.status !== "loaded") {
    return {
      ok: false,
      ...baseStatus,
      dryRun: parsed.command === "validate" || parsed.command === "dry-run",
      writeExecuted: false,
      errorCode:
        bundleResult.status === "unavailable"
          ? "ARTIFACTS_UNAVAILABLE"
          : "ARTIFACTS_INVALID",
      message: `Artifact validation failed (${bundleResult.reasonCode}): ${bundleResult.message}`,
    };
  }

  const readManifest = deps.readManifest ?? readManifestFromBundleDir;
  let manifest: ArtifactManifest;
  try {
    manifest = await readManifest(envFlags.artifactsRoot, versionTag);
  } catch (error) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: parsed.command === "validate" || parsed.command === "dry-run",
      writeExecuted: false,
      errorCode: "ARTIFACTS_INVALID",
      message: redactOperationalSecrets(
        `Failed to parse artifact manifest: ${error instanceof Error ? error.message : "Unknown error"}`,
        envFlags.secretsToRedact,
      ),
    };
  }

  if (!manifest.trained || !bundleResult.bundle.trained) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: parsed.command === "validate" || parsed.command === "dry-run",
      writeExecuted: false,
      errorCode: "UNTRAINED_MODEL",
      message: `Model bundle "${versionTag}" is marked trained=false and cannot be promoted.`,
    };
  }

  const registryPayload = buildInactiveRegistryPayloadFromManifest(manifest);
  const artifactValidation = {
    status: bundleResult.status,
    versionTag: bundleResult.bundle.versionTag,
    trained: bundleResult.bundle.trained,
    algorithm: bundleResult.bundle.algorithm,
    framework: bundleResult.bundle.framework,
    embeddingDim: bundleResult.bundle.itemFactors.embeddingDim,
    itemCount: bundleResult.bundle.itemFactors.itemCount,
    vocabTermCount: Object.keys(bundleResult.bundle.tfidfVocabulary.terms).length,
    trainingSources: [...manifest.trainingDataset.sources],
  };

  if (parsed.command === "validate") {
    return {
      ok: true,
      ...baseStatus,
      dryRun: true,
      writeExecuted: false,
      message: `Artifact bundle "${versionTag}" passed checksum, containment, binary, and vocabulary validation.`,
      artifactValidation,
    };
  }

  if (parsed.command === "dry-run") {
    let registryStatus: MlAdminResult["registryStatus"] | undefined;
    try {
      registryStatus = await readRegistryStatusSummary(envFlags, deps);
    } catch {
      registryStatus = undefined;
    }

    return {
      ok: true,
      ...baseStatus,
      dryRun: true,
      writeExecuted: false,
      message: `Dry-run validation succeeded for "${versionTag}". Ready for inactive registration (no Supabase writes executed).`,
      artifactValidation,
      registryPayload,
      registryStatus,
    };
  }

  if (!envFlags.supabasePublicConfigured) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: false,
      writeExecuted: false,
      errorCode: "MISSING_SUPABASE_CONFIG",
      message:
        "NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_ANON_KEY must be configured.",
      artifactValidation,
    };
  }

  const adminClient = (deps.createAdminClient ?? createSupabaseAdminClient)();
  if (!adminClient) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: false,
      writeExecuted: false,
      errorCode: "MISSING_SERVICE_ROLE_KEY",
      message:
        "SUPABASE_SERVICE_ROLE_KEY is required in the process environment for registry mutations.",
      artifactValidation,
    };
  }

  if (parsed.command === "register") {
    try {
      const { data: existingRow, error: lookupErr } = await adminClient
        .from("model_versions")
        .select("*")
        .eq("version_tag", versionTag)
        .maybeSingle();

      if (lookupErr) {
        throw new Error(lookupErr.message);
      }

      if (existingRow) {
        if (!parsed.updateExisting) {
          return {
            ok: false,
            ...baseStatus,
            dryRun: false,
            writeExecuted: false,
            errorCode: "DUPLICATE_MODEL_VERSION",
            message: `Model version "${versionTag}" is already registered (is_active=${existingRow.is_active}). Existing versions are immutable by default.`,
            artifactValidation,
          };
        }
        if (existingRow.is_active) {
          return {
            ok: false,
            ...baseStatus,
            dryRun: false,
            writeExecuted: false,
            errorCode: "ACTIVE_VERSION_IMMUTABLE",
            message: `Model version "${versionTag}" is currently active and cannot be modified in place.`,
            artifactValidation,
          };
        }
      }

      const publish = deps.publishVersion ?? publishModelVersion;
      // Enforce inactive-only registration; activation happens strictly via `activate`.
      const registeredRow = await publish({
        ...registryPayload,
        is_active: false,
      });

      return {
        ok: true,
        ...baseStatus,
        dryRun: false,
        writeExecuted: true,
        message: `Registered "${versionTag}" in public.model_versions as inactive (is_active=false).`,
        artifactValidation,
        registryPayload,
        mutatedRow: toSafeRegistryRow(registeredRow),
      };
    } catch (error) {
      return {
        ok: false,
        ...baseStatus,
        dryRun: false,
        writeExecuted: false,
        errorCode: "REGISTRATION_FAILED",
        message: redactOperationalSecrets(
          `Model registration failed: ${error instanceof Error ? error.message : "Unknown error"}`,
          envFlags.secretsToRedact,
        ),
        artifactValidation,
      };
    }
  }

  // `activate` or `rollback` (both require prior registration + valid local artifact)
  try {
    const { data: registeredRow, error: lookupErr } = await adminClient
      .from("model_versions")
      .select("id, version_tag, is_active")
      .eq("version_tag", versionTag)
      .maybeSingle();

    if (lookupErr) {
      throw new Error(lookupErr.message);
    }

    if (!registeredRow) {
      return {
        ok: false,
        ...baseStatus,
        dryRun: false,
        writeExecuted: false,
        errorCode: "MODEL_NOT_REGISTERED",
        message: `Model version "${versionTag}" is not registered in public.model_versions. Run "register --version ${versionTag}" first.`,
        artifactValidation,
      };
    }

    const activate = deps.activateVersion ?? activateModelVersion;
    const activatedRow = await activate(versionTag);

    return {
      ok: true,
      ...baseStatus,
      dryRun: false,
      writeExecuted: true,
      message:
        parsed.command === "rollback"
          ? `Rolled back active model atomically to "${activatedRow.version_tag}".`
          : `Activated model "${activatedRow.version_tag}" atomically via activate_model_version RPC.`,
      artifactValidation,
      mutatedRow: toSafeRegistryRow(activatedRow),
    };
  } catch (error) {
    return {
      ok: false,
      ...baseStatus,
      dryRun: false,
      writeExecuted: false,
      errorCode: "ACTIVATION_FAILED",
      message: redactOperationalSecrets(
        `Model activation failed (previous active version unchanged): ${error instanceof Error ? error.message : "Unknown error"}`,
        envFlags.secretsToRedact,
      ),
      artifactValidation,
    };
  }
}
