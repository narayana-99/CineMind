/**
 * CineMind BPR Model Registry Administration CLI (Manual Operator Execution Only)
 *
 * Usage:
 *   node --conditions=react-server scripts/ml-admin.mjs <command> [options]
 *
 * Commands:
 *   validate    --version <tag> [--artifacts-dir <dir>] [--json]
 *   dry-run     --version <tag> [--artifacts-dir <dir>] [--json]
 *   status      [--json]
 *   register    --version <tag> [--artifacts-dir <dir>] [--update-existing] [--json]
 *   activate    --version <tag> [--artifacts-dir <dir>] [--json]
 *   rollback    --version <tag> [--artifacts-dir <dir>] [--json]
 *   deactivate  [--json]
 *
 * Security:
 * - Reads `SUPABASE_SERVICE_ROLE_KEY` exclusively from `process.env`.
 * - Never accepts secrets or keys via CLI flags.
 * - Never executed automatically by Next.js build or runtime.
 */

import fs from "node:fs";
import module from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WORKSPACE_ROOT = path.resolve(SCRIPT_DIR, "..");

function registerWorkspaceTypeScriptHooks() {
  module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === "next/headers") {
        const nextHeadersPath = path.resolve(
          WORKSPACE_ROOT,
          "node_modules",
          "next",
          "headers.js",
        );
        return {
          url: pathToFileURL(nextHeadersPath).href,
          shortCircuit: true,
        };
      }

      const resolveBase = (basePath) => {
        for (const ext of [".ts", ".tsx", ".js", ".mjs", `${path.sep}index.ts`]) {
          const candidate = `${basePath}${ext}`;
          if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
            return {
              url: pathToFileURL(candidate).href,
              shortCircuit: true,
            };
          }
        }
        return null;
      };

      if (specifier.startsWith("@/")) {
        const resolved = resolveBase(
          path.resolve(WORKSPACE_ROOT, specifier.slice(2)),
        );
        if (resolved) return resolved;
      }

      if (
        specifier.startsWith(".") &&
        !path.extname(specifier) &&
        context.parentURL
      ) {
        const parentDir = path.dirname(fileURLToPath(context.parentURL));
        const resolved = resolveBase(path.resolve(parentDir, specifier));
        if (resolved) return resolved;
      }

      return nextResolve(specifier, context);
    },
  });
}

function printUsage() {
  console.log(
    [
      "CineMind BPR Model Registry Administration CLI",
      "",
      "Usage:",
      "  node --conditions=react-server scripts/ml-admin.mjs <command> [options]",
      "",
      "Commands:",
      "  validate    --version <tag> [--artifacts-dir <dir>] [--json]",
      "  dry-run     --version <tag> [--artifacts-dir <dir>] [--json]",
      "  status      [--json]",
      "  register    --version <tag> [--artifacts-dir <dir>] [--update-existing] [--json]",
      "  activate    --version <tag> [--artifacts-dir <dir>] [--json]",
      "  rollback    --version <tag> [--artifacts-dir <dir>] [--json]",
      "  deactivate  [--json]",
    ].join("\n"),
  );
}

async function main() {
  registerWorkspaceTypeScriptHooks();

  const {
    executeMlAdminWorkflow,
    parseMlAdminCommandArgs,
    redactOperationalSecrets,
  } = await import("@/lib/ml/registry-workflow");

  const argv = process.argv.slice(2);
  const parsedResult = parseMlAdminCommandArgs(argv);

  if (!parsedResult.ok) {
    console.error(`[ERROR ${parsedResult.errorCode}] ${parsedResult.message}`);
    process.exitCode = 1;
    return;
  }

  const { parsed } = parsedResult;
  if (parsed.command === "help") {
    printUsage();
    return;
  }

  const outcome = await executeMlAdminWorkflow(parsed);

  if (parsed.json) {
    console.log(JSON.stringify(outcome, null, 2));
  } else if (outcome.ok) {
    console.log(`[OK] ${outcome.message}`);
    if (outcome.artifactValidation) {
      const a = outcome.artifactValidation;
      console.log(
        `  Artifact: version=${a.versionTag}, trained=${a.trained}, dim=${a.embeddingDim}, items=${a.itemCount}, vocabTerms=${a.vocabTermCount}, sources=${a.trainingSources.join(",")}`,
      );
    }
    if (outcome.registryStatus) {
      const r = outcome.registryStatus;
      console.log(
        `  Registry (${r.source}): total=${r.totalVersions}, active=${r.activeVersionTag ?? "none"}`,
      );
    }
    if (outcome.mutatedRow) {
      const m = outcome.mutatedRow;
      console.log(
        `  Row: version=${m.versionTag}, is_active=${m.isActive}, items=${m.itemCount ?? "n/a"}, dim=${m.embeddingDim ?? "n/a"}`,
      );
    }
  } else {
    console.error(
      `[ERROR ${outcome.errorCode ?? "UNKNOWN"}] ${redactOperationalSecrets(outcome.message)}`,
    );
  }

  if (!outcome.ok) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  const message = err instanceof Error ? err.message : String(err);
  console.error(`[FATAL] ${message}`);
  process.exitCode = 1;
});
