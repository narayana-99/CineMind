import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const SCHEMA_SQL_PATH = path.join(ROOT, "supabase", "schema.sql");
const BASELINE_MIGRATION_PATH = path.join(
  ROOT,
  "supabase",
  "migrations",
  "20261213192000_initial_schema.sql",
);
const ROLLBACK_DEV_SQL_PATH = path.join(ROOT, "supabase", "rollback.dev.sql");

function readSqlFile(filePath: string): string {
  return fs.readFileSync(filePath, "utf8");
}

function normalizeSqlWithoutComments(sql: string): string {
  return sql
    .split(/\r?\n/)
    .map((line) => line.replace(/--.*$/, "").trim())
    .filter((line) => line.length > 0)
    .join("\n")
    .replace(/\s+/g, " ")
    .trim();
}

function extractFunctionBlock(sql: string, fnName: string): string {
  const escaped = fnName.replace(".", "\\.");
  const regex = new RegExp(
    `CREATE\\s+OR\\s+REPLACE\\s+FUNCTION\\s+${escaped}\\s*\\([^)]*\\)[\\s\\S]*?\\$\\$;`,
    "i",
  );
  const match = sql.match(regex);
  if (!match) {
    throw new Error(`Could not locate function block for ${fnName}`);
  }
  return match[0];
}

function extractPoliciesForTable(sql: string, tableName: string): Array<{
  readonly name: string;
  readonly command: string;
  readonly clause: string;
}> {
  const escaped = tableName.replace(".", "\\.");
  const regex = new RegExp(
    `CREATE\\s+POLICY\\s+"([^"]+)"\\s+ON\\s+${escaped}\\s+FOR\\s+(SELECT|INSERT|UPDATE|DELETE|ALL)\\s+([\\s\\S]*?);`,
    "gi",
  );
  const policies: Array<{
    readonly name: string;
    readonly command: string;
    readonly clause: string;
  }> = [];
  let match: RegExpExecArray | null;
  while ((match = regex.exec(sql)) !== null) {
    policies.push({
      name: match[1] ?? "",
      command: (match[2] ?? "").toUpperCase(),
      clause: match[3] ?? "",
    });
  }
  return policies;
}

describe("Task 11.9B Supabase Schema Pre-Deployment Hardening", () => {
  const schemaSql = readSqlFile(SCHEMA_SQL_PATH);
  const baselineSql = readSqlFile(BASELINE_MIGRATION_PATH);
  const rollbackSql = readSqlFile(ROLLBACK_DEV_SQL_PATH);

  it("hardens set_updated_at() and handle_new_user() with explicit SET search_path = public", () => {
    const setUpdatedAt = extractFunctionBlock(schemaSql, "public.set_updated_at");
    expect(setUpdatedAt).toMatch(/RETURNS\s+TRIGGER/i);
    expect(setUpdatedAt).toMatch(/LANGUAGE\s+plpgsql/i);
    expect(setUpdatedAt).toMatch(/SET\s+search_path\s*=\s*public\b/i);
    expect(setUpdatedAt).toMatch(/NEW\.updated_at\s*=\s*NOW\(\)/i);

    const handleNewUser = extractFunctionBlock(schemaSql, "public.handle_new_user");
    expect(handleNewUser).toMatch(/SECURITY\s+DEFINER/i);
    expect(handleNewUser).toMatch(/SET\s+search_path\s*=\s*public\b/i);
    expect(handleNewUser).toMatch(/ON\s+CONFLICT\s*\(\s*id\s*\)\s+DO\s+NOTHING/i);

    expect(schemaSql).toMatch(
      /CREATE\s+TRIGGER\s+set_profiles_updated_at[\s\S]*?ON\s+public\.profiles[\s\S]*?EXECUTE\s+FUNCTION\s+public\.set_updated_at\(\)/i,
    );
    expect(schemaSql).toMatch(
      /CREATE\s+TRIGGER\s+set_model_versions_updated_at[\s\S]*?ON\s+public\.model_versions[\s\S]*?EXECUTE\s+FUNCTION\s+public\.set_updated_at\(\)/i,
    );
    expect(schemaSql).toMatch(
      /CREATE\s+TRIGGER\s+on_auth_user_created[\s\S]*?AFTER\s+INSERT\s+ON\s+auth\.users[\s\S]*?EXECUTE\s+FUNCTION\s+public\.handle_new_user\(\)/i,
    );
  });

  it("enables RLS on every protected table and enforces profiles without client DELETE policy", () => {
    for (const table of [
      "public.profiles",
      "public.seen_movies",
      "public.watchlist",
      "public.model_versions",
      "public.recommendation_events",
    ]) {
      expect(schemaSql).toMatch(
        new RegExp(`ALTER\\s+TABLE\\s+${table.replace(".", "\\.")}\\s+ENABLE\\s+ROW\\s+LEVEL\\s+SECURITY`, "i"),
      );
    }

    const profilePolicies = extractPoliciesForTable(schemaSql, "public.profiles");
    expect(profilePolicies.map((p) => p.command).sort()).toEqual([
      "INSERT",
      "SELECT",
      "UPDATE",
    ]);
    // Account deletion occurs strictly via auth.users ON DELETE CASCADE, not client DELETE
    expect(profilePolicies.some((p) => p.command === "DELETE" || p.command === "ALL")).toBe(
      false,
    );
    for (const policy of profilePolicies) {
      expect(policy.clause).toMatch(/auth\.uid\(\)\s*=\s*id/i);
    }
    expect(schemaSql).toMatch(
      /id\s+UUID\s+PRIMARY\s+KEY\s+REFERENCES\s+auth\.users\(id\)\s+ON\s+DELETE\s+CASCADE/i,
    );
  });

  it("enforces user ownership on seen_movies/watchlist and append-only RLS on recommendation_events", () => {
    for (const table of ["public.seen_movies", "public.watchlist"]) {
      const policies = extractPoliciesForTable(schemaSql, table);
      expect(policies.map((p) => p.command).sort()).toEqual([
        "DELETE",
        "INSERT",
        "SELECT",
        "UPDATE",
      ]);
      for (const policy of policies) {
        expect(policy.clause).toMatch(/auth\.uid\(\)\s*=\s*user_id/i);
      }
    }

    expect(schemaSql).toMatch(
      /CONSTRAINT\s+seen_movies_user_media_unique\s+UNIQUE\s*\(\s*user_id,\s*tmdb_id,\s*media_type\s*\)/i,
    );
    expect(schemaSql).toMatch(
      /CONSTRAINT\s+watchlist_user_media_unique\s+UNIQUE\s*\(\s*user_id,\s*tmdb_id,\s*media_type\s*\)/i,
    );

    const eventPolicies = extractPoliciesForTable(
      schemaSql,
      "public.recommendation_events",
    );
    expect(eventPolicies.map((p) => p.command).sort()).toEqual([
      "INSERT",
      "SELECT",
    ]);
    expect(schemaSql).toMatch(
      /DROP\s+POLICY\s+IF\s+EXISTS\s+"recommendation_events_delete_own"\s+ON\s+public\.recommendation_events/i,
    );

    // Least-privilege explicit table GRANTs for authenticated role only (never anon, never GRANT ALL)
    expect(schemaSql).toMatch(
      /GRANT\s+SELECT,\s*INSERT,\s*UPDATE\s+ON\s+TABLE\s+public\.profiles\s+TO\s+authenticated\s*;/i,
    );
    expect(schemaSql).toMatch(
      /GRANT\s+SELECT,\s*INSERT,\s*UPDATE,\s*DELETE\s+ON\s+TABLE\s+public\.seen_movies\s+TO\s+authenticated\s*;/i,
    );
    expect(schemaSql).toMatch(
      /GRANT\s+SELECT,\s*INSERT,\s*UPDATE,\s*DELETE\s+ON\s+TABLE\s+public\.watchlist\s+TO\s+authenticated\s*;/i,
    );
    expect(schemaSql).toMatch(
      /GRANT\s+SELECT,\s*INSERT\s+ON\s+TABLE\s+public\.recommendation_events\s+TO\s+authenticated\s*;/i,
    );

    // Confirm neither GRANT ALL nor any anon privilege exists on private user tables (single-statement scoped)
    expect(schemaSql).not.toMatch(/GRANT\s+ALL\s+ON\s+(?:TABLE\s+)?public\.(?:profiles|seen_movies|watchlist|recommendation_events|model_versions)\b/i);
    expect(schemaSql).not.toMatch(/GRANT\s+[^;]*?ON\s+(?:TABLE\s+)?public\.(?:profiles|seen_movies|watchlist|recommendation_events)\s+TO\s+[^;]*\banon\b/i);
    expect(schemaSql).not.toMatch(/GRANT\s+[^;]*?\bDELETE\b[^;]*?ON\s+(?:TABLE\s+)?public\.profiles\s+TO\s+authenticated/i);
    expect(schemaSql).not.toMatch(/GRANT\s+[^;]*?\b(?:UPDATE|DELETE)\b[^;]*?ON\s+(?:TABLE\s+)?public\.recommendation_events\s+TO\s+authenticated/i);
  });

  it("protects private model_versions, safe public_model_versions view, and atomic activate_model_version RPC", () => {
    const modelPolicies = extractPoliciesForTable(
      schemaSql,
      "public.model_versions",
    );
    expect(modelPolicies).toEqual([]);
    expect(schemaSql).toMatch(
      /ALTER\s+TABLE\s+public\.model_versions\s+ENABLE\s+ROW\s+LEVEL\s+SECURITY/i,
    );
    expect(schemaSql).toMatch(
      /REVOKE\s+ALL\s+ON\s+public\.model_versions\s+FROM\s+anon,\s*authenticated\s*;/i,
    );
    expect(schemaSql).toMatch(
      /GRANT\s+SELECT,\s*INSERT,\s*UPDATE\s+ON\s+TABLE\s+public\.model_versions\s+TO\s+service_role\s*;/i,
    );
    expect(schemaSql).not.toMatch(
      /GRANT\s+[^;]*?\bDELETE\b[^;]*?ON\s+(?:TABLE\s+)?public\.model_versions\b/i,
    );
    expect(schemaSql).not.toMatch(
      /GRANT\s+[^;]*?ON\s+(?:TABLE\s+)?public\.model_versions\s+TO\s+[^;]*\b(?:anon|authenticated)\b/i,
    );
    expect(schemaSql).toMatch(
      /CREATE\s+UNIQUE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_model_versions_single_active\s+ON\s+public\.model_versions\s*\(\s*is_active\s*\)\s+WHERE\s+is_active\s*=\s*TRUE/i,
    );

    const viewMatch = schemaSql.match(
      /CREATE\s+OR\s+REPLACE\s+VIEW\s+public\.public_model_versions\s+AS\s+SELECT([\s\S]*?)FROM\s+public\.model_versions/i,
    );
    expect(viewMatch).not.toBeNull();
    const projectedCols = viewMatch?.[1] ?? "";
    expect(projectedCols).not.toMatch(/artifact_path|training_sources|metrics|embedding_dim|user_count|item_count/i);
    expect(schemaSql).toMatch(
      /REVOKE\s+ALL\s+ON\s+public\.public_model_versions\s+FROM\s+PUBLIC[\s\S]*?GRANT\s+SELECT\s+ON\s+public\.public_model_versions\s+TO\s+anon,\s*authenticated/i,
    );

    const activateRpc = extractFunctionBlock(
      schemaSql,
      "public.activate_model_version",
    );
    expect(activateRpc).toMatch(/SECURITY\s+INVOKER/i);
    expect(activateRpc).toMatch(
      /SET\s+search_path\s*=\s*public,\s*pg_catalog,\s*pg_temp/i,
    );
    expect(activateRpc).toMatch(/pg_catalog\.pg_advisory_xact_lock/i);
    expect(activateRpc).toMatch(/FOR\s+UPDATE/i);
    expect(schemaSql).toMatch(
      /REVOKE\s+ALL\s+ON\s+FUNCTION\s+public\.activate_model_version\(TEXT\)\s+FROM\s+PUBLIC,\s*anon,\s*authenticated[\s\S]*?GRANT\s+EXECUTE\s+ON\s+FUNCTION\s+public\.activate_model_version\(TEXT\)\s+TO\s+service_role/i,
    );
  });

  it("keeps baseline migration synchronized 1:1 with schema.sql and orders destructive dev rollback safely", () => {
    expect(normalizeSqlWithoutComments(baselineSql)).toBe(
      normalizeSqlWithoutComments(schemaSql),
    );

    expect(rollbackSql).toMatch(/DESTRUCTIVE/i);
    expect(rollbackSql).toMatch(/NEVER\s+execute\s+this\s+in\s+production/i);
    expect(rollbackSql).not.toMatch(/DROP\s+EXTENSION\s+IF\s+EXISTS\s+pgcrypto/i);
    expect(rollbackSql).not.toMatch(/DROP\s+TABLE\s+IF\s+EXISTS\s+auth\.users/i);

    const idxDropEvents = rollbackSql.indexOf(
      "DROP TABLE IF EXISTS public.recommendation_events",
    );
    const idxDropRpc = rollbackSql.indexOf(
      "DROP FUNCTION IF EXISTS public.activate_model_version(TEXT)",
    );
    const idxDropView = rollbackSql.indexOf(
      "DROP VIEW IF EXISTS public.public_model_versions",
    );
    const idxDropModels = rollbackSql.indexOf(
      "DROP TABLE IF EXISTS public.model_versions",
    );
    const idxDropProfiles = rollbackSql.indexOf(
      "DROP TABLE IF EXISTS public.profiles",
    );
    const idxDropSetUpdatedAt = rollbackSql.indexOf(
      "DROP FUNCTION IF EXISTS public.set_updated_at()",
    );

    expect(idxDropEvents).toBeGreaterThan(-1);
    expect(idxDropEvents).toBeLessThan(idxDropModels);
    expect(idxDropRpc).toBeLessThan(idxDropModels);
    expect(idxDropView).toBeLessThan(idxDropModels);
    expect(idxDropModels).toBeLessThan(idxDropSetUpdatedAt);
    expect(idxDropProfiles).toBeLessThan(idxDropSetUpdatedAt);
  });
});
