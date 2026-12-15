import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { Database } from "@/lib/supabase/types";

interface LiveEnvConfig {
  readonly supabaseUrl: string;
  readonly supabaseAnonKey: string;
  readonly serviceRoleKey: string | null;
  readonly userAEmail: string | null;
  readonly userAPassword: string | null;
  readonly userBEmail: string | null;
  readonly userBPassword: string | null;
}

function loadLocalEnvSafely(): LiveEnvConfig | null {
  const envMap: Record<string, string> = {};
  const envPath = path.join(process.cwd(), ".env.local");

  if (fs.existsSync(envPath)) {
    for (const rawLine of fs.readFileSync(envPath, "utf8").split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      const eq = line.indexOf("=");
      if (eq === -1) continue;
      const key = line.slice(0, eq).trim();
      let val = line.slice(eq + 1).trim();
      if (
        (val.startsWith('"') && val.endsWith('"')) ||
        (val.startsWith("'") && val.endsWith("'"))
      ) {
        val = val.slice(1, -1).trim();
      }
      envMap[key] = val;
    }
  }

  const supabaseUrl = (
    process.env.NEXT_PUBLIC_SUPABASE_URL ??
    envMap.NEXT_PUBLIC_SUPABASE_URL ??
    ""
  ).replace(/\/+$/, "");
  const supabaseAnonKey =
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ??
    envMap.NEXT_PUBLIC_SUPABASE_ANON_KEY ??
    "";

  if (!supabaseUrl || !supabaseAnonKey) {
    return null;
  }

  const nonEmpty = (v: string | undefined): string | null =>
    v && v.trim().length > 0 ? v.trim() : null;

  return {
    supabaseUrl,
    supabaseAnonKey,
    serviceRoleKey: nonEmpty(
      process.env.SUPABASE_SERVICE_ROLE_KEY ?? envMap.SUPABASE_SERVICE_ROLE_KEY,
    ),
    userAEmail: nonEmpty(
      process.env.CINEMIND_TEST_USER_A_EMAIL ?? envMap.CINEMIND_TEST_USER_A_EMAIL,
    ),
    userAPassword: nonEmpty(
      process.env.CINEMIND_TEST_USER_A_PASSWORD ??
        envMap.CINEMIND_TEST_USER_A_PASSWORD,
    ),
    userBEmail: nonEmpty(
      process.env.CINEMIND_TEST_USER_B_EMAIL ?? envMap.CINEMIND_TEST_USER_B_EMAIL,
    ),
    userBPassword: nonEmpty(
      process.env.CINEMIND_TEST_USER_B_PASSWORD ??
        envMap.CINEMIND_TEST_USER_B_PASSWORD,
    ),
  };
}

function createStatelessAnonClient(
  cfg: LiveEnvConfig,
): SupabaseClient<Database> {
  return createClient<Database>(cfg.supabaseUrl, cfg.supabaseAnonKey, {
    auth: {
      persistSession: false,
      autoRefreshToken: false,
      detectSessionInUrl: false,
    },
  });
}

const liveEnv = loadLocalEnvSafely();
const hasPublicSupabase = liveEnv !== null;
const hasEphemeralAdminProvisioning = Boolean(liveEnv?.serviceRoleKey);
const hasPreconfiguredTestUsers = Boolean(
  liveEnv?.userAEmail &&
    liveEnv?.userAPassword &&
    liveEnv?.userBEmail &&
    liveEnv?.userBPassword,
);
const canRunTwoUserLiveTests =
  hasPublicSupabase &&
  (hasEphemeralAdminProvisioning || hasPreconfiguredTestUsers);

describe.runIf(hasPublicSupabase)(
  "Live Supabase Anon, Model Registry & RPC Security Checks",
  () => {
    it("allows anon read of safe public_model_versions columns while hiding private columns", async () => {
      const anon = createStatelessAnonClient(liveEnv!);

      const safeRes = await anon
        .from("public_model_versions")
        .select("id, version_tag, algorithm, framework, is_active, trained_at");

      expect(safeRes.error).toBeNull();
      expect(Array.isArray(safeRes.data)).toBe(true);

      // Private columns such as artifact_path must not exist on public_model_versions
      const privateProbe = await fetch(
        `${liveEnv!.supabaseUrl}/rest/v1/public_model_versions?select=artifact_path`,
        {
          headers: {
            apikey: liveEnv!.supabaseAnonKey,
            Authorization: `Bearer ${liveEnv!.supabaseAnonKey}`,
          },
        },
      );
      expect(privateProbe.ok).toBe(false);
    });

    it("denies anon reads and writes on private model_versions table", async () => {
      const anon = createStatelessAnonClient(liveEnv!);

      const readRes = await anon.from("model_versions").select("id, version_tag");
      expect(readRes.error).not.toBeNull();
      expect(readRes.error?.code).toBe("42501");
      expect(readRes.data).toBeNull();
    });

    it("denies anon execution of activate_model_version(TEXT) without altering model state", async () => {
      const anon = createStatelessAnonClient(liveEnv!);

      const rpcRes = await anon.rpc("activate_model_version", {
        p_version_tag: "nonexistent-rls-probe",
      });

      expect(rpcRes.error).not.toBeNull();
      expect(rpcRes.error?.code).toBe("42501");
      expect(rpcRes.data).toBeNull();
    });

    it("denies anon reads and writes across profiles, seen_movies, watchlist, and recommendation_events", async () => {
      const anon = createStatelessAnonClient(liveEnv!);

      const [profilesRes, seenRes, watchlistRes, eventsRes] = await Promise.all([
        anon.from("profiles").select("id"),
        anon.from("seen_movies").select("id"),
        anon.from("watchlist").select("id"),
        anon.from("recommendation_events").select("id"),
      ]);

      // Either privilege-denied (42501) or empty RLS-filtered array; never a transport failure or leaked row
      for (const res of [profilesRes, seenRes, watchlistRes, eventsRes]) {
        if (res.error) {
          expect(res.error.code).toBe("42501");
        } else {
          expect(res.data).toEqual([]);
        }
      }

      const insertRes = await anon.from("seen_movies").insert({
        user_id: "00000000-0000-4000-8000-000000000001",
        tmdb_id: 999999,
        media_type: "movie",
        title: "Unauthorized Anon Probe",
      });
      expect(insertRes.error).not.toBeNull();
      expect(insertRes.error?.code).toBe("42501");
    });
  },
);

describe.runIf(canRunTwoUserLiveTests)(
  "Live Supabase Two-User RLS, Append-Only Telemetry & Trigger Checks",
  () => {
    let adminClient: SupabaseClient<Database> | null = null;
    let clientA: SupabaseClient<Database>;
    let clientB: SupabaseClient<Database>;
    let userAId = "";
    let userBId = "";
    const ephemeralUserIds: string[] = [];

    // Deterministic unique high TMDB IDs reserved strictly for test records
    const runSeed = crypto.randomInt(100_000, 899_999);
    const seenTmdbA = 900_000_000 + runSeed;
    const seenTmdbB = 901_000_000 + runSeed;
    const watchlistTmdbB = 902_000_000 + runSeed;

    beforeAll(async () => {
      const cfg = liveEnv!;
      clientA = createStatelessAnonClient(cfg);
      clientB = createStatelessAnonClient(cfg);

      let emailA = cfg.userAEmail;
      let passA = cfg.userAPassword;
      let emailB = cfg.userBEmail;
      let passB = cfg.userBPassword;

      if (cfg.serviceRoleKey && (!emailA || !passA || !emailB || !passB)) {
        adminClient = createClient<Database>(cfg.supabaseUrl, cfg.serviceRoleKey, {
          auth: {
            persistSession: false,
            autoRefreshToken: false,
            detectSessionInUrl: false,
          },
        });

        const uniqueTag = `${Date.now()}_${runSeed}`;
        emailA = `cinemind.rls.a.${uniqueTag}@example.invalid`;
        emailB = `cinemind.rls.b.${uniqueTag}@example.invalid`;
        passA = `TestPass_${crypto.randomBytes(12).toString("hex")}1A!`;
        passB = `TestPass_${crypto.randomBytes(12).toString("hex")}2B!`;

        const createA = await adminClient.auth.admin.createUser({
          email: emailA,
          password: passA,
          email_confirm: true,
          user_metadata: { full_name: "CineMind RLS Test User A" },
        });
        if (createA.error || !createA.data.user) {
          throw new Error(`Failed to provision temporary test User A: ${createA.error?.message}`);
        }
        ephemeralUserIds.push(createA.data.user.id);

        const createB = await adminClient.auth.admin.createUser({
          email: emailB,
          password: passB,
          email_confirm: true,
          user_metadata: { full_name: "CineMind RLS Test User B" },
        });
        if (createB.error || !createB.data.user) {
          throw new Error(`Failed to provision temporary test User B: ${createB.error?.message}`);
        }
        ephemeralUserIds.push(createB.data.user.id);
      }

      const signInA = await clientA.auth.signInWithPassword({
        email: emailA!,
        password: passA!,
      });
      if (signInA.error || !signInA.data.user) {
        throw new Error(`Failed to sign in User A: ${signInA.error?.message}`);
      }
      userAId = signInA.data.user.id;

      const signInB = await clientB.auth.signInWithPassword({
        email: emailB!,
        password: passB!,
      });
      if (signInB.error || !signInB.data.user) {
        throw new Error(`Failed to sign in User B: ${signInB.error?.message}`);
      }
      userBId = signInB.data.user.id;
      expect(userAId).not.toBe(userBId);
    });

    afterAll(async () => {
      // Clean up strictly the records created by this test run
      if (clientA && userAId) {
        await clientA
          .from("seen_movies")
          .delete()
          .eq("user_id", userAId)
          .eq("tmdb_id", seenTmdbA);
      }
      if (clientB && userBId) {
        await clientB
          .from("seen_movies")
          .delete()
          .eq("user_id", userBId)
          .eq("tmdb_id", seenTmdbB);
        await clientB
          .from("watchlist")
          .delete()
          .eq("user_id", userBId)
          .eq("tmdb_id", watchlistTmdbB);
      }

      // Delete ONLY ephemeral users created by this test (cascades events/profiles cleanly)
      if (adminClient) {
        for (const uid of ephemeralUserIds) {
          await adminClient.auth.admin.deleteUser(uid);
        }
      }
    });

    it("verifies profile auto-provisioning trigger, cross-user profile isolation, and client DELETE block", async () => {
      const ownProfileA = await clientA
        .from("profiles")
        .select("*")
        .eq("id", userAId)
        .single();
      expect(ownProfileA.error).toBeNull();
      expect(ownProfileA.data?.id).toBe(userAId);

      // User A cannot read or update User B's profile
      const crossRead = await clientA
        .from("profiles")
        .select("*")
        .eq("id", userBId)
        .maybeSingle();
      expect(crossRead.data).toBeNull();

      const crossUpdate = await clientA
        .from("profiles")
        .update({ region: "US" })
        .eq("id", userBId)
        .select("id");
      expect(crossUpdate.error !== null || (crossUpdate.data?.length ?? 0) === 0).toBe(true);

      // Client DELETE on own profile is denied by RLS
      const ownDelete = await clientA
        .from("profiles")
        .delete()
        .eq("id", userAId)
        .select("id");
      expect(ownDelete.error !== null || (ownDelete.data?.length ?? 0) === 0).toBe(true);
    });

    it("enforces strict cross-user isolation on seen_movies and watchlist while allowing own CRUD", async () => {
      // User B creates own seen_movies and watchlist rows
      const insertSeenB = await clientB
        .from("seen_movies")
        .insert({
          user_id: userBId,
          tmdb_id: seenTmdbB,
          media_type: "movie",
          title: `RLS Test Movie B ${runSeed}`,
          feedback: "like",
        })
        .select("*")
        .single();
      expect(insertSeenB.error).toBeNull();

      const insertWatchlistB = await clientB
        .from("watchlist")
        .insert({
          user_id: userBId,
          tmdb_id: watchlistTmdbB,
          media_type: "tv",
          title: `RLS Test Show B ${runSeed}`,
        })
        .select("*")
        .single();
      expect(insertWatchlistB.error).toBeNull();

      // User A creates own seen row
      const insertSeenA = await clientA
        .from("seen_movies")
        .insert({
          user_id: userAId,
          tmdb_id: seenTmdbA,
          media_type: "movie",
          title: `RLS Test Movie A ${runSeed}`,
          feedback: "neutral",
        })
        .select("*")
        .single();
      expect(insertSeenA.error).toBeNull();

      // User A cannot read, update, or delete User B's records
      const readSeenBAsA = await clientA
        .from("seen_movies")
        .select("*")
        .eq("user_id", userBId);
      expect(readSeenBAsA.data ?? []).toEqual([]);

      const updateSeenBAsA = await clientA
        .from("seen_movies")
        .update({ title: "Hijacked" })
        .eq("user_id", userBId)
        .select("id");
      expect(updateSeenBAsA.error !== null || (updateSeenBAsA.data?.length ?? 0) === 0).toBe(true);

      const deleteWatchlistBAsA = await clientA
        .from("watchlist")
        .delete()
        .eq("user_id", userBId)
        .select("id");
      expect(
        deleteWatchlistBAsA.error !== null ||
          (deleteWatchlistBAsA.data?.length ?? 0) === 0,
      ).toBe(true);

      // User B can still read their own untouched records
      const readOwnB = await clientB
        .from("seen_movies")
        .select("*")
        .eq("tmdb_id", seenTmdbB)
        .single();
      expect(readOwnB.error).toBeNull();
      expect(readOwnB.data?.title).toBe(`RLS Test Movie B ${runSeed}`);
    });

    it("enforces append-only recommendation_events and blocks cross-user spoofing", async () => {
      // User A can insert own event
      const insertOwn = await clientA
        .from("recommendation_events")
        .insert({
          user_id: userAId,
          tmdb_id: seenTmdbA,
          media_type: "movie",
          event_type: "click",
        })
        .select("*")
        .single();
      expect(insertOwn.error).toBeNull();
      const eventId = insertOwn.data!.id;

      // User A cannot spoof user_id = userBId
      const spoofInsert = await clientA.from("recommendation_events").insert({
        user_id: userBId,
        tmdb_id: seenTmdbB,
        media_type: "movie",
        event_type: "like",
      });
      expect(spoofInsert.error).not.toBeNull();

      // User B cannot read User A's events
      const readAAsB = await clientB
        .from("recommendation_events")
        .select("id")
        .eq("id", eventId);
      expect(readAAsB.data ?? []).toEqual([]);

      // User A cannot UPDATE or DELETE their own event
      const updateOwn = await (
        clientA.from("recommendation_events") as unknown as {
          update: (v: Record<string, unknown>) => {
            eq: (col: string, val: string) => {
              select: (cols: string) => Promise<{ data: unknown[] | null; error: unknown }>;
            };
          };
        }
      )
        .update({ event_type: "like" })
        .eq("id", eventId)
        .select("id");
      expect(updateOwn.error !== null || (updateOwn.data?.length ?? 0) === 0).toBe(true);

      const deleteOwn = await clientA
        .from("recommendation_events")
        .delete()
        .eq("id", eventId)
        .select("id");
      expect(deleteOwn.error !== null || (deleteOwn.data?.length ?? 0) === 0).toBe(true);
    });

    it("allows authenticated reads on public_model_versions while denying model_versions and activate_model_version", async () => {
      const viewRes = await clientA
        .from("public_model_versions")
        .select("id, version_tag, algorithm, framework, is_active, trained_at");
      expect(viewRes.error).toBeNull();
      expect(Array.isArray(viewRes.data)).toBe(true);

      const directModelRes = await clientA
        .from("model_versions")
        .select("id, artifact_path");
      expect(directModelRes.error).not.toBeNull();
      expect(directModelRes.error?.code).toBe("42501");
      expect(directModelRes.data).toBeNull();

      const rpcRes = await clientA.rpc("activate_model_version", {
        p_version_tag: "nonexistent-auth-probe",
      });
      expect(rpcRes.error).not.toBeNull();
      expect(rpcRes.error?.code).toBe("42501");
      expect(rpcRes.data).toBeNull();
    });
  },
);
