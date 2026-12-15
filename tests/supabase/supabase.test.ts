import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  getPublicEnv,
  getSupabasePublicConfig,
  requireSupabasePublicConfig,
  SupabaseNotConfiguredError,
} from "@/lib/env";
import {
  getEnvStatus,
  getServerEnv,
  requireSupabaseServiceRoleKey,
  requireTmdbReadAccessToken,
  ServerSecretMissingError,
} from "@/lib/env.server";
import {
  createSupabaseBrowserClient,
  resetSupabaseBrowserClientCache,
} from "@/lib/supabase/client";
import {
  activateModelVersion,
  createSupabaseAdminClient,
  publishModelVersion,
} from "@/lib/supabase/admin";
import {
  createSupabaseServerClient,
  getActivePublicModelMetadata,
  getAuthenticatedUser,
  SupabaseAuthServiceError,
} from "@/lib/supabase/server";
import {
  applySessionStateToRedirect,
  isStaticAssetPath,
  sanitizeInternalRedirectPath,
  updateSupabaseSession,
} from "@/lib/supabase/session";
import {
  fetchActivePublicModelMetadata,
  recordRecommendationEvent,
} from "@/lib/supabase/queries";

const mockCookieStore = {
  getAll: vi.fn(() => [{ name: "sb-access-token", value: "token-123" }]),
  set: vi.fn(),
};

const mockCreateBrowserClient = vi.fn();
const mockCreateServerClient = vi.fn();
const mockCreateJsClient = vi.fn();

vi.mock("next/headers", () => ({
  cookies: vi.fn(async () => mockCookieStore),
}));

vi.mock("@supabase/ssr", () => ({
  createBrowserClient: (...args: unknown[]) => mockCreateBrowserClient(...args),
  createServerClient: (...args: unknown[]) => mockCreateServerClient(...args),
}));

vi.mock("@supabase/supabase-js", () => ({
  createClient: (...args: unknown[]) => mockCreateJsClient(...args),
}));

describe("Phase 3.1 Environment Validation & Supabase Integration", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    vi.clearAllMocks();
    resetSupabaseBrowserClientCache();
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    resetSupabaseBrowserClientCache();
  });

  describe("Environment Validation", () => {
    it("rejects malformed Supabase URLs and missing credentials safely", () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "ftp://invalid-url";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "   ";
      delete process.env.TMDB_READ_ACCESS_TOKEN;
      delete process.env.SUPABASE_SERVICE_ROLE_KEY;

      expect(getPublicEnv().supabaseUrl).toBeNull();
      expect(getPublicEnv().supabaseAnonKey).toBeNull();
      expect(getSupabasePublicConfig()).toBeNull();
      expect(() => requireSupabasePublicConfig()).toThrow(
        SupabaseNotConfiguredError,
      );
      expect(() => requireTmdbReadAccessToken()).toThrow(
        ServerSecretMissingError,
      );
      expect(() => requireSupabaseServiceRoleKey()).toThrow(
        ServerSecretMissingError,
      );
    });

    it("normalizes trailing slashes on valid URLs and reports env readiness", () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co///";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key-value";
      process.env.NEXT_PUBLIC_SITE_URL = "https://cinemind.app/";
      process.env.TMDB_READ_ACCESS_TOKEN = "tmdb-jwt";
      process.env.SUPABASE_SERVICE_ROLE_KEY = "service-role-secret";
      process.env.ML_ARTIFACTS_DIR = "D:\\private\\secret-path\\artifacts";

      const config = requireSupabasePublicConfig();
      const serverEnv = getServerEnv();
      const status = getEnvStatus();

      expect(config).toEqual({
        url: "https://demo.supabase.co",
        anonKey: "anon-key-value",
        siteUrl: "https://cinemind.app",
      });
      expect(serverEnv.tmdbReadAccessToken).toBe("tmdb-jwt");
      expect(serverEnv.supabaseServiceRoleKey).toBe("service-role-secret");
      expect(serverEnv.mlArtifactsDir).toBe(
        "D:\\private\\secret-path\\artifacts",
      );
      expect(status).toEqual({
        tmdbConfigured: true,
        supabaseConfigured: true,
        mlArtifactsConfigured: true,
        missingKeys: [],
      });
      expect(JSON.stringify(status)).not.toContain("secret-path");
    });
  });

  describe("Browser, Server & Admin Clients", () => {
    it("returns null clients when credentials are missing (Guest/Offline safe)", async () => {
      delete process.env.NEXT_PUBLIC_SUPABASE_URL;
      delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
      delete process.env.SUPABASE_SERVICE_ROLE_KEY;

      expect(createSupabaseBrowserClient()).toBeNull();
      expect(await createSupabaseServerClient()).toBeNull();
      expect(await getAuthenticatedUser()).toBeNull();
      expect(createSupabaseAdminClient()).toBeNull();
    });

    it("creates a cached browser client with public anon credentials", () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";

      const fakeBrowserClient = { auth: {} };
      mockCreateBrowserClient.mockReturnValue(fakeBrowserClient);

      const first = createSupabaseBrowserClient();
      const second = createSupabaseBrowserClient();

      expect(first).toBe(fakeBrowserClient);
      expect(second).toBe(fakeBrowserClient);
      expect(mockCreateBrowserClient).toHaveBeenCalledTimes(1);
      expect(mockCreateBrowserClient).toHaveBeenCalledWith(
        "https://demo.supabase.co",
        "anon-key",
      );
    });

    it("creates a server client with async cookies() and verifies user via getUser()", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";

      const fakeUser = { id: "user-123", email: "viewer@example.com" };
      const mockGetUser = vi.fn().mockResolvedValue({
        data: { user: fakeUser },
        error: null,
      });

      mockCreateServerClient.mockImplementation((_url, _key, options) => {
        expect(options.cookies.getAll()).toEqual([
          { name: "sb-access-token", value: "token-123" },
        ]);
        // Ensure read-only Server Component cookie throws are caught gracefully
        mockCookieStore.set.mockImplementationOnce(() => {
          throw new Error("Read-only cookies in Server Component");
        });
        expect(() =>
          options.cookies.setAll(
            [{ name: "sb-refresh", value: "abc", options: { path: "/" } }],
            {},
          ),
        ).not.toThrow();

        return { auth: { getUser: mockGetUser } };
      });

      const user = await getAuthenticatedUser();
      expect(user).toEqual(fakeUser);
      expect(mockGetUser).toHaveBeenCalledTimes(1);

      // Missing/invalid visitor session -> cleanly null (guest)
      mockGetUser.mockResolvedValueOnce({
        data: { user: null },
        error: { name: "AuthSessionMissingError", status: 400, message: "Auth session missing!" },
      });
      expect(await getAuthenticatedUser()).toBeNull();

      // Real Auth 5xx / AuthRetryableFetchError / thrown network error -> throws SupabaseAuthServiceError
      mockGetUser.mockResolvedValueOnce({
        data: { user: null },
        error: { name: "AuthRetryableFetchError", status: 503, message: "Upstream unavailable" },
      });
      await expect(getAuthenticatedUser()).rejects.toThrow(
        SupabaseAuthServiceError,
      );

      mockGetUser.mockRejectedValueOnce(new Error("ECONNRESET"));
      await expect(getAuthenticatedUser()).rejects.toThrow(
        SupabaseAuthServiceError,
      );
    });

    it("separates admin service-role client and requires service-role key for model publishing", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
      delete process.env.SUPABASE_SERVICE_ROLE_KEY;

      await expect(
        publishModelVersion({
          version_tag: "bpr-v1.0.0",
          algorithm: "pytorch_bpr_mf",
        }),
      ).rejects.toThrow("SUPABASE_SERVICE_ROLE_KEY is missing");

      process.env.SUPABASE_SERVICE_ROLE_KEY = "service-role-secret";
      mockCreateJsClient.mockReturnValue({ from: vi.fn() });

      const admin = createSupabaseAdminClient();
      expect(admin).not.toBeNull();
      expect(mockCreateJsClient).toHaveBeenCalledWith(
        "https://demo.supabase.co",
        "service-role-secret",
        expect.objectContaining({
          auth: {
            persistSession: false,
            autoRefreshToken: false,
            detectSessionInUrl: false,
          },
        }),
      );
    });

    it("activates models atomically through activate_model_version RPC without non-atomic updates", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
      process.env.SUPABASE_SERVICE_ROLE_KEY = "service-role-secret";

      const updateSpy = vi.fn();
      const rpcSingle = vi.fn().mockResolvedValue({
        data: {
          id: "m-110",
          version_tag: "bpr-ml25m-v1.1.0",
          algorithm: "bpr_mf",
          framework: "pytorch_bpr_mf",
          training_sources: ["movielens_25m", "tmdb_metadata"],
          embedding_dim: 64,
          user_count: null,
          item_count: 51203,
          artifact_path: null,
          metrics: {},
          is_active: true,
          trained_at: "2026-12-12T16:45:47Z",
          created_at: "2026-12-12T16:45:47Z",
          updated_at: "2026-12-12T16:45:47Z",
        },
        error: null,
      });
      const rpc = vi.fn(() => ({ single: rpcSingle }));

      const upsertSingle = vi.fn().mockResolvedValue({
        data: {
          id: "m-110",
          version_tag: "bpr-ml25m-v1.1.0",
          algorithm: "bpr_mf",
          is_active: false,
        },
        error: null,
      });
      const upsertSelect = vi.fn(() => ({ single: upsertSingle }));
      const upsert = vi.fn(() => ({ select: upsertSelect }));
      const from = vi.fn(() => ({ upsert, update: updateSpy }));

      mockCreateJsClient.mockReturnValue({ from, rpc });

      const activated = await publishModelVersion({
        version_tag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        is_active: true,
      });

      expect(activated.is_active).toBe(true);
      expect(upsert).toHaveBeenCalledWith(
        {
          version_tag: "bpr-ml25m-v1.1.0",
          algorithm: "bpr_mf",
        },
        { onConflict: "version_tag" },
      );
      expect(rpc).toHaveBeenCalledWith("activate_model_version", {
        p_version_tag: "bpr-ml25m-v1.1.0",
      });
      expect(updateSpy).not.toHaveBeenCalled();

      // Failing RPC must surface error immediately without falling back to multi-query updates
      rpcSingle.mockResolvedValueOnce({
        data: null,
        error: { message: "Model version missing-v9 does not exist." },
      });
      await expect(activateModelVersion("missing-v9")).rejects.toThrow(
        "Failed to atomically activate model version missing-v9",
      );
      expect(updateSpy).not.toHaveBeenCalled();

      // Registering inactive version must NOT call activation RPC
      rpc.mockClear();
      await publishModelVersion({
        version_tag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        is_active: false,
      });
      expect(rpc).not.toHaveBeenCalled();
    });

    it("preserves idempotent active state and fails safely across publish/republish/RPC-failure scenarios", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
      process.env.SUPABASE_SERVICE_ROLE_KEY = "service-role-secret";

      type Row = {
        id: string;
        version_tag: string;
        algorithm: string;
        framework: string;
        training_sources: string[];
        embedding_dim: number | null;
        user_count: number | null;
        item_count: number | null;
        artifact_path: string | null;
        metrics: Record<string, unknown>;
        is_active: boolean;
        trained_at: string;
        created_at: string;
        updated_at: string;
      };

      const table = new Map<string, Row>([
        [
          "bpr-ml25m-v1.0.0",
          {
            id: "m-100",
            version_tag: "bpr-ml25m-v1.0.0",
            algorithm: "bpr_mf",
            framework: "pytorch_bpr_mf",
            training_sources: ["movielens_25m"],
            embedding_dim: 64,
            user_count: null,
            item_count: 51203,
            artifact_path: null,
            metrics: {},
            is_active: true,
            trained_at: "2026-12-12T08:43:59Z",
            created_at: "2026-12-12T08:43:59Z",
            updated_at: "2026-12-12T08:43:59Z",
          },
        ],
      ]);

      const upsertPayloads: Array<Record<string, unknown>> = [];
      const rpcPayloads: Array<{ fn: string; args: Record<string, unknown> }> = [];
      const activeSnapshotAtUpsert: Array<{ tag: string; isActiveAfterUpsert: boolean }> = [];
      const updateSpy = vi.fn();
      let failNextRpcMessage: string | null = null;

      const from = vi.fn((tableName: string) => {
        expect(tableName).toBe("model_versions");
        return {
          update: updateSpy,
          upsert: vi.fn((payload: Record<string, unknown>) => {
            upsertPayloads.push({ ...payload });
            const tag = String(payload.version_tag);
            const existing = table.get(tag);
            const nextRow: Row = existing
              ? {
                  ...existing,
                  algorithm: String(payload.algorithm ?? existing.algorithm),
                  training_sources:
                    (payload.training_sources as string[] | undefined) ??
                    existing.training_sources,
                  is_active:
                    Object.hasOwn(payload, "is_active")
                      ? Boolean(payload.is_active)
                      : existing.is_active,
                }
              : {
                  id: `m-${table.size + 1}`,
                  version_tag: tag,
                  algorithm: String(payload.algorithm),
                  framework: String(payload.framework ?? "pytorch_bpr_mf"),
                  training_sources:
                    (payload.training_sources as string[] | undefined) ?? [],
                  embedding_dim:
                    (payload.embedding_dim as number | null | undefined) ?? null,
                  user_count: null,
                  item_count:
                    (payload.item_count as number | null | undefined) ?? null,
                  artifact_path: null,
                  metrics:
                    (payload.metrics as Record<string, unknown> | undefined) ?? {},
                  // PostgreSQL DEFAULT FALSE applies ONLY on insert
                  is_active:
                    Object.hasOwn(payload, "is_active")
                      ? Boolean(payload.is_active)
                      : false,
                  trained_at: "2026-12-12T16:45:47Z",
                  created_at: "2026-12-12T16:45:47Z",
                  updated_at: "2026-12-12T16:45:47Z",
                };
            table.set(tag, nextRow);
            activeSnapshotAtUpsert.push({
              tag,
              isActiveAfterUpsert: nextRow.is_active,
            });
            return {
              select: () => ({
                single: async () => ({ data: { ...nextRow }, error: null }),
              }),
            };
          }),
        };
      });

      const rpc = vi.fn((fn: string, args: Record<string, unknown>) => {
        rpcPayloads.push({ fn, args: { ...args } });
        return {
          single: async () => {
            if (failNextRpcMessage) {
              const msg = failNextRpcMessage;
              failNextRpcMessage = null;
              return { data: null, error: { message: msg } };
            }
            const tag = String(args.p_version_tag);
            const target = table.get(tag);
            if (!target) {
              return {
                data: null,
                error: { message: `Model version ${tag} does not exist.` },
              };
            }
            for (const [k, r] of table.entries()) {
              table.set(k, { ...r, is_active: k === tag });
            }
            const updated = table.get(tag)!;
            return { data: { ...updated }, error: null };
          },
        };
      });

      mockCreateJsClient.mockReturnValue({ from, rpc });

      // 1. Publish new version with explicit is_active: false -> stays inactive, no RPC
      const inactiveNew = await publishModelVersion({
        version_tag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        is_active: false,
      });
      expect(inactiveNew.is_active).toBe(false);
      expect(upsertPayloads.at(-1)).toMatchObject({
        version_tag: "bpr-ml25m-v1.1.0",
        is_active: false,
      });
      expect(rpcPayloads).toHaveLength(0);
      expect(table.get("bpr-ml25m-v1.0.0")?.is_active).toBe(true);

      // 2. Publish new version WITHOUT requesting activation (is_active omitted) -> inactive, no RPC
      const defaultInactive = await publishModelVersion({
        version_tag: "bpr-ml25m-v1.1.1-draft",
        algorithm: "bpr_mf",
      });
      expect(defaultInactive.is_active).toBe(false);
      expect(Object.hasOwn(upsertPayloads.at(-1)!, "is_active")).toBe(false);
      expect(rpcPayloads).toHaveLength(0);
      expect(table.get("bpr-ml25m-v1.0.0")?.is_active).toBe(true);

      // 3. Republish inactive v1.1.0 with is_active: true -> activates via RPC cleanly
      const activatedV110 = await publishModelVersion({
        version_tag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        training_sources: ["movielens_25m", "tmdb_metadata"],
        is_active: true,
      });
      expect(Object.hasOwn(upsertPayloads.at(-1)!, "is_active")).toBe(false);
      expect(activatedV110.is_active).toBe(true);
      expect(table.get("bpr-ml25m-v1.1.0")?.is_active).toBe(true);
      expect(table.get("bpr-ml25m-v1.0.0")?.is_active).toBe(false);
      expect(rpcPayloads.at(-1)).toEqual({
        fn: "activate_model_version",
        args: { p_version_tag: "bpr-ml25m-v1.1.0" },
      });

      // 4. Republish ALREADY-ACTIVE v1.1.0 with is_active: true:
      //    upsert must NOT send is_active: false and must NOT deactivate row even transiently
      const republishedV110 = await publishModelVersion({
        version_tag: "  bpr-ml25m-v1.1.0  ",
        algorithm: "bpr_mf",
        training_sources: ["movielens_25m", "tmdb_metadata"],
        is_active: true,
      });
      expect(upsertPayloads.at(-1)).toEqual({
        version_tag: "bpr-ml25m-v1.1.0",
        algorithm: "bpr_mf",
        training_sources: ["movielens_25m", "tmdb_metadata"],
      });
      expect(Object.hasOwn(upsertPayloads.at(-1)!, "is_active")).toBe(false);
      expect(activeSnapshotAtUpsert.at(-1)).toEqual({
        tag: "bpr-ml25m-v1.1.0",
        isActiveAfterUpsert: true,
      });
      expect(republishedV110.is_active).toBe(true);

      // 5. Simulate RPC failure while republishing the active v1.1.0 -> remains active
      failNextRpcMessage = "Simulated DB lock timeout";
      await expect(
        publishModelVersion({
          version_tag: "bpr-ml25m-v1.1.0",
          algorithm: "bpr_mf",
          is_active: true,
        }),
      ).rejects.toThrow("Simulated DB lock timeout");
      expect(table.get("bpr-ml25m-v1.1.0")?.is_active).toBe(true);
      expect(table.get("bpr-ml25m-v1.0.0")?.is_active).toBe(false);
      expect(updateSpy).not.toHaveBeenCalled();

      // 6. Simulate RPC failure when promoting another version (v1.2.0) -> preserves active v1.1.0
      failNextRpcMessage = "Simulated promotion failure";
      await expect(
        publishModelVersion({
          version_tag: "bpr-ml25m-v1.2.0",
          algorithm: "bpr_mf",
          is_active: true,
        }),
      ).rejects.toThrow("Simulated promotion failure");
      expect(table.get("bpr-ml25m-v1.1.0")?.is_active).toBe(true);
      expect(table.get("bpr-ml25m-v1.2.0")?.is_active).toBe(false);
      expect(updateSpy).not.toHaveBeenCalled();
    });
  });

  describe("Next.js 16 Session Proxy & Redirect Safety", () => {
    it("identifies static assets and sanitizes internal redirects", () => {
      expect(isStaticAssetPath("/_next/static/chunks/main.js")).toBe(true);
      expect(isStaticAssetPath("/poster.webp")).toBe(true);
      expect(isStaticAssetPath("/discover")).toBe(false);

      expect(sanitizeInternalRedirectPath("/library?tab=seen")).toBe(
        "/library?tab=seen",
      );
      expect(sanitizeInternalRedirectPath("//evil.com")).toBe("/");
      expect(sanitizeInternalRedirectPath("https://evil.com")).toBe("/");
      expect(sanitizeInternalRedirectPath(null)).toBe("/");
    });

    it("skips Supabase calls on static assets and when unconfigured", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";

      const staticReq = new NextRequest(
        "http://localhost:3000/_next/static/chunk.js",
      );
      await updateSupabaseSession(staticReq);
      expect(mockCreateServerClient).not.toHaveBeenCalled();

      delete process.env.NEXT_PUBLIC_SUPABASE_URL;
      const appReq = new NextRequest("http://localhost:3000/");
      await updateSupabaseSession(appReq);
      expect(mockCreateServerClient).not.toHaveBeenCalled();
    });

    it("preserves refreshed cookies and headers across session updates and redirects", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";

      mockCreateServerClient.mockImplementation((_url, _key, options) => ({
        auth: {
          getUser: vi.fn(async () => {
            options.cookies.setAll(
              [
                {
                  name: "sb-access-token",
                  value: "refreshed-jwt",
                  options: { path: "/", httpOnly: true },
                },
              ],
              {
                "Cache-Control": "private, no-cache, no-store",
              },
            );
            return { data: { user: { id: "u1" } }, error: null };
          }),
        },
      }));

      const req = new NextRequest("http://localhost:3000/discover");
      const res = await updateSupabaseSession(req);

      expect(res.cookies.get("sb-access-token")?.value).toBe("refreshed-jwt");
      expect(res.headers.get("Cache-Control")).toBe(
        "private, no-cache, no-store",
      );

      const redirectRes = applySessionStateToRedirect(
        res,
        "http://localhost:3000/auth/login",
      );
      expect(redirectRes.status).toBe(307);
      expect(redirectRes.cookies.get("sb-access-token")?.value).toBe(
        "refreshed-jwt",
      );
      expect(redirectRes.headers.get("Cache-Control")).toBe(
        "private, no-cache, no-store",
      );
    });
  });

  describe("Typed Query Helpers (Safe Projection & Append-Only Telemetry)", () => {
    it("reads safe public model metadata from public_model_versions view", async () => {
      const maybeSingle = vi.fn().mockResolvedValue({
        data: {
          id: "m1",
          version_tag: "bpr-v1",
          algorithm: "pytorch_bpr_mf",
          framework: "pytorch_bpr_mf",
          is_active: true,
          trained_at: "2026-12-12T00:00:00Z",
        },
        error: null,
      });
      const eq = vi.fn(() => ({ maybeSingle }));
      const select = vi.fn(() => ({ eq }));
      const from = vi.fn(() => ({ select }));

      const result = await fetchActivePublicModelMetadata({ from } as never);

      expect(from).toHaveBeenCalledWith("public_model_versions");
      expect(select).toHaveBeenCalledWith(
        "id, version_tag, algorithm, framework, is_active, trained_at",
      );
      expect(result?.version_tag).toBe("bpr-v1");
    });

    it("uses non-privileged server client (never service-role) for inference metadata reads", async () => {
      process.env.NEXT_PUBLIC_SUPABASE_URL = "https://demo.supabase.co";
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
      delete process.env.SUPABASE_SERVICE_ROLE_KEY;

      const maybeSingle = vi.fn().mockResolvedValue({
        data: {
          id: "m1",
          version_tag: "bpr-v1",
          algorithm: "pytorch_bpr_mf",
          framework: "pytorch_bpr_mf",
          is_active: true,
          trained_at: "2026-12-12T00:00:00Z",
        },
        error: null,
      });
      const eq = vi.fn(() => ({ maybeSingle }));
      const select = vi.fn(() => ({ eq }));
      const from = vi.fn(() => ({ select }));

      mockCreateServerClient.mockReturnValue({ from });

      const result = await getActivePublicModelMetadata();

      expect(mockCreateServerClient).toHaveBeenCalledWith(
        "https://demo.supabase.co",
        "anon-key",
        expect.any(Object),
      );
      expect(mockCreateJsClient).not.toHaveBeenCalled();
      expect(from).toHaveBeenCalledWith("public_model_versions");
      expect(result?.version_tag).toBe("bpr-v1");
    });

    it("inserts append-only recommendation events", async () => {
      const insert = vi.fn().mockResolvedValue({ error: null });
      const from = vi.fn(() => ({ insert }));

      await recordRecommendationEvent({ from } as never, {
        user_id: "user-1",
        tmdb_id: 27205,
        media_type: "movie",
        event_type: "click",
        rank_position: 1,
        scoring_mode: "content_only_fallback",
      });

      expect(from).toHaveBeenCalledWith("recommendation_events");
      expect(insert).toHaveBeenCalledTimes(1);
    });
  });
});
