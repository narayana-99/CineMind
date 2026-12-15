import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import HomePage from "@/app/page";
import { AuthProvider } from "@/components/auth/AuthProvider";
import { getPublicEnv } from "@/lib/env";
import { getEnvStatus, getServerEnv } from "@/lib/env.server";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    refresh: vi.fn(),
  }),
}));

describe("Phase 2 Foundation Smoke Tests", () => {
  const originalEnv = { ...process.env };

  afterEach(() => {
    process.env = { ...originalEnv };
  });

  it("handles missing environment variables without throwing", () => {
    delete process.env.TMDB_READ_ACCESS_TOKEN;
    delete process.env.NEXT_PUBLIC_SUPABASE_URL;
    delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
    delete process.env.NEXT_PUBLIC_SITE_URL;
    delete process.env.ML_ARTIFACTS_DIR;

    const publicEnv = getPublicEnv();
    const serverEnv = getServerEnv();
    const status = getEnvStatus();

    expect(publicEnv.supabaseUrl).toBeNull();
    expect(publicEnv.supabaseAnonKey).toBeNull();
    expect(publicEnv.siteUrl).toBe("http://localhost:3000");
    expect(serverEnv.tmdbReadAccessToken).toBeNull();
    expect(serverEnv.mlArtifactsDir).toBeNull();
    expect(status.tmdbConfigured).toBe(false);
    expect(status.supabaseConfigured).toBe(false);
    expect(status.mlArtifactsConfigured).toBe(false);
    expect(status.missingKeys).toEqual([
      "TMDB_READ_ACCESS_TOKEN",
      "NEXT_PUBLIC_SUPABASE_URL",
      "NEXT_PUBLIC_SUPABASE_ANON_KEY",
    ]);
  });

  it("renders the discovery HomePage cleanly without TMDB/Supabase credentials", async () => {
    delete process.env.TMDB_READ_ACCESS_TOKEN;
    delete process.env.NEXT_PUBLIC_SUPABASE_URL;
    delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

    const ui = await HomePage();
    render(<AuthProvider supabaseClient={null}>{ui}</AuthProvider>);

    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: "CineMind Discovery" }),
      ).toBeInTheDocument();
    });
    expect(screen.getByText("TMDB Catalog Not Configured")).toBeInTheDocument();
  });
});
