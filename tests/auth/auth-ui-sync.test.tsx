import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AuthForm } from "@/components/auth/AuthForm";
import { AuthProvider } from "@/components/auth/AuthProvider";
import { AuthSessionBar } from "@/components/auth/AuthSessionBar";
import {
  GUEST_LIBRARY_STORAGE_KEY,
  readGuestLibrarySnapshot,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";

const mockRouterPush = vi.fn();
const mockRouterRefresh = vi.fn();

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: mockRouterPush,
    refresh: mockRouterRefresh,
  }),
}));

describe("Task 11.7 Auth UI, Session Context & Guest Sync Integration", () => {
  const originalEnv = { ...process.env };
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    process.env.NEXT_PUBLIC_SITE_URL = "http://localhost:3000";
  });

  afterEach(() => {
    cleanup();
    globalThis.fetch = originalFetch;
    process.env = { ...originalEnv };
    vi.restoreAllMocks();
  });

  function createMockAuthClient(options: {
    readonly initialUser?: { id: string; email?: string | null } | null;
    readonly signInError?: { message: string; status: number } | null;
    readonly signUpNeedsConfirmation?: boolean;
    readonly signOutError?: { message: string; status: number } | null;
  }) {
    let currentUser = options.initialUser ?? null;
    let authListener: ((event: string, session: unknown) => void) | null = null;

    const getUser = vi.fn(async () => ({
      data: { user: currentUser },
      error: null,
    }));

    const signInWithPassword = vi.fn(async ({ email }: { email: string }) => {
      if (options.signInError) {
        return { data: { user: null, session: null }, error: options.signInError };
      }
      currentUser = { id: "auth-user-1", email };
      authListener?.("SIGNED_IN", { user: currentUser });
      return { data: { user: currentUser, session: { access_token: "ok" } }, error: null };
    });

    const signUp = vi.fn(async ({ email }: { email: string }) => {
      if (options.signUpNeedsConfirmation) {
        return { data: { user: { id: "pending-user", email }, session: null }, error: null };
      }
      currentUser = { id: "auth-user-new", email };
      return { data: { user: currentUser, session: { access_token: "ok" } }, error: null };
    });

    const signInWithOAuth = vi.fn(async () => ({
      data: { provider: "google", url: "https://accounts.google.com/o/oauth2/auth" },
      error: null,
    }));

    const signOut = vi.fn(async () => {
      if (options.signOutError) {
        return { error: options.signOutError };
      }
      currentUser = null;
      authListener?.("SIGNED_OUT", null);
      return { error: null };
    });

    const client = {
      auth: {
        getUser,
        signInWithPassword,
        signUp,
        signInWithOAuth,
        signOut,
        onAuthStateChange: vi.fn((cb: (event: string, session: unknown) => void) => {
          authListener = cb;
          return {
            data: {
              subscription: {
                unsubscribe: vi.fn(),
              },
            },
          };
        }),
      },
    } as unknown as CineMindBrowserClient;

    return {
      client,
      emitAuthEvent: (event: string) => authListener?.(event, null),
      mocks: { getUser, signInWithPassword, signUp, signInWithOAuth, signOut },
    };
  }

  it("renders sign-up confirmation status and error banners without assuming an active session", async () => {
    const { client } = createMockAuthClient({
      initialUser: null,
      signUpNeedsConfirmation: true,
    });

    render(
      <AuthProvider supabaseClient={client}>
        <AuthSessionBar />
        <AuthForm
          mode="signup"
          initialAuthErrorCode="oauth_cancelled"
          supabaseClient={client}
        />
      </AuthProvider>,
    );

    expect(await screen.findByText(/Google sign-in was cancelled/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: "viewer@example.com" },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: "StrongPass99" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create Account" }));

    expect(
      await screen.findByText("Email Confirmation Required"),
    ).toBeInTheDocument();
    // Session bar remains Guest Mode because email confirmation is still pending
    expect(screen.getByText("Guest Mode")).toBeInTheDocument();
    const signInLinks = screen.getAllByRole("link", { name: "Sign In" });
    expect(signInLinks).toHaveLength(2);
    for (const link of signInLinks) {
      expect(link).toHaveAttribute("href", "/auth/login");
    }
  });

  it("triggers guest-to-cloud sync once upon verified login and preserves mid-sync local changes", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "/api/library/sync") {
        // Simulate a new entry written locally mid-sync
        const current = readGuestLibrarySnapshot(window.localStorage).envelope.data;
        writeGuestLibraryData(
          {
            ...current,
            seen: [
              ...current.seen,
              {
                tmdbId: 999,
                mediaType: "movie",
                title: "Added Mid-Sync",
                posterPath: null,
                genreIds: [18],
                overview: "",
                originalLanguage: "en",
                voteAverage: 8.1,
                feedback: "like",
                watchedAt: "2026-04-12T15:00:00.000Z",
              },
            ],
          },
          window.localStorage,
        );

        const body = JSON.parse(String(init?.body));
        return new Response(
          JSON.stringify({
            batchId: body.batchId ?? null,
            overallStatus: "synced",
            profile: {
              status: "synced",
              attempted: true,
              updated: true,
              preferences: {
                preferredGenres: [28],
                preferredLanguages: ["en"],
                region: "IN",
                onboardingCompleted: true,
              },
            },
            seen: {
              status: "synced",
              submittedCount: 1,
              insertedCount: 1,
              updatedCount: 0,
              preservedCloudCount: 0,
              failedEntries: [],
            },
            watchlist: {
              status: "skipped",
              submittedCount: 0,
              insertedCount: 0,
              updatedCount: 0,
              preservedCloudCount: 0,
              failedEntries: [],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url === "/api/library/profile") {
        return new Response(
          JSON.stringify({
            profileExists: true,
            username: null,
            preferences: {
              preferredGenres: [28],
              preferredLanguages: ["en"],
              region: "IN",
              onboardingCompleted: true,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.startsWith("/api/library/seen")) {
        return new Response(
          JSON.stringify({
            items: [
              {
                tmdbId: 550,
                mediaType: "movie",
                title: "Fight Club",
                posterPath: "/fc.jpg",
                genreIds: [18],
                overview: "Overview",
                originalLanguage: "en",
                voteAverage: 8.4,
                feedback: "like",
                watchedAt: "2026-04-10T10:00:00.000Z",
              },
            ],
            pagination: { page: 1, pageSize: 50, totalItems: 1, totalPages: 1 },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      throw new Error(`Unexpected URL ${url}`);
    });
    globalThis.fetch = fetchMock as typeof fetch;

    writeGuestLibraryData(
      {
        prefs: {
          preferredGenres: [28],
          preferredLanguages: ["en"],
          region: "IN",
          onboardingCompleted: true,
        },
        seen: [
          {
            tmdbId: 550,
            mediaType: "movie",
            title: "Fight Club",
            posterPath: "/fc.jpg",
            genreIds: [18],
            overview: "Overview",
            originalLanguage: "en",
            voteAverage: 8.4,
            feedback: "like",
            watchedAt: "2026-04-10T10:00:00.000Z",
          },
        ],
        watchlist: [],
      },
      window.localStorage,
    );

    const { client } = createMockAuthClient({ initialUser: null });

    render(
      <AuthProvider supabaseClient={client}>
        <AuthSessionBar />
        <AuthForm mode="login" supabaseClient={client} />
      </AuthProvider>,
    );

    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: "viewer@example.com" },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: "ValidPass1" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign In" }));

    expect(await screen.findByText("viewer@example.com")).toBeInTheDocument();
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.filter(([u]) => String(u) === "/api/library/sync"),
      ).toHaveLength(1);
    });

    // Synced item 550 removed, mid-sync entry 999 preserved cleanly!
    const remaining = readGuestLibrarySnapshot(window.localStorage).envelope.data;
    expect(remaining.seen.map((s) => s.tmdbId)).toEqual([999]);
  });

  it("skips sync requests when guest storage is empty and preserves guest data across sign-out", async () => {
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as typeof fetch;

    const { client } = createMockAuthClient({
      initialUser: { id: "user-auth-1", email: "signedin@example.com" },
    });

    render(
      <AuthProvider supabaseClient={client}>
        <AuthSessionBar />
      </AuthProvider>,
    );

    expect(await screen.findByText("signedin@example.com")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();

    // Add guest item locally before clicking sign-out, ensure sign-out preserves it and resets UI
    writeGuestLibraryData(
      {
        prefs: {
          preferredGenres: [35],
          preferredLanguages: [],
          region: "IN",
          onboardingCompleted: false,
        },
        seen: [],
        watchlist: [],
      },
      window.localStorage,
    );

    fireEvent.click(screen.getByRole("button", { name: "Sign Out" }));
    expect(await screen.findByText("Guest Mode")).toBeInTheDocument();
    expect(window.localStorage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();
    expect(mockRouterPush).toHaveBeenCalledWith("/");
  });

  it("handles partial/failed sync safely in UI without clearing guest storage", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/library/sync") {
        return new Response(
          JSON.stringify({ error: { code: "SYNC_FAILED" } }),
          { status: 500, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error(`Unexpected URL ${url}`);
    });
    globalThis.fetch = fetchMock as typeof fetch;

    writeGuestLibraryData(
      {
        prefs: {
          preferredGenres: [28],
          preferredLanguages: [],
          region: "IN",
          onboardingCompleted: true,
        },
        seen: [],
        watchlist: [],
      },
      window.localStorage,
    );

    const { client } = createMockAuthClient({
      initialUser: { id: "user-auth-2", email: "backup@example.com" },
    });

    render(
      <AuthProvider supabaseClient={client}>
        <AuthSessionBar />
      </AuthProvider>,
    );

    expect(
      await screen.findByText("Sync incomplete — local backup kept"),
    ).toBeInTheDocument();
    expect(window.localStorage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();
  });
});
