import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildAuthCallbackRedirectUrl,
  initiateGoogleOAuth,
  signInWithEmailPassword,
  signOutCurrentUser,
  signUpWithEmailPassword,
} from "@/lib/auth/client-auth";
import {
  GUEST_LIBRARY_STORAGE_KEY,
  readGuestLibrarySnapshot,
  writeGuestLibraryData,
} from "@/lib/guest/library-storage";
import type { CineMindBrowserClient } from "@/lib/supabase/client";

function createMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => {
      store.set(key, value);
    },
    removeItem: (key: string) => {
      store.delete(key);
    },
  };
}

describe("Task 11.7 Client Authentication (Email/Password, Google OAuth & Sign-Out)", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    process.env.NEXT_PUBLIC_SITE_URL = "https://cinemind.app";
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    vi.restoreAllMocks();
  });

  describe("Email / Password Sign-Up & Sign-In", () => {
    it("rejects invalid emails and weak passwords before invoking Supabase", async () => {
      const signUpMock = vi.fn();
      const signInMock = vi.fn();
      const mockClient = {
        auth: { signUp: signUpMock, signInWithPassword: signInMock },
      } as unknown as CineMindBrowserClient;

      const badEmail = await signUpWithEmailPassword({
        email: "not-an-email",
        password: "Password1",
        supabase: mockClient,
      });
      expect(badEmail.status).toBe("error");
      expect(signUpMock).not.toHaveBeenCalled();

      const shortPw = await signUpWithEmailPassword({
        email: "user@example.com",
        password: "Ab1",
        supabase: mockClient,
      });
      expect(shortPw.status).toBe("error");
      expect(signUpMock).not.toHaveBeenCalled();

      const lettersOnlyPw = await signUpWithEmailPassword({
        email: "user@example.com",
        password: "OnlyLettersPassword",
        supabase: mockClient,
      });
      expect(lettersOnlyPw.status).toBe("error");
      expect(signUpMock).not.toHaveBeenCalled();

      const emptySignIn = await signInWithEmailPassword({
        email: "user@example.com",
        password: "",
        supabase: mockClient,
      });
      expect(emptySignIn.status).toBe("error");
      expect(signInMock).not.toHaveBeenCalled();
    });

    it("normalizes email, sets safe callback URL, and handles confirmation-required sign-up", async () => {
      const signUpMock = vi.fn().mockResolvedValue({
        data: { user: { id: "u-new" }, session: null },
        error: null,
      });
      const mockClient = {
        auth: { signUp: signUpMock },
      } as unknown as CineMindBrowserClient;

      const res = await signUpWithEmailPassword({
        email: "  CinePhile@Example.COM ",
        password: "SecurePass42",
        nextPath: "/discover?genre=28",
        supabase: mockClient,
      });

      expect(signUpMock).toHaveBeenCalledWith({
        email: "cinephile@example.com",
        password: "SecurePass42",
        options: {
          emailRedirectTo:
            "https://cinemind.app/auth/callback?next=%2Fdiscover%3Fgenre%3D28",
        },
      });
      expect(res.status).toBe("confirmation_required");
    });

    it("supports valid sign-up with immediate session after getUser verification", async () => {
      const signUpMock = vi.fn().mockResolvedValue({
        data: { user: { id: "u-1" }, session: { access_token: "tok" } },
        error: null,
      });
      const getUserMock = vi.fn().mockResolvedValue({
        data: { user: { id: "u-1", email: "user@example.com" } },
        error: null,
      });
      const mockClient = {
        auth: { signUp: signUpMock, getUser: getUserMock },
      } as unknown as CineMindBrowserClient;

      const res = await signUpWithEmailPassword({
        email: "user@example.com",
        password: "Password123",
        supabase: mockClient,
      });

      expect(getUserMock).toHaveBeenCalledTimes(1);
      expect(res).toEqual({
        status: "authenticated",
        userId: "u-1",
        email: "user@example.com",
      });
    });

    it("signs in via password, verifies user via getUser(), and maps invalid credentials and outages safely", async () => {
      const signInMock = vi.fn().mockResolvedValue({
        data: { user: { id: "u-spoof" } },
        error: null,
      });
      const getUserMock = vi.fn().mockResolvedValue({
        data: { user: { id: "u-verified", email: "verified@example.com" } },
        error: null,
      });
      const mockClient = {
        auth: { signInWithPassword: signInMock, getUser: getUserMock },
      } as unknown as CineMindBrowserClient;

      const okRes = await signInWithEmailPassword({
        email: "Verified@Example.com",
        password: "Password123",
        supabase: mockClient,
      });
      expect(okRes).toEqual({
        status: "authenticated",
        userId: "u-verified",
        email: "verified@example.com",
      });

      // Invalid credentials
      signInMock.mockResolvedValueOnce({
        data: { user: null },
        error: { message: "Invalid login credentials", status: 400 },
      });
      const badCreds = await signInWithEmailPassword({
        email: "user@example.com",
        password: "WrongPassword1",
        supabase: mockClient,
      });
      expect(badCreds).toEqual({
        status: "error",
        message:
          "Invalid email or password. Please check your credentials and try again.",
      });

      // Upstream 5xx outage
      signInMock.mockResolvedValueOnce({
        data: { user: null },
        error: { message: "internal auth failure", status: 503 },
      });
      const outage = await signInWithEmailPassword({
        email: "user@example.com",
        password: "Password123",
        supabase: mockClient,
      });
      expect(outage.status).toBe("error");
      if (outage.status === "error") {
        expect(outage.message).toContain("temporarily unavailable");
        expect(outage.message).not.toContain("internal auth failure");
      }
    });
  });

  describe("Google OAuth Initiation", () => {
    it("calls signInWithOAuth with provider google, NEXT_PUBLIC_SITE_URL callback, and safe nextPath", async () => {
      const signInWithOAuth = vi.fn().mockResolvedValue({
        data: {
          provider: "google",
          url: "https://accounts.google.com/o/oauth2/auth?x=1",
        },
        error: null,
      });
      const mockClient = {
        auth: { signInWithOAuth },
      } as unknown as CineMindBrowserClient;

      const res = await initiateGoogleOAuth({
        nextPath: "/library?tab=watchlist",
        supabase: mockClient,
      });

      expect(signInWithOAuth).toHaveBeenCalledWith({
        provider: "google",
        options: {
          redirectTo:
            "https://cinemind.app/auth/callback?next=%2Flibrary%3Ftab%3Dwatchlist",
        },
      });
      expect(res).toEqual({
        status: "oauth_redirecting",
        url: "https://accounts.google.com/o/oauth2/auth?x=1",
      });

      // Unsafe open redirect is stripped cleanly
      expect(buildAuthCallbackRedirectUrl("https://evil.com")).toBe(
        "https://cinemind.app/auth/callback",
      );
    });

    it("handles provider initiation errors and unconfigured Supabase safely", async () => {
      const unconfigured = await initiateGoogleOAuth({ supabase: null });
      expect(unconfigured.status).toBe("unconfigured");

      const mockClient = {
        auth: {
          signInWithOAuth: vi.fn().mockResolvedValue({
            data: { url: null },
            error: { message: "oauth provider secret mismatch", status: 400 },
          }),
        },
      } as unknown as CineMindBrowserClient;

      const failed = await initiateGoogleOAuth({ supabase: mockClient });
      expect(failed.status).toBe("error");
      if (failed.status === "error") {
        expect(failed.message).not.toContain("oauth provider secret mismatch");
      }
    });
  });

  describe("Sign-Out", () => {
    it("calls supabase.auth.signOut(), handles errors, and preserves guest storage", async () => {
      const storage = createMemoryStorage();
      writeGuestLibraryData(
        {
          prefs: {
            preferredGenres: [28],
            preferredLanguages: ["en"],
            region: "IN",
            onboardingCompleted: true,
          },
          seen: [],
          watchlist: [],
        },
        storage,
      );

      const signOutMock = vi.fn().mockResolvedValue({ error: null });
      const mockClient = {
        auth: { signOut: signOutMock },
      } as unknown as CineMindBrowserClient;

      const ok = await signOutCurrentUser({ supabase: mockClient });
      expect(signOutMock).toHaveBeenCalledTimes(1);
      expect(ok).toEqual({ status: "signed_out", redirectTo: "/" });
      // Guest data remains untouched on sign-out!
      expect(storage.getItem(GUEST_LIBRARY_STORAGE_KEY)).not.toBeNull();
      expect(readGuestLibrarySnapshot(storage).envelope.data.prefs.preferredGenres).toEqual([28]);

      signOutMock.mockResolvedValueOnce({
        error: { message: "network timeout", status: 500 },
      });
      const fail = await signOutCurrentUser({ supabase: mockClient });
      expect(fail.status).toBe("error");
    });
  });
});
