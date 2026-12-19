"use client";

import { useRouter } from "next/navigation";
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { signOutCurrentUser } from "@/lib/auth/client-auth";
import {
  type GuestSyncRunResult,
  handleGuestToAuthenticatedTransition,
} from "@/lib/guest/sync-client";
import { isRealAuthServiceFailure } from "@/lib/supabase/auth-utils";
import {
  type CineMindBrowserClient,
  createSupabaseBrowserClient,
} from "@/lib/supabase/client";

export type AuthSessionStatus =
  | "loading"
  | "authenticated"
  | "guest"
  | "unconfigured";

export interface VerifiedAuthUser {
  readonly id: string;
  readonly email: string | null;
}

export interface AuthContextValue {
  readonly status: AuthSessionStatus;
  readonly user: VerifiedAuthUser | null;
  readonly syncResult: GuestSyncRunResult | null;
  readonly authError: string | null;
  readonly isSigningOut: boolean;
  readonly refreshAuth: () => Promise<VerifiedAuthUser | null>;
  readonly signOut: () => Promise<boolean>;
}

const AuthContext = createContext<AuthContextValue | null>(null);
const AUTH_SESSION_CHECK_TIMEOUT_MS = 5_000;

async function getUserWithTimeout(
  client: CineMindBrowserClient,
  timeoutMs = AUTH_SESSION_CHECK_TIMEOUT_MS,
): Promise<
  | { readonly timedOut: true }
  | {
      readonly timedOut: false;
      readonly result: Awaited<ReturnType<CineMindBrowserClient["auth"]["getUser"]>>;
    }
> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      client.auth
        .getUser()
        .then((result) => ({ timedOut: false as const, result })),
      new Promise<{ readonly timedOut: true }>((resolve) => {
        timer = setTimeout(() => resolve({ timedOut: true }), timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}

export interface AuthProviderProps {
  readonly children: ReactNode;
  readonly supabaseClient?: CineMindBrowserClient | null;
}

export function AuthProvider({
  children,
  supabaseClient,
}: AuthProviderProps) {
  const router = useRouter();
  const [status, setStatus] = useState<AuthSessionStatus>("loading");
  const [user, setUser] = useState<VerifiedAuthUser | null>(null);
  const [syncResult, setSyncResult] = useState<GuestSyncRunResult | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [isSigningOut, setIsSigningOut] = useState(false);

  const previousVerifiedUserIdRef = useRef<string | null>(null);
  const authEpochRef = useRef(0);
  const resolveQueueRef = useRef<Promise<VerifiedAuthUser | null>>(
    Promise.resolve(null),
  );

  const resolveClient = useCallback((): CineMindBrowserClient | null => {
    if (supabaseClient !== undefined) {
      return supabaseClient;
    }
    return createSupabaseBrowserClient();
  }, [supabaseClient]);

  const verifyAndSyncSession = useCallback(async (): Promise<VerifiedAuthUser | null> => {
    const requestEpoch = ++authEpochRef.current;
    const task = resolveQueueRef.current.then(async () => {
      if (authEpochRef.current !== requestEpoch) {
        return null;
      }

      const client = resolveClient();
      if (!client) {
        if (authEpochRef.current !== requestEpoch) {
          return null;
        }
        previousVerifiedUserIdRef.current = null;
        setUser(null);
        setSyncResult(null);
        setAuthError(null);
        setStatus("unconfigured");
        return null;
      }

      try {
        const authAttempt = await getUserWithTimeout(client);
        if (authEpochRef.current !== requestEpoch) {
          return null;
        }

        if (authAttempt.timedOut) {
          previousVerifiedUserIdRef.current = null;
          setUser(null);
          setSyncResult(null);
          setAuthError(
            "Authentication check timed out. Continuing in Guest Mode.",
          );
          setStatus("guest");
          return null;
        }

        const { data, error } = authAttempt.result;
        if (error) {
          if (isRealAuthServiceFailure(error)) {
            setAuthError(
              "Unable to reach authentication service. Guest Mode remains available.",
            );
            // Never claim authenticated when verification failed.
            if (!previousVerifiedUserIdRef.current) {
              setUser(null);
              setStatus("guest");
            }
            return null;
          }

          previousVerifiedUserIdRef.current = null;
          setUser(null);
          setSyncResult(null);
          setAuthError(null);
          setStatus("guest");
          return null;
        }

        if (!data.user) {
          previousVerifiedUserIdRef.current = null;
          setUser(null);
          setSyncResult(null);
          setAuthError(null);
          setStatus("guest");
          return null;
        }

        const verifiedUser: VerifiedAuthUser = {
          id: data.user.id,
          email: data.user.email ?? null,
        };

        const previousUserId = previousVerifiedUserIdRef.current;
        previousVerifiedUserIdRef.current = verifiedUser.id;
        setUser(verifiedUser);
        setAuthError(null);
        setStatus("authenticated");

        if (previousUserId === null) {
          const transitionSync = await handleGuestToAuthenticatedTransition({
            previousUserId: null,
            nextUserId: verifiedUser.id,
          });
          if (authEpochRef.current !== requestEpoch) {
            return null;
          }
          if (transitionSync) {
            setSyncResult(transitionSync);
          }
        }

        return verifiedUser;
      } catch {
        if (authEpochRef.current !== requestEpoch) {
          return null;
        }
        setAuthError(
          "Authentication verification failed unexpectedly. Guest Mode remains available.",
        );
        if (!previousVerifiedUserIdRef.current) {
          setUser(null);
          setStatus("guest");
        }
        return null;
      }
    });

    resolveQueueRef.current = task.catch(() => null);
    return task;
  }, [resolveClient]);

  useEffect(() => {
    let active = true;
    const client = resolveClient();

    void verifyAndSyncSession();

    if (!client) {
      return;
    }

    const { data } = client.auth.onAuthStateChange((event) => {
      if (!active) {
        return;
      }
      if (event === "SIGNED_OUT") {
        authEpochRef.current += 1;
        previousVerifiedUserIdRef.current = null;
        setUser(null);
        setSyncResult(null);
        setAuthError(null);
        setStatus("guest");
        return;
      }

      if (
        event === "SIGNED_IN" ||
        event === "TOKEN_REFRESHED" ||
        event === "USER_UPDATED"
      ) {
        void verifyAndSyncSession();
      }
    });

    return () => {
      active = false;
      data.subscription.unsubscribe();
    };
  }, [resolveClient, verifyAndSyncSession]);

  const signOut = useCallback(async (): Promise<boolean> => {
    authEpochRef.current += 1;
    setIsSigningOut(true);
    setAuthError(null);

    try {
      const client = resolveClient();
      const result = await signOutCurrentUser({ supabase: client });
      if (result.status === "error") {
        setAuthError(result.message);
        return false;
      }

      // Invalidate authenticated UI state without touching guest localStorage
      previousVerifiedUserIdRef.current = null;
      setUser(null);
      setSyncResult(null);
      setStatus(client ? "guest" : "unconfigured");

      if (result.status === "signed_out") {
        router.push(result.redirectTo);
        router.refresh();
      }
      return true;
    } finally {
      setIsSigningOut(false);
    }
  }, [resolveClient, router]);

  const value = useMemo<AuthContextValue>(
    () => ({
      status,
      user,
      syncResult,
      authError,
      isSigningOut,
      refreshAuth: verifyAndSyncSession,
      signOut,
    }),
    [
      authError,
      isSigningOut,
      signOut,
      status,
      syncResult,
      user,
      verifyAndSyncSession,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider.");
  }
  return ctx;
}
