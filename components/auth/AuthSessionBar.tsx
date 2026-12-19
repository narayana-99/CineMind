"use client";

import Link from "next/link";
import { useAuth } from "@/components/auth/AuthProvider";

export function AuthSessionBar() {
  const { status, user, syncResult, authError, isSigningOut, signOut } =
    useAuth();

  return (
    <header className="border-b border-slate-800/80 bg-[#070A12]/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-4">
          <Link
            href="/"
            className="inline-flex items-center gap-2 text-base font-bold tracking-tight text-white transition-colors hover:text-amber-400"
          >
            <span
              aria-hidden="true"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md bg-[#E50914] text-xs font-extrabold text-white"
            >
              CM
            </span>
            <span>CineMind</span>
          </Link>
          <Link
            href="/library"
            className="rounded-lg border border-slate-800 bg-[#0F1624] px-3 py-1 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-600 hover:text-white"
          >
            My Library
          </Link>
        </div>

        <nav
          aria-label="Account and session navigation"
          className="flex flex-wrap items-center gap-2.5 text-sm"
        >
          {status === "loading" && (
            <span
              role="status"
              aria-label="Loading account session"
              className="inline-flex h-7 w-24 animate-pulse items-center justify-center rounded-lg border border-slate-800 bg-[#0F1624]"
            >
              <span className="sr-only">Loading account session</span>
            </span>
          )}

          {(status === "guest" || status === "unconfigured") && (
            <>
              <span className="rounded-full border border-slate-700 bg-[#0F1624] px-3 py-1 text-xs font-medium text-slate-300">
                {status === "unconfigured"
                  ? "Guest Mode (Offline)"
                  : "Guest Mode"}
              </span>
              <Link
                href="/auth/login"
                className="rounded-lg border border-slate-700 bg-[#0F1624] px-3.5 py-1.5 text-xs font-semibold text-slate-100 transition-colors hover:border-slate-500 hover:bg-slate-800"
              >
                Sign In
              </Link>
              <Link
                href="/auth/signup"
                className="rounded-lg bg-[#E50914] px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-red-700"
              >
                Create Account
              </Link>
            </>
          )}

          {status === "authenticated" && user && (
            <>
              {syncResult && syncResult.status === "synced" && (
                <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
                  Guest library synced
                </span>
              )}
              {syncResult &&
                (syncResult.status === "partial" ||
                  syncResult.status === "failed" ||
                  syncResult.status === "verification_failed") && (
                  <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300">
                    Sync incomplete — local backup kept
                  </span>
                )}
              <span className="max-w-[220px] truncate rounded-full border border-slate-700 bg-[#0F1624] px-3 py-1 text-xs text-slate-200">
                {user.email ?? "Signed in"}
              </span>
              <button
                type="button"
                disabled={isSigningOut}
                onClick={() => {
                  void signOut();
                }}
                className="cursor-pointer rounded-lg border border-slate-700 bg-[#0F1624] px-3.5 py-1.5 text-xs font-semibold text-slate-100 transition-colors hover:border-slate-500 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {isSigningOut ? "Signing Out..." : "Sign Out"}
              </button>
            </>
          )}
        </nav>
      </div>

      {authError && (
        <div
          role="alert"
          className="border-t border-amber-500/20 bg-amber-500/10 px-4 py-2 text-center text-xs text-amber-200"
        >
          {authError}
        </div>
      )}
    </header>
  );
}
