"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { type FormEvent, useState } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import { resolveSafeAuthErrorMessage } from "@/lib/auth/auth-errors";
import {
  initiateGoogleOAuth,
  signInInputSchema,
  signInWithEmailPassword,
  signUpInputSchema,
  signUpWithEmailPassword,
} from "@/lib/auth/client-auth";
import type { CineMindBrowserClient } from "@/lib/supabase/client";
import { sanitizeInternalRedirectPath } from "@/lib/supabase/session";

export interface AuthFormProps {
  readonly mode: "login" | "signup";
  readonly nextPath?: string | null;
  readonly initialAuthErrorCode?: string | null;
  readonly supabaseClient?: CineMindBrowserClient | null;
  readonly onOAuthRedirect?: (url: string) => void;
}

export function AuthForm({
  mode,
  nextPath,
  initialAuthErrorCode,
  supabaseClient,
  onOAuthRedirect,
}: AuthFormProps) {
  const router = useRouter();
  const { refreshAuth } = useAuth();

  const safeNext = sanitizeInternalRedirectPath(nextPath);
  const initialBannerError = resolveSafeAuthErrorMessage(initialAuthErrorCode);

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [formError, setFormError] = useState<string | null>(initialBannerError);
  const [confirmationMessage, setConfirmationMessage] = useState<string | null>(
    null,
  );
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isOAuthPending, setIsOAuthPending] = useState(false);

  const isSignUp = mode === "signup";
  const isBusy = isSubmitting || isOAuthPending;

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setFormError(null);
    setConfirmationMessage(null);

    const schema = isSignUp ? signUpInputSchema : signInInputSchema;
    const validation = schema.safeParse({ email, password });
    if (!validation.success) {
      setFormError(
        validation.error.issues[0]?.message ??
          "Please check your email and password.",
      );
      return;
    }

    setIsSubmitting(true);
    try {
      const result = isSignUp
        ? await signUpWithEmailPassword({
            email: validation.data.email,
            password: validation.data.password,
            nextPath: safeNext,
            supabase: supabaseClient,
          })
        : await signInWithEmailPassword({
            email: validation.data.email,
            password: validation.data.password,
            supabase: supabaseClient,
          });

      if (result.status === "error" || result.status === "unconfigured") {
        setFormError(result.message);
        return;
      }

      if (result.status === "confirmation_required") {
        setConfirmationMessage(result.message);
        setPassword("");
        return;
      }

      if (result.status === "authenticated") {
        await refreshAuth();
        router.push(safeNext);
        router.refresh();
      }
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleGoogleSignIn() {
    setFormError(null);
    setConfirmationMessage(null);
    setIsOAuthPending(true);

    try {
      const result = await initiateGoogleOAuth({
        nextPath: safeNext,
        supabase: supabaseClient,
      });

      if (result.status === "error" || result.status === "unconfigured") {
        setFormError(result.message);
        setIsOAuthPending(false);
        return;
      }

      if (result.status === "oauth_redirecting") {
        if (onOAuthRedirect) {
          onOAuthRedirect(result.url);
        } else {
          window.location.assign(result.url);
        }
      }
    } catch {
      setFormError("Unable to start Google sign-in. Please try again.");
      setIsOAuthPending(false);
    }
  }

  const switchHref =
    safeNext === "/"
      ? isSignUp
        ? "/auth/login"
        : "/auth/signup"
      : `${isSignUp ? "/auth/login" : "/auth/signup"}?next=${encodeURIComponent(safeNext)}`;

  return (
    <section className="mx-auto w-full max-w-md rounded-2xl border border-slate-800 bg-[#0F1624] p-6 shadow-2xl sm:p-8">
      <div className="mb-6">
        <p className="text-xs font-semibold uppercase tracking-wider text-amber-400">
          {isSignUp ? "New Account" : "Welcome Back"}
        </p>
        <h1 className="mt-1 text-2xl font-bold tracking-tight text-white">
          {isSignUp ? "Create your CineMind account" : "Sign in to CineMind"}
        </h1>
        <p className="mt-2 text-sm text-slate-300">
          {isSignUp
            ? "Sync your watchlist, seen history, and taste profile securely across sessions."
            : "Access your synced watchlist, personalized recommendations, and library."}
        </p>
      </div>

      {formError && (
        <div
          role="alert"
          className="mb-5 rounded-xl border border-red-500/30 bg-red-500/10 p-3.5 text-sm text-red-200"
        >
          {formError}
        </div>
      )}

      {confirmationMessage && (
        <div
          role="status"
          className="mb-5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-sm text-emerald-200"
        >
          <p className="font-semibold text-emerald-300">
            Email Confirmation Required
          </p>
          <p className="mt-1">{confirmationMessage}</p>
        </div>
      )}

      <button
        type="button"
        disabled={isBusy}
        onClick={() => {
          void handleGoogleSignIn();
        }}
        className="flex w-full cursor-pointer items-center justify-center gap-2.5 rounded-xl border border-slate-700 bg-[#070A12] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:border-slate-500 hover:bg-slate-900 disabled:cursor-not-allowed disabled:opacity-60"
      >
        <svg
          aria-hidden="true"
          className="h-4 w-4"
          viewBox="0 0 24 24"
          fill="none"
        >
          <path
            fill="#EA4335"
            d="M12 10.2v3.9h5.5c-.24 1.25-.96 2.31-2.04 3.02l3.3 2.56c1.92-1.77 3.04-4.38 3.04-7.48 0-.72-.07-1.41-.19-2.08H12z"
          />
          <path
            fill="#34A853"
            d="M12 22c2.75 0 5.06-.91 6.75-2.46l-3.3-2.56c-.91.61-2.08.97-3.45.97-2.65 0-4.89-1.79-5.69-4.2H2.9v2.64A10 10 0 0 0 12 22z"
          />
          <path
            fill="#FBBC05"
            d="M6.31 13.75A5.99 5.99 0 0 1 6 12c0-.61.11-1.2.31-1.75V7.61H2.9A10 10 0 0 0 2 12c0 1.61.39 3.13.9 4.39l3.41-2.64z"
          />
          <path
            fill="#4285F4"
            d="M12 6.05c1.5 0 2.84.51 3.9 1.52l2.92-2.92C17.05 3.01 14.74 2 12 2A10 10 0 0 0 2.9 7.61l3.41 2.64c.8-2.41 3.04-4.2 5.69-4.2z"
          />
        </svg>
        <span>
          {isOAuthPending ? "Redirecting to Google..." : "Continue with Google"}
        </span>
      </button>

      <div className="my-5 flex items-center gap-3 text-xs text-slate-400">
        <span className="h-px flex-1 bg-slate-800" />
        <span>OR</span>
        <span className="h-px flex-1 bg-slate-800" />
      </div>

      <form onSubmit={(e) => void handleSubmit(e)} noValidate className="space-y-4">
        <div>
          <label
            htmlFor="auth-email"
            className="block text-xs font-semibold uppercase tracking-wider text-slate-300"
          >
            Email Address
          </label>
          <input
            id="auth-email"
            name="email"
            type="email"
            autoComplete="email"
            required
            disabled={isBusy}
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-[#070A12] px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-amber-400 focus:outline-none disabled:opacity-60"
          />
        </div>

        <div>
          <label
            htmlFor="auth-password"
            className="block text-xs font-semibold uppercase tracking-wider text-slate-300"
          >
            Password
          </label>
          <input
            id="auth-password"
            name="password"
            type="password"
            autoComplete={isSignUp ? "new-password" : "current-password"}
            required
            disabled={isBusy}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder={
              isSignUp
                ? "At least 8 chars with letters & numbers"
                : "Enter your password"
            }
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-[#070A12] px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-amber-400 focus:outline-none disabled:opacity-60"
          />
          {isSignUp && (
            <p className="mt-1.5 text-xs text-slate-400">
              Minimum 8 characters including both letters and numbers.
            </p>
          )}
        </div>

        <button
          type="submit"
          disabled={isBusy}
          className="w-full cursor-pointer rounded-xl bg-[#E50914] px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isSubmitting
            ? isSignUp
              ? "Creating Account..."
              : "Signing In..."
            : isSignUp
              ? "Create Account"
              : "Sign In"}
        </button>
      </form>

      <div className="mt-6 border-t border-slate-800 pt-4 text-center text-sm text-slate-400">
        {isSignUp ? (
          <>
            Already have an account?{" "}
            <Link
              href={switchHref}
              className="font-semibold text-amber-400 hover:text-amber-300"
            >
              Sign In
            </Link>
          </>
        ) : (
          <>
            New to CineMind?{" "}
            <Link
              href={switchHref}
              className="font-semibold text-amber-400 hover:text-amber-300"
            >
              Create Account
            </Link>
          </>
        )}
      </div>
    </section>
  );
}
