import { z } from "zod";
import { getPublicEnv, isPublicSiteUrlConfigured } from "@/lib/env";
import { isRealAuthServiceFailure } from "@/lib/supabase/auth-utils";
import {
  type CineMindBrowserClient,
  createSupabaseBrowserClient,
} from "@/lib/supabase/client";
import { sanitizeInternalRedirectPath } from "@/lib/supabase/session";

export const emailSchema = z
  .string()
  .trim()
  .toLowerCase()
  .min(1, "Email address is required.")
  .max(254, "Email address must be 254 characters or fewer.")
  .email("Enter a valid email address.");

export const signUpPasswordSchema = z
  .string()
  .min(8, "Password must be at least 8 characters long.")
  .max(128, "Password must be 128 characters or fewer.")
  .refine(
    (pw) => /[A-Za-z]/.test(pw) && /[0-9]/.test(pw),
    "Password must include at least one letter and one number.",
  );

export const signInPasswordSchema = z
  .string()
  .min(1, "Password is required.")
  .max(128, "Password must be 128 characters or fewer.");

export const signUpInputSchema = z.object({
  email: emailSchema,
  password: signUpPasswordSchema,
});

export const signInInputSchema = z.object({
  email: emailSchema,
  password: signInPasswordSchema,
});

export type AuthOperationResult =
  | {
      readonly status: "authenticated";
      readonly userId: string;
      readonly email: string | null;
    }
  | {
      readonly status: "confirmation_required";
      readonly email: string;
      readonly message: string;
    }
  | {
      readonly status: "oauth_redirecting";
      readonly url: string;
    }
  | {
      readonly status: "signed_out";
      readonly redirectTo: "/";
    }
  | {
      readonly status: "unconfigured";
      readonly message: string;
    }
  | {
      readonly status: "error";
      readonly message: string;
    };

function mapSupabaseAuthError(error: unknown): string {
  if (isRealAuthServiceFailure(error)) {
    return "Authentication service is temporarily unavailable. You can continue browsing in Guest Mode.";
  }

  const errObj =
    error && typeof error === "object"
      ? (error as { code?: unknown; message?: unknown; status?: unknown })
      : null;

  const code =
    typeof errObj?.code === "string" ? errObj.code.toLowerCase() : "";
  const rawMessage =
    typeof errObj?.message === "string" ? errObj.message.toLowerCase() : "";

  if (
    code === "invalid_credentials" ||
    rawMessage.includes("invalid login credentials")
  ) {
    return "Invalid email or password. Please check your credentials and try again.";
  }

  if (
    code === "email_not_confirmed" ||
    rawMessage.includes("email not confirmed")
  ) {
    return "Please verify your email address from the confirmation link we sent before signing in.";
  }

  if (
    code === "user_already_exists" ||
    rawMessage.includes("already registered") ||
    rawMessage.includes("already exists")
  ) {
    return "An account with this email already exists. Try signing in instead.";
  }

  if (
    code === "over_request_rate_limit" ||
    errObj?.status === 429 ||
    rawMessage.includes("rate limit")
  ) {
    return "Too many authentication attempts. Please wait a moment and try again.";
  }

  if (
    code === "weak_password" ||
    rawMessage.includes("password should be") ||
    rawMessage.includes("weak password")
  ) {
    return "Password does not meet security requirements. Use at least 8 characters with letters and numbers.";
  }

  return "Authentication could not be completed. Please try again.";
}

export function buildAuthCallbackRedirectUrl(
  nextPath?: string | null,
): string {
  const { siteUrl } = getPublicEnv();
  const runtimeOrigin =
    !isPublicSiteUrlConfigured() &&
    typeof window !== "undefined" &&
    window.location?.origin
      ? window.location.origin
      : siteUrl;
  const safeNext = sanitizeInternalRedirectPath(nextPath);
  const callbackUrl = new URL("/auth/callback", runtimeOrigin);
  if (safeNext !== "/") {
    callbackUrl.searchParams.set("next", safeNext);
  }
  return callbackUrl.toString();
}

export async function signUpWithEmailPassword(params: {
  readonly email: string;
  readonly password: string;
  readonly nextPath?: string | null;
  readonly supabase?: CineMindBrowserClient | null;
}): Promise<AuthOperationResult> {
  const parsed = signUpInputSchema.safeParse({
    email: params.email,
    password: params.password,
  });
  if (!parsed.success) {
    return {
      status: "error",
      message: parsed.error.issues[0]?.message ?? "Invalid sign-up details.",
    };
  }

  const client =
    params.supabase !== undefined
      ? params.supabase
      : createSupabaseBrowserClient();
  if (!client) {
    return {
      status: "unconfigured",
      message:
        "Supabase authentication is not configured yet. You can continue using Guest Mode.",
    };
  }

  try {
    const emailRedirectTo = buildAuthCallbackRedirectUrl(params.nextPath);
    const { data, error } = await client.auth.signUp({
      email: parsed.data.email,
      password: parsed.data.password,
      options: {
        emailRedirectTo,
      },
    });

    if (error) {
      return {
        status: "error",
        message: mapSupabaseAuthError(error),
      };
    }

    // Never assume an immediate session when email confirmation is enabled.
    if (!data.session) {
      return {
        status: "confirmation_required",
        email: parsed.data.email,
        message:
          "Account created. Check your email inbox for a confirmation link before signing in.",
      };
    }

    const verified = await client.auth.getUser();
    if (verified.error || !verified.data.user) {
      return {
        status: "confirmation_required",
        email: parsed.data.email,
        message:
          "Account created. Please verify your email or sign in again to establish a verified session.",
      };
    }

    return {
      status: "authenticated",
      userId: verified.data.user.id,
      email: verified.data.user.email ?? parsed.data.email,
    };
  } catch (err) {
    return {
      status: "error",
      message: mapSupabaseAuthError(err),
    };
  }
}

export async function signInWithEmailPassword(params: {
  readonly email: string;
  readonly password: string;
  readonly supabase?: CineMindBrowserClient | null;
}): Promise<AuthOperationResult> {
  const parsed = signInInputSchema.safeParse({
    email: params.email,
    password: params.password,
  });
  if (!parsed.success) {
    return {
      status: "error",
      message: parsed.error.issues[0]?.message ?? "Invalid sign-in details.",
    };
  }

  const client =
    params.supabase !== undefined
      ? params.supabase
      : createSupabaseBrowserClient();
  if (!client) {
    return {
      status: "unconfigured",
      message:
        "Supabase authentication is not configured yet. You can continue using Guest Mode.",
    };
  }

  try {
    const { error } = await client.auth.signInWithPassword({
      email: parsed.data.email,
      password: parsed.data.password,
    });

    if (error) {
      return {
        status: "error",
        message: mapSupabaseAuthError(error),
      };
    }

    // Verify authenticated identity from Supabase Auth rather than trusting browser cache.
    const verified = await client.auth.getUser();
    if (verified.error || !verified.data.user) {
      return {
        status: "error",
        message: verified.error
          ? mapSupabaseAuthError(verified.error)
          : "Unable to verify authenticated session.",
      };
    }

    return {
      status: "authenticated",
      userId: verified.data.user.id,
      email: verified.data.user.email ?? parsed.data.email,
    };
  } catch (err) {
    return {
      status: "error",
      message: mapSupabaseAuthError(err),
    };
  }
}

export async function initiateGoogleOAuth(params: {
  readonly nextPath?: string | null;
  readonly supabase?: CineMindBrowserClient | null;
}): Promise<AuthOperationResult> {
  const client =
    params.supabase !== undefined
      ? params.supabase
      : createSupabaseBrowserClient();
  if (!client) {
    return {
      status: "unconfigured",
      message:
        "Google sign-in is unavailable because Supabase authentication is not configured yet.",
    };
  }

  try {
    const redirectTo = buildAuthCallbackRedirectUrl(params.nextPath);
    const { data, error } = await client.auth.signInWithOAuth({
      provider: "google",
      options: {
        redirectTo,
      },
    });

    if (error) {
      return {
        status: "error",
        message: mapSupabaseAuthError(error),
      };
    }

    if (!data?.url) {
      return {
        status: "error",
        message: "Google sign-in redirect URL was not returned. Please try again.",
      };
    }

    return {
      status: "oauth_redirecting",
      url: data.url,
    };
  } catch (err) {
    return {
      status: "error",
      message: mapSupabaseAuthError(err),
    };
  }
}

export async function signOutCurrentUser(params: {
  readonly supabase?: CineMindBrowserClient | null;
} = {}): Promise<AuthOperationResult> {
  const client =
    params.supabase !== undefined
      ? params.supabase
      : createSupabaseBrowserClient();
  if (!client) {
    return {
      status: "signed_out",
      redirectTo: "/",
    };
  }

  try {
    const { error } = await client.auth.signOut();
    if (error) {
      return {
        status: "error",
        message: "Unable to sign out right now. Please try again.",
      };
    }

    return {
      status: "signed_out",
      redirectTo: "/",
    };
  } catch {
    return {
      status: "error",
      message: "Unable to sign out right now. Please try again.",
    };
  }
}
