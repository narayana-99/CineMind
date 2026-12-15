import { AuthForm } from "@/components/auth/AuthForm";
import { sanitizeInternalRedirectPath } from "@/lib/supabase/session";

export const dynamic = "force-dynamic";

interface SignupPageProps {
  readonly searchParams: Promise<{
    readonly next?: string;
    readonly authError?: string;
  }>;
}

export default async function SignupPage({ searchParams }: SignupPageProps) {
  const params = await searchParams;
  const safeNext = sanitizeInternalRedirectPath(params.next);

  return (
    <main className="mx-auto flex min-h-[75vh] max-w-4xl items-center justify-center px-4 py-12 sm:px-6">
      <AuthForm
        mode="signup"
        nextPath={safeNext}
        initialAuthErrorCode={params.authError ?? null}
      />
    </main>
  );
}
