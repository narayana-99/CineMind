import Link from "next/link";

export default function NotFoundPage() {
  return (
    <main className="mx-auto flex min-h-[70vh] w-full max-w-3xl flex-col items-center justify-center px-4 py-12 text-center">
      <div className="w-full space-y-5 rounded-2xl border border-slate-800 bg-[#0F1624] p-8 shadow-xl shadow-black/40">
        <span className="inline-flex rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-semibold text-amber-300">
          404 — Page Not Found
        </span>
        <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
          We couldn&apos;t find that CineMind page
        </h1>
        <p className="mx-auto max-w-md text-sm text-slate-300">
          The page or title you requested may have moved or is unavailable.
          Head back to discovery or check your personal library.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <Link
            href="/"
            className="rounded-xl bg-[#E50914] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            Back to Discovery
          </Link>
          <Link
            href="/library"
            className="rounded-xl border border-slate-700 bg-[#070A12] px-5 py-2.5 text-sm font-semibold text-slate-100 transition-colors hover:border-slate-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            Open My Library
          </Link>
        </div>
      </div>
    </main>
  );
}
