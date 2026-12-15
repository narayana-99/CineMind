"use client";

import Link from "next/link";
import { useEffect } from "react";

export default function RootErrorPage({
  error,
  reset,
}: {
  readonly error: Error & { readonly digest?: string };
  readonly reset: () => void;
}) {
  useEffect(() => {
    console.error("[CineMind UI Error]", error.message);
  }, [error]);

  return (
    <main className="mx-auto flex min-h-[70vh] w-full max-w-3xl flex-col items-center justify-center px-4 py-12 text-center">
      <div
        role="alert"
        className="w-full space-y-5 rounded-2xl border border-red-500/35 bg-[#0F1624] p-8 shadow-xl shadow-black/40"
      >
        <span className="inline-flex rounded-full border border-red-500/40 bg-red-500/15 px-3 py-1 text-xs font-semibold text-red-200">
          Unexpected Error
        </span>
        <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
          Something went wrong while loading CineMind
        </h1>
        <p className="mx-auto max-w-md text-sm text-slate-300">
          Please try again, or return to the discovery homepage.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            type="button"
            onClick={() => reset()}
            className="cursor-pointer rounded-xl bg-[#E50914] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            Try Again
          </button>
          <Link
            href="/"
            className="rounded-xl border border-slate-700 bg-[#070A12] px-5 py-2.5 text-sm font-semibold text-slate-100 transition-colors hover:border-slate-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
          >
            Back to Discovery
          </Link>
        </div>
      </div>
    </main>
  );
}
