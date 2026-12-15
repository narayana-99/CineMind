import Link from "next/link";
import { FilmIcon } from "@/components/ui/Icons";

export interface MediaNotFoundViewProps {
  readonly mediaType?: "movie" | "tv";
}

export function MediaNotFoundView({ mediaType }: MediaNotFoundViewProps) {
  const label =
    mediaType === "tv"
      ? "TV series"
      : mediaType === "movie"
        ? "movie"
        : "title";

  return (
    <main className="mx-auto flex min-h-[70vh] w-full max-w-3xl flex-col items-center justify-center px-4 py-16 text-center">
      <div className="w-full rounded-2xl border border-slate-800 bg-[#0F1624] p-8 shadow-2xl">
        <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full border border-slate-700 bg-[#070A12] text-amber-400">
          <FilmIcon className="h-6 w-6" />
        </div>
        <h1 className="text-2xl font-bold text-white sm:text-3xl">
          Title Not Found
        </h1>
        <p className="mt-2 text-sm text-slate-300">
          The requested {label} could not be found or its TMDB identifier is
          invalid.
        </p>
        <div className="mt-6 flex justify-center">
          <Link
            href="/"
            className="rounded-xl bg-[#E50914] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-red-700"
          >
            Back to Discovery
          </Link>
        </div>
      </div>
    </main>
  );
}
