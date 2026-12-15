import type { Metadata } from "next";
import { MyLibraryClient } from "@/components/library/MyLibraryClient";
import { getEnvStatus } from "@/lib/env.server";
import { getMovieGenres, getTvGenres } from "@/lib/tmdb/genres";

export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "My Library — CineMind",
  description:
    "View and manage your CineMind watchlist and seen history with cloud sync or local guest persistence.",
};

export default async function MyLibraryPage() {
  const envStatus = getEnvStatus();
  const genreLookupEntries: [number, string][] = [];

  if (envStatus.tmdbConfigured) {
    try {
      const [movieGenres, tvGenres] = await Promise.allSettled([
        getMovieGenres("en-US"),
        getTvGenres("en-US"),
      ]);
      const seenIds = new Set<number>();
      for (const result of [movieGenres, tvGenres]) {
        if (result.status === "fulfilled") {
          for (const genre of result.value) {
            if (!seenIds.has(genre.id)) {
              seenIds.add(genre.id);
              genreLookupEntries.push([genre.id, genre.name]);
            }
          }
        }
      }
    } catch {
      // Fall back gracefully without genre labels if TMDB is temporarily unavailable
    }
  }

  return <MyLibraryClient initialGenreLookup={genreLookupEntries} />;
}
