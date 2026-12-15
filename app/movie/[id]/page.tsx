import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { MediaDetailsView } from "@/components/details/MediaDetailsView";
import {
  buildMediaDetailsMetadata,
  loadServerMediaDetails,
} from "@/lib/details/load-media-details";

export const dynamic = "force-dynamic";

interface MovieDetailsPageProps {
  readonly params: Promise<{ readonly id: string }>;
}

export async function generateMetadata({
  params,
}: MovieDetailsPageProps): Promise<Metadata> {
  const { id } = await params;
  return buildMediaDetailsMetadata("movie", id);
}

export default async function MovieDetailsPage({
  params,
}: MovieDetailsPageProps) {
  const { id } = await params;
  const result = await loadServerMediaDetails("movie", id);

  if (result.status === "invalid_id" || result.status === "not_found") {
    notFound();
  }

  return (
    <MediaDetailsView
      mediaType="movie"
      tmdbId={result.tmdbId}
      initialState={
        result.status === "ok"
          ? { status: "ok", details: result.details }
          : result.status === "unconfigured"
            ? { status: "unconfigured" }
            : { status: "error", errorMessage: result.errorMessage }
      }
    />
  );
}
