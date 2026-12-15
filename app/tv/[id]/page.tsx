import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { MediaDetailsView } from "@/components/details/MediaDetailsView";
import {
  buildMediaDetailsMetadata,
  loadServerMediaDetails,
} from "@/lib/details/load-media-details";

export const dynamic = "force-dynamic";

interface TvDetailsPageProps {
  readonly params: Promise<{ readonly id: string }>;
}

export async function generateMetadata({
  params,
}: TvDetailsPageProps): Promise<Metadata> {
  const { id } = await params;
  return buildMediaDetailsMetadata("tv", id);
}

export default async function TvDetailsPage({ params }: TvDetailsPageProps) {
  const { id } = await params;
  const result = await loadServerMediaDetails("tv", id);

  if (result.status === "invalid_id" || result.status === "not_found") {
    notFound();
  }

  return (
    <MediaDetailsView
      mediaType="tv"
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
