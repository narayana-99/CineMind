"use client";

import Image from "next/image";
import { useState } from "react";
import { FilmIcon, TvIcon } from "@/components/ui/Icons";
import type { MediaType } from "@/types/media";

const TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p";

export interface MediaPosterImageProps {
  readonly path: string | null;
  readonly alt: string;
  readonly title: string;
  readonly mediaType: MediaType | "person";
  readonly variant?: "poster" | "backdrop";
  readonly priority?: boolean;
  readonly sizes?: string;
  readonly className?: string;
}

export function buildTmdbImageUrl(
  path: string | null,
  variant: "poster" | "backdrop" = "poster",
): string | null {
  if (!path || path.trim().length === 0) {
    return null;
  }
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const size = variant === "backdrop" ? "w1280" : "w500";
  return `${TMDB_IMAGE_BASE}/${size}${normalizedPath}`;
}

export function MediaPosterImage({
  path,
  alt,
  title,
  mediaType,
  variant = "poster",
  priority = false,
  sizes = "(max-width: 640px) 45vw, (max-width: 1024px) 25vw, 210px",
  className = "",
}: MediaPosterImageProps) {
  const [failed, setFailed] = useState(false);
  const src = buildTmdbImageUrl(path, variant);

  if (!src || failed) {
    return (
      <div
        role="img"
        aria-label={alt}
        className={`flex h-full w-full flex-col items-center justify-center bg-gradient-to-br from-slate-900 via-[#0F1624] to-slate-950 p-4 text-center text-slate-400 ${className}`}
      >
        {mediaType === "tv" ? (
          <TvIcon className="mb-2 h-8 w-8 text-slate-500" />
        ) : (
          <FilmIcon className="mb-2 h-8 w-8 text-slate-500" />
        )}
        <span className="line-clamp-2 text-xs font-medium text-slate-300">
          {title || "Artwork unavailable"}
        </span>
      </div>
    );
  }

  return (
    <Image
      src={src}
      alt={alt}
      fill
      priority={priority}
      sizes={sizes}
      onError={() => setFailed(true)}
      className={`object-cover ${className}`}
    />
  );
}
