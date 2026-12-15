import { handleTmdbGenresGet } from "@/lib/api/tmdb-genres-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleTmdbGenresGet(request);
}
