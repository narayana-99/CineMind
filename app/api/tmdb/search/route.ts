import { handleTmdbSearchGet } from "@/lib/api/tmdb-search-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleTmdbSearchGet(request);
}
