import { handleTmdbDiscoverGet } from "@/lib/api/tmdb-discover-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleTmdbDiscoverGet(request);
}
