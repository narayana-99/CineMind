import { handleTmdbDetailsGet } from "@/lib/api/tmdb-details-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleTmdbDetailsGet(request);
}
