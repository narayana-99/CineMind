import { handleTmdbProvidersGet } from "@/lib/api/tmdb-providers-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleTmdbProvidersGet(request);
}
