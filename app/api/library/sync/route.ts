import { handleLibrarySyncPost } from "@/lib/api/sync-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  return handleLibrarySyncPost(request);
}
