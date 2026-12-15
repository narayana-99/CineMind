import { handleEventsPost } from "@/lib/api/events-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  return handleEventsPost(request);
}
