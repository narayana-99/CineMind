import { handleRecommendationsPost } from "@/lib/api/recommendations-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  return handleRecommendationsPost(request);
}
