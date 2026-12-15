import { handleAuthCallbackGet } from "@/lib/auth/callback-handler";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleAuthCallbackGet(request);
}
