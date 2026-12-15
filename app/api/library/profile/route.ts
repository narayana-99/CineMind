import {
  handleLibraryProfileGet,
  handleLibraryProfilePatch,
} from "@/lib/api/library-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  return handleLibraryProfileGet();
}

export async function PATCH(request: Request) {
  return handleLibraryProfilePatch(request);
}
