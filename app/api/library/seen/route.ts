import {
  handleLibrarySeenDelete,
  handleLibrarySeenGet,
  handleLibrarySeenPost,
} from "@/lib/api/library-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleLibrarySeenGet(request);
}

export async function POST(request: Request) {
  return handleLibrarySeenPost(request);
}

export async function DELETE(request: Request) {
  return handleLibrarySeenDelete(request);
}
