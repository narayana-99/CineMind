import {
  handleLibraryWatchlistDelete,
  handleLibraryWatchlistGet,
  handleLibraryWatchlistPost,
} from "@/lib/api/library-service";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  return handleLibraryWatchlistGet(request);
}

export async function POST(request: Request) {
  return handleLibraryWatchlistPost(request);
}

export async function DELETE(request: Request) {
  return handleLibraryWatchlistDelete(request);
}
