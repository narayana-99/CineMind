export function MyLibrarySkeleton() {
  return (
    <main
      aria-label="Loading your library"
      className="mx-auto w-full max-w-7xl space-y-8 px-4 py-6 sm:px-6"
    >
      <div className="space-y-3 rounded-2xl border border-slate-800 bg-[#0F1624] p-6">
        <div className="h-4 w-32 animate-pulse rounded bg-slate-800" />
        <div className="h-8 w-56 animate-pulse rounded bg-slate-800" />
        <div className="h-4 w-80 animate-pulse rounded bg-slate-800" />
      </div>

      <div className="space-y-4 rounded-2xl border border-slate-800 bg-[#0F1624] p-6">
        <div className="h-6 w-40 animate-pulse rounded bg-slate-800" />
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
          {Array.from({ length: 5 }, (_, idx) => (
            <div
              key={idx}
              className="aspect-[2/3] animate-pulse rounded-xl bg-slate-800/70"
            />
          ))}
        </div>
      </div>
    </main>
  );
}
