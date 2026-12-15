export function MediaDetailsSkeleton() {
  return (
    <main
      aria-label="Loading title details"
      className="mx-auto w-full max-w-7xl space-y-8 px-4 py-6 sm:px-6"
    >
      <div className="h-5 w-36 animate-pulse rounded bg-slate-800" />
      <div className="min-h-[380px] w-full animate-pulse rounded-2xl border border-slate-800 bg-[#0F1624]" />
      <div className="grid gap-6 md:grid-cols-3">
        <div className="h-44 animate-pulse rounded-2xl border border-slate-800 bg-[#0F1624] md:col-span-2" />
        <div className="h-44 animate-pulse rounded-2xl border border-slate-800 bg-[#0F1624]" />
      </div>
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 lg:grid-cols-6">
        {Array.from({ length: 6 }, (_, idx) => (
          <div
            key={idx}
            className="aspect-[2/3] animate-pulse rounded-xl bg-slate-800/70"
          />
        ))}
      </div>
    </main>
  );
}
