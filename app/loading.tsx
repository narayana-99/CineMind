export default function HomeLoading() {
  return (
    <main
      aria-label="Loading CineMind discovery"
      className="mx-auto w-full max-w-7xl space-y-10 px-4 py-6 sm:px-6"
    >
      <div className="h-[360px] w-full animate-pulse rounded-3xl border border-slate-800 bg-[#0F1624]" />
      <div className="space-y-4">
        <div className="h-7 w-56 animate-pulse rounded-lg bg-slate-800" />
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
          {Array.from({ length: 6 }, (_, idx) => (
            <div
              key={idx}
              className="aspect-[2/3] animate-pulse rounded-xl border border-slate-800 bg-[#0F1624]"
            />
          ))}
        </div>
      </div>
    </main>
  );
}
