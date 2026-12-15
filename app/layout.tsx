import type { Metadata } from "next";
import type { ReactNode } from "react";
import { AuthProvider } from "@/components/auth/AuthProvider";
import { AuthSessionBar } from "@/components/auth/AuthSessionBar";
import "./globals.css";

export const metadata: Metadata = {
  title: "CineMind — AI Movie & Web Series Recommendation Platform",
  description:
    "Discover movies and web series powered by a real-time Hybrid ML Recommendation Engine, TMDB catalog, and Supabase cloud sync.",
};

interface RootLayoutProps {
  readonly children: ReactNode;
}

export default function RootLayout({ children }: RootLayoutProps) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070A12] font-sans text-slate-100 antialiased flex flex-col">
        <AuthProvider>
          <AuthSessionBar />
          <div className="flex-1">{children}</div>
          <footer className="border-t border-slate-800/80 bg-[#070A12] py-6 text-center text-xs text-slate-400">
            <div className="mx-auto max-w-7xl px-4">
              <p>
                CineMind uses the TMDB API but is not endorsed or certified by
                TMDB. Streaming availability data is provided via JustWatch.
              </p>
            </div>
          </footer>
        </AuthProvider>
      </body>
    </html>
  );
}
