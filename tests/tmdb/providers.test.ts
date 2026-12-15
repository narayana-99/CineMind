import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServerSecretMissingError } from "@/lib/env.server";
import {
  TmdbInvalidCredentialsError,
  TmdbUpstreamError,
  TmdbValidationError,
} from "@/lib/tmdb/client";
import {
  getMediaWatchProviders,
  getMovieWatchProviders,
  getTvWatchProviders,
  getUnifiedWatchProviders,
  isProviderAvailableInRegion,
  normalizeWatchProvidersForRegion,
  reconcileProviderSelectionForRegion,
  validateProviderRegion,
} from "@/lib/tmdb/providers";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Phase 3.2.5 TMDB Regional OTT Providers", () => {
  const originalEnv = { ...process.env };
  const originalFetch = global.fetch;
  const mockFetch = vi.fn<typeof fetch>();

  beforeEach(() => {
    vi.clearAllMocks();
    process.env.TMDB_READ_ACCESS_TOKEN = "tmdb-test-token";
    global.fetch = mockFetch;
  });

  afterEach(() => {
    process.env = { ...originalEnv };
    global.fetch = originalFetch;
  });

  describe("Movie, TV & Unified Provider Catalogs", () => {
    it("fetches movie and TV provider catalogs with 24h region- and type-separated cache keys", async () => {
      mockFetch
        .mockResolvedValueOnce(
          jsonResponse({
            results: [
              {
                provider_id: 119,
                provider_name: "Amazon Prime Video",
                logo_path: "/prime.jpg",
                display_priorities: { IN: 2 },
              },
              {
                provider_id: 8,
                provider_name: "Netflix",
                logo_path: "/netflix.jpg",
                display_priorities: { IN: 1 },
              },
            ],
          }),
        )
        .mockResolvedValueOnce(
          jsonResponse({
            results: [
              {
                provider_id: 2336,
                provider_name: "JioHotstar",
                logo_path: "/jio.jpg",
                display_priorities: { IN: 3 },
              },
            ],
          }),
        );

      const movieProviders = await getMovieWatchProviders("in");
      const tvProviders = await getTvWatchProviders("IN");

      expect(movieProviders.map((p) => p.providerId)).toEqual([8, 119]);
      expect(movieProviders[0]?.supportedMediaTypes).toEqual(["movie"]);
      expect(tvProviders[0]).toMatchObject({
        providerId: 2336,
        providerName: "JioHotstar",
        supportedMediaTypes: ["tv"],
      });

      const [movieUrl, movieInit] = mockFetch.mock.calls[0] ?? [];
      expect(String(movieUrl)).toBe(
        "https://api.themoviedb.org/3/watch/providers/movie?watch_region=IN",
      );
      expect(movieInit).toMatchObject({
        cache: "force-cache",
        next: {
          revalidate: 86400,
          tags: ["tmdb:providers:movie", "tmdb:providers:movie:IN", "tmdb:region:IN"],
        },
      });

      const [tvUrl, tvInit] = mockFetch.mock.calls[1] ?? [];
      expect(String(tvUrl)).toBe(
        "https://api.themoviedb.org/3/watch/providers/tv?watch_region=IN",
      );
      expect(tvInit).toMatchObject({
        cache: "force-cache",
        next: {
          revalidate: 86400,
          tags: ["tmdb:providers:tv", "tmdb:providers:tv:IN", "tmdb:region:IN"],
        },
      });
    });

    it("merges movie and TV catalogs into unified providers preserving actual IDs and media support", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/watch/providers/movie")) {
          return jsonResponse({
            results: [
              {
                provider_id: 8,
                provider_name: "Netflix",
                logo_path: "/nf.jpg",
                display_priorities: { IN: 2 },
              },
              {
                provider_id: 232,
                provider_name: "Zee5",
                logo_path: "/zee5.jpg",
                display_priorities: { IN: 8 },
              },
            ],
          });
        }
        return jsonResponse({
          results: [
            {
              provider_id: 8,
              provider_name: "Netflix",
              logo_path: "/nf.jpg",
              display_priorities: { IN: 1 },
            },
            {
              provider_id: 283,
              provider_name: "Crunchyroll",
              logo_path: "/cr.jpg",
              display_priorities: { IN: 15 },
            },
          ],
        });
      });

      const unified = await getUnifiedWatchProviders("IN");
      expect(unified.map((p) => p.providerId)).toEqual([8, 232, 283]);
      expect(unified[0]).toMatchObject({
        providerId: 8,
        displayPriority: 1,
        supportedMediaTypes: ["movie", "tv"],
      });
      expect(unified[1]?.supportedMediaTypes).toEqual(["movie"]);
      expect(unified[2]?.supportedMediaTypes).toEqual(["tv"]);
    });

    it("separates cache keys and availability between India (IN) and US without fabricating providers", async () => {
      mockFetch.mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("watch_region=IN")) {
          return jsonResponse({
            results: [
              {
                provider_id: 232,
                provider_name: "Zee5",
                logo_path: "/zee5.jpg",
                display_priority: 5,
              },
            ],
          });
        }
        return jsonResponse({
          results: [
            {
              provider_id: 15,
              provider_name: "Hulu",
              logo_path: "/hulu.jpg",
              display_priority: 3,
            },
          ],
        });
      });

      const indiaProviders = await getMovieWatchProviders("IN");
      const usProviders = await getMovieWatchProviders("US");

      expect(indiaProviders.map((p) => p.providerName)).toEqual(["Zee5"]);
      expect(usProviders.map((p) => p.providerName)).toEqual(["Hulu"]);

      // Does not assume Netflix or Hulu exists in India unless returned by TMDB
      expect(isProviderAvailableInRegion(8, indiaProviders)).toBe(false);
      expect(isProviderAvailableInRegion(15, indiaProviders)).toBe(false);
      expect(isProviderAvailableInRegion(232, indiaProviders)).toBe(true);

      // Switching region from IN (Zee5=232 selected) to US clears stale selection
      expect(reconcileProviderSelectionForRegion(232, usProviders)).toBeNull();
      expect(reconcileProviderSelectionForRegion(15, usProviders)).toBe(15);
      expect(reconcileProviderSelectionForRegion(null, usProviders)).toBeNull();

      // Verify distinct cache tags across regions
      const indiaInit = mockFetch.mock.calls[0]?.[1] as {
        next?: { tags?: string[] };
      };
      const usInit = mockFetch.mock.calls[1]?.[1] as {
        next?: { tags?: string[] };
      };
      expect(indiaInit.next?.tags).toContain("tmdb:region:IN");
      expect(usInit.next?.tags).toContain("tmdb:region:US");
    });
  });

  describe("Media Watch Providers, Categories & Graceful Fallbacks", () => {
    it("distinguishes stream, rent, and buy categories and preserves TMDB link attribution", async () => {
      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 27205,
          results: {
            IN: {
              link: "https://www.themoviedb.org/movie/27205/watch?locale=IN",
              flatrate: [
                {
                  provider_id: 8,
                  provider_name: "Netflix",
                  logo_path: "/nf.jpg",
                  display_priority: 1,
                },
              ],
              rent: [
                {
                  provider_id: 2,
                  provider_name: "Apple TV",
                  logo_path: "/apple.jpg",
                  display_priority: 4,
                },
              ],
              buy: [
                {
                  provider_id: 3,
                  provider_name: "Google Play Movies",
                  logo_path: "/gp.jpg",
                  display_priority: 6,
                },
              ],
            },
            US: {
              link: "https://www.themoviedb.org/movie/27205/watch?locale=US",
              flatrate: [
                {
                  provider_id: 337,
                  provider_name: "Disney Plus",
                  logo_path: "/dp.jpg",
                  display_priority: 2,
                },
              ],
            },
          },
        }),
      );

      const inAvailability = await getMediaWatchProviders("movie", 27205, "IN");

      expect(inAvailability.region).toBe("IN");
      expect(inAvailability.link).toBe(
        "https://www.themoviedb.org/movie/27205/watch?locale=IN",
      );
      expect(inAvailability.stream[0]).toMatchObject({
        providerId: 8,
        categories: ["stream"],
        supportedMediaTypes: ["movie"],
      });
      expect(inAvailability.rent[0]).toMatchObject({
        providerId: 2,
        categories: ["rent"],
      });
      expect(inAvailability.buy[0]).toMatchObject({
        providerId: 3,
        categories: ["buy"],
      });

      expect(isProviderAvailableInRegion(8, inAvailability)).toBe(true);
      expect(isProviderAvailableInRegion(2, inAvailability)).toBe(true);
      expect(isProviderAvailableInRegion(3, inAvailability)).toBe(true);
      expect(isProviderAvailableInRegion(337, inAvailability)).toBe(false);
      expect(isProviderAvailableInRegion(999999, inAvailability)).toBe(false);
      expect(isProviderAvailableInRegion(-5, inAvailability)).toBe(false);
    });

    it("handles missing regional watch-provider data gracefully without fabricating entries", async () => {
      expect(normalizeWatchProvidersForRegion(undefined, "IN")).toEqual({
        region: "IN",
        link: null,
        stream: [],
        rent: [],
        buy: [],
      });

      mockFetch.mockResolvedValueOnce(
        jsonResponse({
          id: 1396,
          results: {
            US: {
              link: "https://www.themoviedb.org/tv/1396/watch?locale=US",
            },
          },
        }),
      );

      const missingIn = await getMediaWatchProviders("tv", 1396, "IN");
      expect(missingIn).toEqual({
        region: "IN",
        link: null,
        stream: [],
        rent: [],
        buy: [],
      });
    });
  });

  describe("Validation & Error Propagation", () => {
    it("rejects invalid ISO 3166-1 or unsupported region codes without fetching", async () => {
      expect(() => validateProviderRegion("")).toThrow(TmdbValidationError);
      expect(() => validateProviderRegion("IND")).toThrow(TmdbValidationError);
      expect(() => validateProviderRegion("12")).toThrow(TmdbValidationError);
      expect(() => validateProviderRegion("XX")).toThrow(TmdbValidationError);

      await expect(getMovieWatchProviders("ZZ")).rejects.toThrow(
        TmdbValidationError,
      );
      await expect(getTvWatchProviders("USA")).rejects.toThrow(
        TmdbValidationError,
      );
      await expect(getMediaWatchProviders("movie", 0, "IN")).rejects.toThrow(
        TmdbValidationError,
      );
      await expect(
        getMediaWatchProviders("person" as never, 10, "IN"),
      ).rejects.toThrow(TmdbValidationError);

      expect(mockFetch).not.toHaveBeenCalled();
    });

    it("propagates missing credentials, invalid credentials, and upstream errors", async () => {
      delete process.env.TMDB_READ_ACCESS_TOKEN;
      await expect(getMovieWatchProviders("IN")).rejects.toThrow(
        ServerSecretMissingError,
      );

      process.env.TMDB_READ_ACCESS_TOKEN = "bad-token";
      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 401 }));
      await expect(getTvWatchProviders("IN")).rejects.toThrow(
        TmdbInvalidCredentialsError,
      );

      mockFetch.mockResolvedValueOnce(new Response("{}", { status: 500 }));
      await expect(getMediaWatchProviders("movie", 27205, "IN")).rejects.toThrow(
        TmdbUpstreamError,
      );
    });
  });
});
