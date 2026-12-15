import { describe, expect, it } from "vitest";
import { buildContentRecommendationExplanation } from "@/lib/ml/explainer";
import {
  aggregateInteractionSignals,
  DEFAULT_INTERACTION_WEIGHTS,
  getInteractionPreferenceWeight,
  isBprPositiveEventType,
  type UserInteractionSignal,
  watchlistToInteractionSignals,
} from "@/lib/ml/interactions";
import {
  buildUserContentProfile,
  computeColdStartCandidateSignals,
  scoreContentCandidate,
} from "@/lib/ml/scoring";
import { DEFAULT_TOKENIZER_CONFIG } from "@/lib/ml/tokenizer";
import {
  computeSmoothedIdf,
  type FrozenTfIdfVocabulary,
  vectorizeMediaItem,
} from "@/lib/ml/vectorizer";
import type { SeenMediaEntry } from "@/types/media";

function makeFrozenVocab(): FrozenTfIdfVocabulary {
  const N = 100;
  return {
    versionTag: "vocab-test-v1",
    tokenizerConfig: DEFAULT_TOKENIZER_CONFIG,
    corpusSize: N,
    terms: {
      dream: { df: 4, idf: computeSmoothedIdf(N, 4) },
      heist: { df: 8, idf: computeSmoothedIdf(N, 8) },
      space: { df: 12, idf: computeSmoothedIdf(N, 12) },
      time: { df: 15, idf: computeSmoothedIdf(N, 15) },
      comedy: { df: 20, idf: computeSmoothedIdf(N, 20) },
    },
  };
}

const inceptionItem = {
  tmdbId: 27205,
  mediaType: "movie" as const,
  title: "Inception",
  overview: "A mind-bending dream heist across layered time.",
  genreIds: [878, 28],
  originalLanguage: "en",
};

const interstellarItem = {
  tmdbId: 157336,
  mediaType: "movie" as const,
  title: "Interstellar",
  overview: "Explorers travel through space and time.",
  genreIds: [878, 18],
  originalLanguage: "en",
};

const darkSeriesItem = {
  tmdbId: 70523,
  mediaType: "tv" as const,
  title: "Dark",
  overview: "A time travel mystery.",
  genreIds: [10765, 9648],
  originalLanguage: "de",
};

describe("Phase 3.3.2 Interaction Semantics, Content Profile, Cold-Start & Explainability", () => {
  describe("Interaction Semantics & Weighting", () => {
    it("enforces approved centralized interaction weights and BPR positive boundaries", () => {
      expect(DEFAULT_INTERACTION_WEIGHTS).toEqual({
        like: 1.5,
        dislike: -1.2,
        mark_seen: 0.0,
        watchlist_add: 0.35,
        watchlist_remove: 0.0,
        trailer_play: 0.0,
        click: 0.0,
        impression: 0.0,
        dismiss: -0.3,
      });

      expect(Math.abs(DEFAULT_INTERACTION_WEIGHTS.dismiss)).toBeLessThan(
        Math.abs(DEFAULT_INTERACTION_WEIGHTS.dislike),
      );

      expect(isBprPositiveEventType("like")).toBe(true);
      expect(isBprPositiveEventType("watchlist_add")).toBe(false);
      expect(isBprPositiveEventType("mark_seen")).toBe(false);
      expect(isBprPositiveEventType("click")).toBe(false);
      expect(isBprPositiveEventType("trailer_play")).toBe(false);
      expect(isBprPositiveEventType("impression")).toBe(false);
      expect(isBprPositiveEventType("dismiss")).toBe(false);
      expect(isBprPositiveEventType("dislike")).toBe(false);

      expect(
        getInteractionPreferenceWeight("watchlist_add", {
          includeWatchlistIntent: false,
        }),
      ).toBe(0);
      expect(
        getInteractionPreferenceWeight("dismiss", {
          includeDismissPenalty: false,
        }),
      ).toBe(0);
    });

    it("handles duplicate events chronologically, keeps watchlist_remove neutral, and ignores invalid events", () => {
      const signals: UserInteractionSignal[] = [
        // Invalid events safely ignored
        {
          tmdbId: -5,
          mediaType: "movie",
          eventType: "like",
          timestamp: "2026-12-01T10:00:00Z",
        },
        {
          tmdbId: 100,
          mediaType: "movie",
          eventType: "invalid_event" as never,
          timestamp: "2026-12-01T10:00:00Z",
        },
        {
          tmdbId: 100,
          mediaType: "movie",
          eventType: "like",
          timestamp: "not-a-date",
        },
        // Watchlist add later removed -> neutral (0.00), NOT negative
        {
          tmdbId: 500,
          mediaType: "movie",
          eventType: "watchlist_remove",
          timestamp: "2026-12-02T12:00:00Z",
        },
        {
          tmdbId: 500,
          mediaType: "movie",
          eventType: "watchlist_add",
          timestamp: "2026-12-01T12:00:00Z",
        },
        // Telemetry events + dismiss do NOT add to seenExclusionKeys
        {
          tmdbId: 600,
          mediaType: "tv",
          eventType: "impression",
          timestamp: "2026-12-01T08:00:00Z",
        },
        {
          tmdbId: 600,
          mediaType: "tv",
          eventType: "click",
          timestamp: "2026-12-01T08:01:00Z",
        },
        {
          tmdbId: 600,
          mediaType: "tv",
          eventType: "trailer_play",
          timestamp: "2026-12-01T08:02:00Z",
        },
        {
          tmdbId: 600,
          mediaType: "tv",
          eventType: "dismiss",
          timestamp: "2026-12-01T08:05:00Z",
        },
      ];

      const summary = aggregateInteractionSignals(signals);

      expect(summary.invalidEventCount).toBe(3);
      expect(summary.duplicateEventsCollapsed).toBe(4);
      expect(summary.seenExclusionKeys.has("movie:500")).toBe(false);
      expect(summary.seenExclusionKeys.has("tv:600")).toBe(false);
      expect(summary.dismissedSuppressionKeys.has("tv:600")).toBe(true);

      const item500 = summary.interactions.find(
        (i) => i.compositeKey === "movie:500",
      );
      expect(item500?.preferenceWeight).toBe(0);
      expect(item500?.isWatchlisted).toBe(false);

      const item600 = summary.interactions.find(
        (i) => i.compositeKey === "tv:600",
      );
      expect(item600?.dominantEventType).toBe("dismiss");
      expect(item600?.preferenceWeight).toBe(-0.3);
      expect(item600?.isConsumed).toBe(false);
    });
  });

  describe("Content-Preference Profile Aggregation", () => {
    it("never treats mark_seen (neutral) as positive preference while still excluding it from seenHistory", () => {
      const vocab = makeFrozenVocab();
      const neutralSeen: SeenMediaEntry[] = [
        {
          ...inceptionItem,
          posterPath: null,
          voteAverage: 8.4,
          feedback: "neutral",
          watchedAt: "2026-12-01T10:00:00Z",
        },
      ];

      const built = buildUserContentProfile({
        seenHistory: neutralSeen,
        vocabulary: vocab,
      });

      expect(built.seenExclusionKeys.has("movie:27205")).toBe(true);
      expect(built.neutralConsumedCount).toBe(1);
      expect(built.profile.hasPositiveHistory).toBe(false);
      expect(built.profile.combinedNorm).toBe(0);
      expect(built.scenario).toBe("no_history_no_prefs");
    });

    it("produces bit-for-bit identical profiles regardless of input order", () => {
      const vocab = makeFrozenVocab();
      const seenA: SeenMediaEntry = {
        ...inceptionItem,
        posterPath: null,
        voteAverage: 8.4,
        feedback: "like",
        watchedAt: "2026-12-01T10:00:00Z",
      };
      const seenB: SeenMediaEntry = {
        ...darkSeriesItem,
        posterPath: null,
        voteAverage: 8.5,
        feedback: "dislike",
        watchedAt: "2026-12-02T10:00:00Z",
      };

      const watchlistSignals = watchlistToInteractionSignals([
        {
          tmdbId: 157336,
          mediaType: "movie",
          title: "Interstellar",
          posterPath: null,
          genreIds: [878, 18],
          addedAt: "2026-12-03T10:00:00Z",
        },
      ]);

      const profile1 = buildUserContentProfile({
        preferences: {
          preferredGenres: [878, 28],
          preferredLanguages: ["en"],
          region: "IN",
          onboardingCompleted: true,
        },
        seenHistory: [seenA, seenB],
        interactionSignals: watchlistSignals,
        vocabulary: vocab,
      });

      const profile2 = buildUserContentProfile({
        preferences: {
          preferredGenres: [28, 878],
          preferredLanguages: ["en"],
          region: "IN",
          onboardingCompleted: true,
        },
        seenHistory: [seenB, seenA],
        interactionSignals: [...watchlistSignals].reverse(),
        vocabulary: vocab,
      });

      expect(profile1.profile).toEqual(profile2.profile);
      expect(profile1.positiveInteractions.map((p) => p.interaction.compositeKey)).toEqual([
        "movie:157336",
        "movie:27205",
      ]);
      expect(profile1.negativeInteractionCount).toBe(1);
      expect(profile1.scenario).toBe("sparse_preferences");
    });

    it("falls back cleanly to Genre (70/30) + Language profile when frozen vocabulary is null", () => {
      const built = buildUserContentProfile({
        seenHistory: [
          {
            ...inceptionItem,
            posterPath: null,
            voteAverage: 8.4,
            feedback: "like",
            watchedAt: "2026-12-01T10:00:00Z",
          },
        ],
        vocabulary: null,
      });

      expect(built.vocabularyAvailable).toBe(false);
      const tvSciFiVec = vectorizeMediaItem(darkSeriesItem, null);
      const breakdown = scoreContentCandidate(built.profile, tvSciFiVec);

      // Shares canonical sci_fi_fantasy (30% canonical bridge) even across Movie <-> TV!
      expect(breakdown.genreSimilarity).toBeGreaterThan(0);
      expect(breakdown.tfidfSimilarity).toBe(0);
      expect(breakdown.combinedContentSimilarity).toBeGreaterThan(0);
    });
  });

  describe("Cold-Start & Grounded Explainability", () => {
    it("handles empty history and onboarding-only cold-start without fabricating history or probability claims", () => {
      const emptyProfile = buildUserContentProfile({ vocabulary: null });
      expect(emptyProfile.scenario).toBe("no_history_no_prefs");
      expect(emptyProfile.profile.isColdStart).toBe(true);

      const highVoteSignals = computeColdStartCandidateSignals(
        emptyProfile,
        { ...inceptionItem, voteAverage: 8.4, voteCount: 25_000, popularity: 150 },
        300,
      );
      expect(highVoteSignals.preferenceFitScore).toBe(0);
      expect(highVoteSignals.qualitySignal).toBeGreaterThan(0.83);
      expect(highVoteSignals.qualitySignal).toBeLessThan(0.84);
      expect(highVoteSignals.popularitySignal).toBeGreaterThan(0);

      const missingVoteSignals = computeColdStartCandidateSignals(
        emptyProfile,
        { ...inceptionItem, voteAverage: 10.0, popularity: 150 },
        300,
      );
      expect(missingVoteSignals.qualitySignal).toBeCloseTo(0.60964, 5);

      const emptyExplanation = buildContentRecommendationExplanation({
        builtProfile: emptyProfile,
        candidateTitle: "Inception",
        candidateGenreIds: inceptionItem.genreIds,
        candidateLanguage: "en",
        candidateVector: vectorizeMediaItem(inceptionItem, null),
        similarityBreakdown: {
          genreSimilarity: 0,
          tfidfSimilarity: 0,
          languageMatch: 0,
          combinedContentSimilarity: 0,
        },
      });
      expect(emptyExplanation.breakdown.primaryDriver).toBe("cold_start_quality");
      expect(emptyExplanation.breakdown.topSeenMatchTitle).toBeNull();
      expect(emptyExplanation.summary).not.toMatch(/%/);
      expect(emptyExplanation.summary).not.toMatch(/probability/i);

      // Onboarding-only user
      const onboardingProfile = buildUserContentProfile({
        preferences: {
          preferredGenres: [878],
          preferredLanguages: ["en"],
          region: "IN",
          onboardingCompleted: true,
        },
        vocabulary: null,
      });
      expect(onboardingProfile.scenario).toBe("onboarding_only");
      expect(onboardingProfile.profile.isColdStart).toBe(true);

      const candVec = vectorizeMediaItem(interstellarItem, null);
      const sim = scoreContentCandidate(onboardingProfile.profile, candVec);
      const onboardingExplanation = buildContentRecommendationExplanation({
        builtProfile: onboardingProfile,
        candidateTitle: interstellarItem.title,
        candidateGenreIds: interstellarItem.genreIds,
        candidateLanguage: interstellarItem.originalLanguage,
        candidateVector: candVec,
        similarityBreakdown: sim,
      });

      expect(onboardingExplanation.breakdown.primaryDriver).toBe(
        "explicit_preferences",
      );
      expect(onboardingExplanation.breakdown.topGenreNames).toContain(
        "Science Fiction",
      );
      expect(onboardingExplanation.summary).toContain("Science Fiction");
      expect(onboardingExplanation.summary).toContain("EN");
      expect(onboardingExplanation.summary).toContain("text model unavailable");
      expect(onboardingExplanation.summary).not.toMatch(/%/);
    });

    it("grounds explanations in actual liked items, matched genres, and frozen TF-IDF terms", () => {
      const vocab = makeFrozenVocab();
      const built = buildUserContentProfile({
        seenHistory: [
          {
            ...inceptionItem,
            posterPath: null,
            voteAverage: 8.4,
            feedback: "like",
            watchedAt: "2026-12-01T10:00:00Z",
          },
        ],
        vocabulary: vocab,
      });

      const candVec = vectorizeMediaItem(interstellarItem, vocab);
      const sim = scoreContentCandidate(built.profile, candVec);
      const explanation = buildContentRecommendationExplanation({
        builtProfile: built,
        candidateTitle: interstellarItem.title,
        candidateGenreIds: interstellarItem.genreIds,
        candidateLanguage: interstellarItem.originalLanguage,
        candidateVector: candVec,
        similarityBreakdown: sim,
      });

      expect(explanation.breakdown.primaryDriver).toBe("history_and_genre");
      expect(explanation.breakdown.topSeenMatchTitle).toBe("Inception");
      expect(explanation.breakdown.topGenreNames).toEqual(["Science Fiction"]);
      expect(explanation.breakdown.topSemanticTerms).toContain("time");
      expect(explanation.summary).toContain("Similar to Inception");
      expect(explanation.summary).toContain("Science Fiction");
      expect(explanation.summary).toContain("Themes: time");
      expect(explanation.summary).not.toMatch(/%/);
    });
  });
});
