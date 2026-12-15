import {
  type BuiltContentProfile,
  dotSparseVectors,
} from "@/lib/ml/scoring";
import {
  getCanonicalGroupForGenreId,
  getGenreLabelById,
} from "@/lib/tmdb/genre-map";
import type {
  ContentSimilarityBreakdown,
  GenreOption,
  MatchContributionBreakdown,
  MediaFeatureVector,
  RecommendationReason,
} from "@/types/media";

export interface ExplanationInput {
  readonly builtProfile: BuiltContentProfile;
  readonly candidateTitle: string;
  readonly candidateGenreIds: readonly number[];
  readonly candidateLanguage: string;
  readonly candidateVector: MediaFeatureVector;
  readonly similarityBreakdown: ContentSimilarityBreakdown;
  readonly catalogGenres?: readonly GenreOption[];
}

const MIN_SEEN_OVERLAP_THRESHOLD = 0.25;
const MIN_SEMANTIC_TERM_CONTRIBUTION = 0.02;

function extractMatchedGenres(
  builtProfile: BuiltContentProfile,
  candidateGenreIds: readonly number[],
  candidateVector: MediaFeatureVector,
  catalogGenres?: readonly GenreOption[],
): { readonly ids: number[]; readonly names: string[] } {
  const matched: { id: number; name: string; score: number }[] = [];
  const profileVec = builtProfile.profile.combinedVector;

  for (const genreId of candidateGenreIds) {
    const exactKey = `genre:${genreId}`;
    const exactContrib =
      (profileVec[exactKey] ?? 0) *
      (candidateVector.denseOrSparseCombined[exactKey] ?? 0);

    // Check only this genre's own canonical cross-media group (never unrelated genres)
    const canonicalGroup = getCanonicalGroupForGenreId(genreId);
    const canonKey = canonicalGroup ? `canon:${canonicalGroup}` : null;
    const canonicalContrib =
      canonKey !== null && Object.hasOwn(profileVec, canonKey)
        ? (profileVec[canonKey] ?? 0) *
          (candidateVector.denseOrSparseCombined[canonKey] ?? 0)
        : 0;

    const totalScore = exactContrib + canonicalContrib * 0.5;
    if (totalScore > 0) {
      const label = getGenreLabelById(genreId, catalogGenres);
      if (label) {
        matched.push({ id: genreId, name: label, score: totalScore });
      }
    }
  }

  matched.sort((a, b) => {
    if (b.score !== a.score) {
      return b.score - a.score;
    }
    return a.id - b.id;
  });

  const uniqueIds: number[] = [];
  const uniqueNames: string[] = [];
  const seenIds = new Set<number>();

  for (const item of matched) {
    if (!seenIds.has(item.id)) {
      seenIds.add(item.id);
      uniqueIds.push(item.id);
      uniqueNames.push(item.name);
    }
    if (uniqueIds.length >= 2) {
      break;
    }
  }

  return { ids: uniqueIds, names: uniqueNames };
}

function extractMatchedSemanticTerms(
  builtProfile: BuiltContentProfile,
  candidateVector: MediaFeatureVector,
): string[] {
  if (!builtProfile.vocabularyAvailable || candidateVector.text.l2Norm <= 0) {
    return [];
  }

  const profileVec = builtProfile.profile.combinedVector;
  const termScores: { term: string; contribution: number }[] = [];

  for (const key of Object.keys(candidateVector.denseOrSparseCombined)) {
    if (!key.startsWith("text:") || !Object.hasOwn(profileVec, key)) {
      continue;
    }
    const contrib =
      (profileVec[key] ?? 0) *
      (candidateVector.denseOrSparseCombined[key] ?? 0);
    if (contrib >= MIN_SEMANTIC_TERM_CONTRIBUTION) {
      termScores.push({
        term: key.slice("text:".length),
        contribution: contrib,
      });
    }
  }

  termScores.sort((a, b) => {
    if (b.contribution !== a.contribution) {
      return b.contribution - a.contribution;
    }
    return a.term.localeCompare(b.term);
  });

  return termScores.slice(0, 3).map((entry) => entry.term);
}

function findTopPositiveSeenContribution(
  builtProfile: BuiltContentProfile,
  candidateVector: MediaFeatureVector,
): { readonly title: string | null; readonly score: number } {
  let bestTitle: string | null = null;
  let bestScore = 0;

  for (const { interaction, vector } of builtProfile.positiveInteractions) {
    // Only cite genuinely liked/explicitly preferred items—never neutral mark_seen
    if (interaction.preferenceWeight < 1.0 || !interaction.item) {
      continue;
    }

    const weightedDot =
      interaction.preferenceWeight *
      dotSparseVectors(
        vector.denseOrSparseCombined,
        candidateVector.denseOrSparseCombined,
      );

    if (
      weightedDot > bestScore ||
      (weightedDot === bestScore &&
        bestTitle !== null &&
        interaction.item.title.localeCompare(bestTitle) < 0)
    ) {
      bestScore = weightedDot;
      bestTitle = interaction.item.title;
    }
  }

  if (bestScore < MIN_SEEN_OVERLAP_THRESHOLD) {
    return { title: null, score: 0 };
  }

  return { title: bestTitle, score: bestScore };
}

/**
 * Deterministically builds a concise, signal-grounded explanation for why
 * a candidate matches a user's content profile (or cold-start state).
 * Never invents preferences, confidence percentages, or probability claims.
 */
export function buildContentRecommendationExplanation(
  input: ExplanationInput,
): RecommendationReason {
  const {
    builtProfile,
    candidateGenreIds,
    candidateLanguage,
    candidateVector,
    similarityBreakdown,
    catalogGenres,
  } = input;

  // 1. True Cold-Start (no history, no onboarding/filter preferences)
  if (
    builtProfile.scenario === "no_history_no_prefs" ||
    builtProfile.profile.combinedNorm <= 1e-12
  ) {
    const fallbackGenreNames = candidateGenreIds
      .map((id) => getGenreLabelById(id, catalogGenres))
      .filter((name): name is string => name !== null)
      .slice(0, 2);

    const genreClause =
      fallbackGenreNames.length > 0
        ? ` in ${fallbackGenreNames.join(" & ")}`
        : "";

    const breakdown: MatchContributionBreakdown = {
      topGenreIds: candidateGenreIds.slice(0, 2),
      topGenreNames: fallbackGenreNames,
      topSemanticTerms: [],
      topSeenMatchTitle: null,
      topSeenContribution: 0,
      collaborativeContribution: null,
      primaryDriver: "cold_start_quality",
    };

    return {
      summary: `Cold-start recommendation${genreClause} ranked by rating and popularity signals`,
      breakdown,
    };
  }

  const matchedGenres = extractMatchedGenres(
    builtProfile,
    candidateGenreIds,
    candidateVector,
    catalogGenres,
  );
  const matchedTerms = extractMatchedSemanticTerms(
    builtProfile,
    candidateVector,
  );
  const topSeen = findTopPositiveSeenContribution(builtProfile, candidateVector);

  const normalizedLang = candidateLanguage.trim().toLowerCase();
  const langKey = normalizedLang.length > 0 ? `lang:${normalizedLang}` : "";
  const hasLanguageOverlap =
    langKey.length > 0 &&
    (builtProfile.profile.combinedVector[langKey] ?? 0) > 0 &&
    similarityBreakdown.languageMatch > 0;

  let primaryDriver: MatchContributionBreakdown["primaryDriver"] =
    "explicit_preferences";

  if (topSeen.title !== null && builtProfile.profile.hasPositiveHistory) {
    primaryDriver = "history_and_genre";
  } else if (
    matchedTerms.length > 0 &&
    similarityBreakdown.tfidfSimilarity > similarityBreakdown.genreSimilarity
  ) {
    primaryDriver = "semantic_overlap";
  }

  const parts: string[] = [];

  if (topSeen.title !== null) {
    parts.push(`Similar to ${topSeen.title}`);
  }

  if (matchedGenres.names.length > 0) {
    parts.push(
      builtProfile.scenario === "onboarding_only"
        ? `Matches preferred genres (${matchedGenres.names.join(", ")})`
        : `Matches ${matchedGenres.names.join(" & ")}`,
    );
  }

  if (hasLanguageOverlap) {
    parts.push(`Preferred language (${normalizedLang.toUpperCase()})`);
  }

  if (matchedTerms.length > 0) {
    parts.push(`Themes: ${matchedTerms.join(", ")}`);
  }

  if (!builtProfile.vocabularyAvailable) {
    parts.push("Genre & language fallback (text model unavailable)");
  }

  const summary =
    parts.length > 0
      ? parts.join(" • ")
      : "Content profile alignment from available metadata";

  const breakdown: MatchContributionBreakdown = {
    topGenreIds: matchedGenres.ids,
    topGenreNames: matchedGenres.names,
    topSemanticTerms: matchedTerms,
    topSeenMatchTitle: topSeen.title,
    topSeenContribution: topSeen.score,
    collaborativeContribution: null,
    primaryDriver,
  };

  return {
    summary,
    breakdown,
  };
}
