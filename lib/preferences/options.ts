import type { SupportedRegion } from "@/types/media";

export interface OnboardingLanguageOption {
  readonly code: string;
  readonly label: string;
  readonly nativeLabel?: string;
  readonly category: "indian" | "international";
}

export interface OnboardingRegionOption {
  readonly code: SupportedRegion;
  readonly label: string;
  readonly description: string;
}

/**
 * Valid TMDB ISO 639-1 language codes supported by CineMind's explicit preference
 * contract (`preferredLanguages` in `profiles` and ML `encodeLanguageSubVector`).
 */
export const ONBOARDING_LANGUAGE_OPTIONS: readonly OnboardingLanguageOption[] = [
  {
    code: "en",
    label: "English",
    category: "international",
  },
  {
    code: "hi",
    label: "Hindi",
    nativeLabel: "हिन्दी",
    category: "indian",
  },
  {
    code: "te",
    label: "Telugu",
    nativeLabel: "తెలుగు",
    category: "indian",
  },
  {
    code: "ta",
    label: "Tamil",
    nativeLabel: "தமிழ்",
    category: "indian",
  },
  {
    code: "ml",
    label: "Malayalam",
    nativeLabel: "മലയാളം",
    category: "indian",
  },
  {
    code: "kn",
    label: "Kannada",
    nativeLabel: "ಕನ್ನಡ",
    category: "indian",
  },
  {
    code: "bn",
    label: "Bengali",
    nativeLabel: "বাংলা",
    category: "indian",
  },
  {
    code: "mr",
    label: "Marathi",
    nativeLabel: "मराठी",
    category: "indian",
  },
  {
    code: "ko",
    label: "Korean",
    nativeLabel: "한국어",
    category: "international",
  },
  {
    code: "ja",
    label: "Japanese",
    nativeLabel: "日本語",
    category: "international",
  },
  {
    code: "es",
    label: "Spanish",
    nativeLabel: "Español",
    category: "international",
  },
  {
    code: "fr",
    label: "French",
    nativeLabel: "Français",
    category: "international",
  },
  {
    code: "de",
    label: "German",
    nativeLabel: "Deutsch",
    category: "international",
  },
  {
    code: "it",
    label: "Italian",
    nativeLabel: "Italiano",
    category: "international",
  },
  {
    code: "pt",
    label: "Portuguese",
    nativeLabel: "Português",
    category: "international",
  },
];

export const ONBOARDING_REGION_OPTIONS: readonly OnboardingRegionOption[] = [
  {
    code: "IN",
    label: "India (IN)",
    description: "Default region for regional OTT streaming, rent & buy listings.",
  },
  {
    code: "US",
    label: "United States (US)",
    description: "North America regional catalog & watch availability.",
  },
  {
    code: "GB",
    label: "United Kingdom (GB)",
    description: "UK streaming & digital store availability.",
  },
  {
    code: "CA",
    label: "Canada (CA)",
    description: "Canada streaming & digital availability.",
  },
  {
    code: "AU",
    label: "Australia (AU)",
    description: "Australia streaming & digital availability.",
  },
  {
    code: "JP",
    label: "Japan (JP)",
    description: "Japan streaming & theatrical availability.",
  },
  {
    code: "KR",
    label: "South Korea (KR)",
    description: "South Korea streaming & theatrical availability.",
  },
];
