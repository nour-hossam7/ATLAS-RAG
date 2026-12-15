export type Locale = "en" | "ar";

export const localeSettings: Record<Locale, { language: string; direction: "ltr" | "rtl" }> = {
  en: { language: "en", direction: "ltr" },
  ar: { language: "ar", direction: "rtl" },
};
