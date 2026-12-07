export const locales = ['vi', 'en'] as const;
export type Locale = (typeof locales)[number];
export const defaultLocale: Locale = 'vi';
export const isLocale = (v: string): v is Locale => (locales as readonly string[]).includes(v);
