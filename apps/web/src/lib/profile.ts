/** Form helpers for the profile page (kept free of React so they can be unit-tested). */

import type { Profile, ProfileEducation } from "./api";

export const blankSchool = (): ProfileEducation => ({
  institution: "",
  location: "",
  degree: "",
  grade: "",
  dates: "",
});

const clean = (value: string) => value.trim().replace(/\s+/g, " ");

/** Trimmed values; a school row left completely empty is dropped rather than rejected. */
export function tidyProfile(profile: Profile): Profile {
  const education = profile.education
    .map((school) => ({
      institution: clean(school.institution),
      location: clean(school.location),
      degree: clean(school.degree),
      grade: clean(school.grade),
      dates: clean(school.dates),
    }))
    .filter((school) => Object.values(school).some(Boolean));
  return {
    name: clean(profile.name),
    email: profile.email.trim(),
    phone: clean(profile.phone),
    linkedin: profile.linkedin.trim(),
    github: profile.github.trim(),
    education,
  };
}

/** The first required field that is missing, as a message; null when the form can be sent. */
export function missingRequired(profile: Profile): string | null {
  if (!profile.name) return "Enter your name.";
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(profile.email)) return "Enter a valid email address.";
  const unnamed = profile.education.findIndex((school) => !school.institution);
  if (unnamed >= 0) return `Enter the school or university name for school ${unnamed + 1}, or remove it.`;
  return null;
}
