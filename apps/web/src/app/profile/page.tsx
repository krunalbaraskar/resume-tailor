"use client";

import { useUser } from "@clerk/nextjs";
import { useRouter, useSearchParams } from "next/navigation";
import { FormEvent, Suspense, useEffect, useState } from "react";

import AppShell from "@/components/AppShell";
import { IconTrash } from "@/components/icons";
import { useToast } from "@/components/Toast";
import type { Profile, ProfileEducation } from "@/lib/api";
import { blankSchool, missingRequired, tidyProfile } from "@/lib/profile";
import { useApi, useRequireAuth } from "@/lib/useAuth";

export default function ProfilePage() {
  return (
    <Suspense>
      <ProfileForm />
    </Suspense>
  );
}

function ProfileForm() {
  const ready = useRequireAuth();
  const { user } = useUser();
  const { getProfile, saveProfile } = useApi();
  const router = useRouter();
  const welcome = useSearchParams().get("welcome") === "1";
  const toast = useToast();
  const [profile, setProfile] = useState<Profile | null>(null);
  const [isNew, setIsNew] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!ready || profile) return;
    getProfile()
      .then((saved) => {
        setIsNew(saved === null);
        // A new profile starts from what the sign-up already knows, and one empty school.
        setProfile(
          saved ?? {
            name: user?.fullName ?? "",
            email: user?.primaryEmailAddress?.emailAddress ?? "",
            phone: "",
            linkedin: "",
            github: "",
            education: [blankSchool()],
          },
        );
      })
      .catch((e: Error) => setError(e.message));
  }, [ready, profile, getProfile, user]);

  const set = (field: keyof Omit<Profile, "education">) => (value: string) =>
    setProfile((p) => (p ? { ...p, [field]: value } : p));
  const setSchool = (index: number, field: keyof ProfileEducation, value: string) =>
    setProfile((p) =>
      p ? { ...p, education: p.education.map((s, i) => (i === index ? { ...s, [field]: value } : s)) } : p,
    );

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!profile) return;
    const body = tidyProfile(profile);
    const missing = missingRequired(body);
    if (missing) {
      setError(missing);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setProfile(await saveProfile(body));
      toast.show("Profile saved");
      if (isNew || welcome) router.replace("/dashboard");
      setIsNew(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save your profile.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell>
      <header>
        <h1>{isNew ? "Set up your profile" : "Your profile"}</h1>
        <p className="meta">
          Every resume you build uses these details for its header and Education section, so you only enter them
          once. Only your name and email are required: anything you leave empty is simply left off the resume.
        </p>
      </header>

      {profile === null ? (
        error ? <p className="error" role="alert">{error}</p> : <p className="muted">Loading your profile…</p>
      ) : (
        <form onSubmit={submit} noValidate>
          <section className="block first">
            <h2>Contact details</h2>
            <div className="form-grid">
              <Field label="Full name" required value={profile.name} onChange={set("name")} autoComplete="name" />
              <Field label="Email" required type="email" value={profile.email} onChange={set("email")} autoComplete="email" />
              <Field label="Phone" type="tel" value={profile.phone} onChange={set("phone")} autoComplete="tel"
                placeholder="+91 98765 43210" />
              <Field label="LinkedIn" value={profile.linkedin} onChange={set("linkedin")}
                placeholder="linkedin.com/in/your-name" />
              <Field label="GitHub" value={profile.github} onChange={set("github")}
                placeholder="github.com/your-name" />
            </div>
          </section>

          <section className="block">
            <div className="row space">
              <h2>Education</h2>
              <button
                type="button"
                className="btn"
                disabled={profile.education.length >= 8}
                onClick={() => setProfile({ ...profile, education: [...profile.education, blankSchool()] })}
              >
                Add school
              </button>
            </div>
            {profile.education.length === 0 && (
              <p className="empty">No schools added. Your uploaded resume&apos;s education is used instead, if it has any.</p>
            )}
            <ol className="school-list">
              {profile.education.map((school, i) => (
                <li key={i} className="school">
                  <div className="row space">
                    <span className="item-co">School {i + 1}</span>
                    <button
                      type="button"
                      className="icon-btn"
                      aria-label={`Remove school ${i + 1}`}
                      title="Remove"
                      onClick={() =>
                        setProfile({ ...profile, education: profile.education.filter((_, j) => j !== i) })
                      }
                    >
                      <IconTrash size={16} />
                    </button>
                  </div>
                  <div className="form-grid">
                    <Field label="School or university" required value={school.institution}
                      onChange={(v) => setSchool(i, "institution", v)} placeholder="Indian Institute of Technology Patna" />
                    <Field label="Location" value={school.location} onChange={(v) => setSchool(i, "location", v)}
                      placeholder="Patna, India" />
                    <Field label="Degree or qualification" value={school.degree}
                      onChange={(v) => setSchool(i, "degree", v)} placeholder="B.Tech in Computer Science" />
                    <Field label="Grade" value={school.grade} onChange={(v) => setSchool(i, "grade", v)}
                      placeholder="CPI: 8.53 or 85.8%" />
                    <Field label="Dates" value={school.dates} onChange={(v) => setSchool(i, "dates", v)}
                      placeholder="Aug 2023 – May 2027" />
                  </div>
                </li>
              ))}
            </ol>
          </section>

          <div className="row form-actions">
            {error && <p className="error" role="alert">{error}</p>}
            <button className="btn primary big" type="submit" disabled={busy}>
              {busy ? "Saving…" : isNew ? "Save and continue" : "Save profile"}
            </button>
          </div>
        </form>
      )}
    </AppShell>
  );
}

function Field({
  label,
  value,
  onChange,
  required = false,
  type = "text",
  placeholder,
  autoComplete,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  required?: boolean;
  type?: string;
  placeholder?: string;
  autoComplete?: string;
}) {
  return (
    <label className="field">
      <span>
        {label} {required ? <span className="required" aria-hidden="true">*</span> : <span className="hint">optional</span>}
      </span>
      <input
        type={type}
        value={value}
        required={required}
        aria-required={required}
        placeholder={placeholder}
        autoComplete={autoComplete}
        maxLength={300}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}
