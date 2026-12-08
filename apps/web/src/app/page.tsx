import { auth } from "@clerk/nextjs/server";
import Link from "next/link";
import { redirect } from "next/navigation";

export default async function Home() {
  if (!process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY) return null;
  if ((await auth()).isAuthenticated) redirect("/dashboard");

  return (
    <main className="auth">
      <div className="auth-card stack">
        <div className="brand-row">
          <div className="logo-mark big" aria-hidden="true">R</div>
          <h1 className="brand-name">Resume Tailor</h1>
        </div>
        <p className="meta">Tailor your resume to a job description using your own files.</p>
        <Link href="/sign-in" className="btn primary">Sign in</Link>
        <Link href="/sign-up" className="btn">Create an account</Link>
      </div>
    </main>
  );
}
