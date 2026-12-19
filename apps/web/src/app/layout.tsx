import { ClerkProvider } from "@clerk/nextjs";
import type { Metadata } from "next";
import type { ReactNode } from "react";

import { ToastProvider } from "@/components/Toast";
import { clerkProxyUrl } from "@/lib/clerkProxy";

import "./globals.css";

export const metadata: Metadata = {
  title: "Resume Tailor",
  description: "Tailor your resume to any job description, grounded in your own files.",
};

const proxyUrl = clerkProxyUrl(process.env.NEXT_PUBLIC_CLERK_ISSUER);

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
        />
      </head>
      <body>
        {process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY ? (
          <ClerkProvider
            signInUrl="/sign-in"
            signUpUrl="/sign-up"
            signInFallbackRedirectUrl="/dashboard"
            signUpFallbackRedirectUrl="/profile?welcome=1"
            afterSignOutUrl="/sign-in"
            {...(proxyUrl ? { proxyUrl } : {})}
          >
            <ToastProvider>{children}</ToastProvider>
          </ClerkProvider>
        ) : (
          <p className="center-note">Configure Clerk to use Resume Tailor.</p>
        )}
      </body>
    </html>
  );
}
