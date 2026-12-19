import { clerkMiddleware, createRouteMatcher } from "@clerk/nextjs/server";

import { clerkProxyUrl } from "@/lib/clerkProxy";

const isProtected = createRouteMatcher(["/dashboard(.*)", "/sessions(.*)", "/profile(.*)"]);

export default clerkMiddleware(async (auth, request) => {
  if (isProtected(request)) await auth.protect();
}, {
  signInUrl: "/sign-in",
  signUpUrl: "/sign-up",
  frontendApiProxy: { enabled: Boolean(clerkProxyUrl(process.env.NEXT_PUBLIC_CLERK_ISSUER)) },
});

export const config = {
  matcher: [
    "/((?!_next|[^?]*\\.(?:html?|css|js(?!on)|jpe?g|webp|png|gif|svg|ttf|woff2?|ico|csv|docx?|xlsx?|zip|webmanifest)).*)",
    "/(api|trpc)(.*)",
    "/__clerk/(.*)",
  ],
};
