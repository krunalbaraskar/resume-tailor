/**
 * The address to load Clerk from when it is served through this site's own domain, i.e. when
 * the issuer is https://<site>/__clerk. Otherwise undefined: Clerk uses its own domain.
 */
export function clerkProxyUrl(issuer: string | undefined): string | undefined {
  return issuer?.startsWith("https://") && issuer.endsWith("/__clerk") ? issuer : undefined;
}
