/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  env: { NEXT_PUBLIC_CLERK_KEYLESS_DISABLED: "true" },
  // Produces a minimal self-contained server (.next/standalone) for the Docker image.
  output: "standalone",
};

export default nextConfig;
