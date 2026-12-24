import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // On Vercel the backend is served from the same address, see vercel.json
  env:
    process.env.VERCEL && !process.env.NEXT_PUBLIC_API_URL
      ? { NEXT_PUBLIC_API_URL: "/api/v1" }
      : {},
  // Only the Docker image runs the standalone server; `npm start` needs a normal build
  output: process.env.BUILD_STANDALONE ? "standalone" : undefined,
  // Without this, opening the dev server at 127.0.0.1 loads a page that never hydrates
  allowedDevOrigins: ["127.0.0.1"],
};

export default nextConfig;
