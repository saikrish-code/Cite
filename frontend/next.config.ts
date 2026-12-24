import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Only the Docker image runs the standalone server; `npm start` needs a normal build
  output: process.env.BUILD_STANDALONE ? "standalone" : undefined,
  // Without this, opening the dev server at 127.0.0.1 loads a page that never hydrates
  allowedDevOrigins: ["127.0.0.1"],
};

export default nextConfig;
