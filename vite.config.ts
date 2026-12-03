/// <reference types="vitest/config" />
import { sentryVitePlugin } from "@sentry/vite-plugin";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const isHostedBuild = process.env.VERCEL === "1" && Boolean(process.env.VERCEL_DEPLOYMENT_ID);
  const enableSentrySourceMaps = command === "build" && isHostedBuild && env.REQUIRE_SOURCE_MAPS === "true";
  const release = env.VERCEL_GIT_COMMIT_SHA;

  if (enableSentrySourceMaps && (!env.SENTRY_AUTH_TOKEN || !env.VITE_SENTRY_DSN || !release)) {
    throw new Error("Missing Sentry build token, public DSN, or release commit");
  }

  return {
    build: {
      sourcemap: enableSentrySourceMaps ? "hidden" : false,
    },
    define: enableSentrySourceMaps
      ? { "import.meta.env.VITE_SENTRY_RELEASE": JSON.stringify(release) }
      : undefined,
    plugins: [
      react(),
      enableSentrySourceMaps &&
        sentryVitePlugin({
          authToken: env.SENTRY_AUTH_TOKEN,
          org: "tsilva",
          project: "embeddingviz",
          url: env.SENTRY_BASE_URL || "https://sentry.io",
          release: { name: release, setCommits: false },
          sourcemaps: {
            filesToDeleteAfterUpload: ["dist/**/*.map"],
          },
        }),
    ],
    optimizeDeps: {
      exclude: ["@huggingface/transformers"],
    },
    test: {
      environment: "jsdom",
      globals: true,
      include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    },
  };
});
