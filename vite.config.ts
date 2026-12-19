/// <reference types="vitest/config" />
import { sentryVitePlugin } from "@sentry/vite-plugin";
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const isHostedBuild = process.env.VERCEL === "1" && Boolean(process.env.VERCEL_DEPLOYMENT_ID);
  const enableSentrySourceMaps = command === "build" && isHostedBuild && env.SENTRY_MAP_HANDOFF === "true";
  const release = env.VERCEL_GIT_COMMIT_SHA;

  if (enableSentrySourceMaps && (!env.VITE_SENTRY_DSN || !release)) {
    throw new Error("Missing public Sentry DSN or release commit");
  }
  const sentryBuild = () =>
    sentryVitePlugin({
      telemetry: false,
      release: { name: release, inject: false, create: false, finalize: false, setCommits: false },
      sourcemaps: { disable: "disable-upload" },
    });

  return {
    base: command === "build" ? "./" : "/",
    build: {
      sourcemap: enableSentrySourceMaps ? "hidden" : false,
    },
    define: enableSentrySourceMaps
      ? { "import.meta.env.VITE_SENTRY_RELEASE": JSON.stringify(release) }
      : undefined,
    plugins: [
      react(),
      enableSentrySourceMaps && sentryBuild(),
    ],
    worker: {
      format: "es",
      plugins: () => (enableSentrySourceMaps ? [sentryBuild()] : []),
    },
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
