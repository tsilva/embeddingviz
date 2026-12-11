# Production delivery

Successful main-push CI starts `.github/workflows/production-delivery.yml` through
`workflow_run`. The shared `production-ci-check.yml` verifies that the latest CI
for the exact commit succeeded. The pinned `production-vercel-project-check.yml`
rechecks CI and verifies the Vercel team, project, and linked GitHub repository
before staging. Forked, failed, stale, and superseded CI runs cannot deploy.

The project has no application runtime keys to sync. Project verification uses
the existing `VERCEL_TOKEN` in the protected GitHub Production environment.
It sends read-only requests to GitHub and Vercel without reading Infisical or
changing environment variables. The Sentry uploader retains its separate
Production credential route.

GitHub Actions builds and stages a prebuilt deployment from the verified
commit. Automatic Git deployments in Vercel are disabled. Use **Actions →
Production delivery → Run workflow → main** to retry after fixing a failure.
A run for a superseded commit must be replaced with a fresh run for the current
main commit. Select **stage_prebuilt** to verify staging before promotion.
Deployment tokens need rotation before they expire.

## Sentry release monitoring

The shared `production-sentry-trusted-prebuilt.yml@main` workflow builds with
the public Production Config key `VITE_SENTRY_DSN` and records the exact
release commit. The build seals its source maps for the separate uploader and
removes the plaintext maps before staging on Vercel. The uploader uses the
existing Infisical Production reader and waits for Sentry to process the maps
for `tsilva/embeddingviz`. Production promotion requires that upload to pass.
The Sentry CI credential is confined to the upload job.

## Documentation-only changes

CI still runs on `main`. Before automatic delivery, GitHub compares the candidate
with the previous successful automatic run. Changes confined to Markdown under
`docs/` and the root documentation files listed in the workflow skip deployment.
The check considers both names of a renamed file. Mixed changes, missing history,
divergent commits and comparisons of 300 or more files follow normal delivery.
Manual and secret-change dispatches still require successful CI and bypass this filter.
