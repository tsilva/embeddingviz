# Production delivery

Successful push CI on main starts `.github/workflows/production-delivery.yml`.
The pinned `embeddingviz-delivery.yml` broker verifies the current main commit,
exact successful CI, caller file and Vercel destination. The caller passes no
deployment secrets. The GitHub OIDC reader has Viewer access to the isolated
EmbeddingViz deployment project in Infisical. Rotate `VERCEL_TOKEN` there at the
Production root before expiry. There are no application runtime secrets to sync.
Keep Require Separate Values enabled and automatic Git deployments disabled.

The unprivileged GitHub Actions build receives only the public Production
Config setting `VITE_SENTRY_DSN`. It embeds the commit, seals source maps for
the separate uploader and removes plaintext maps. A trusted job verifies the
static artifact and stages it without assigning domains. The uploader uses its
own Infisical route and waits for Sentry to process the maps. Promotion requires
that check, the same run and digest, and an unchanged Production alias. The
broker verifies `embeddingviz.tsilva.eu` after promotion. Keep the previous
READY deployment for rollback.

For a fresh owner dispatch use **Actions → Production delivery → Run workflow → main**.
Select **stage_prebuilt** to verify staging and Sentry without moving the alias.
Do not rerun an old attempt. Coordinate changes to the caller file with its
reviewed digest and exact OIDC workflow pin in the shared delivery repository.

## Documentation-only changes

CI still runs on `main`. Before automatic delivery, GitHub compares the candidate
with the previous successful automatic run. Changes confined to Markdown under
`docs/` and the root documentation files listed in the workflow skip deployment.
The check considers both names of a renamed file. Mixed changes, missing history,
divergent commits and comparisons of 300 or more files follow normal delivery.
Manual dispatches still require successful CI and bypass this filter.

## Cloudflare delivery

The release broker packages the Vite module graph after sealing source maps.
JavaScript, CSS, worker modules, the ONNX WebAssembly runtime and selected
public images are served by `assets-embeddingviz.tsilva.eu`. A digest of the
graph versions relative imports together. The HTML references a SHA-256
manifest and preconnects to the asset hostname. Only the hashed ONNX runtime
has a 32 MiB limit. Other assets retain the 16 MiB limit. The site processes
user inputs in the browser. Never include user files or source maps in R2.

Keep the application hostname proxied. Allow anonymous GET and HEAD requests
from the application origin on the asset bucket. The authenticated publisher
has a create-only upload path and verifies stored checksums. Cache immutable
assets for a year. Browsers revalidate the homepage and Cloudflare caches
anonymous HTML for up to 24 hours. Bypass cookies, authorization, query strings,
ranges and private requests. Keep existing analytics exclusions.

Pin the cache, delivery and invalidation workflows to the same reviewed
revision. Verify both the pre-promotion warm page and published asset receipts.
After the alias moves, invalidate only `embeddingviz.tsilva.eu`. Check the
new release marker, manifest, loaded application bundles, warm HIT and
bypasses. A failed check after promotion can mean the new version is live.
Inspect the alias before taking recovery action. The scheduled job and the
manual `cache_audit` input run read-only checks without publishing.

For an authorized rollback, restore the retained READY deployment with its
original manifest, purge only the site hostname and verify the restored release
and assets before declaring recovery. Keep old R2 graphs for rollback and open
tabs. Do not purge the asset hostname or the entire zone.

## Brand exports

Keep original artwork and the Apple and Google store exports in
`image-assets/`. The store manifest resolves relative to that directory.
Only browser assets belong in `public/brand/`. Check both manifests after
regenerating icons and confirm the Vite output excludes source and store files.
