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
