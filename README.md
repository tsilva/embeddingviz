<p align="center">
  <img src="./logo.png" alt="EmbeddingViz" width="420" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🔎 Explore embedding spaces in your browser 🧭</strong>
  <!-- repo-tagline:end -->
</p>

**Explore embedding spaces in your browser.**

EmbeddingViz is a browser-based React app for exploring how embedding models place text, files, tokens, and model outputs in vector space. It runs local UI state, model execution, dimensionality reduction, and plotting in the user's browser.

Use it to compare small embedding runs, inspect selected points, switch between PCA, UMAP, and t-SNE-style projections, and render dense point clouds with WebGL.

## Install

Use Node.js 22.13+ (or Node.js 24+) and npm 11.20.0, pinned in `package.json`.
Install that npm version before cloning:

```bash
npm install --global npm@11.20.0
git clone https://github.com/tsilva/embeddingviz.git
cd embeddingviz
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173), or the URL printed by Vite if that port is already in use.

## Commands

```bash
npm run dev      # start the Vite dev server on 127.0.0.1
npm run build    # type-check, bundle, and prerender the homepage
npm run preview  # preview the production build locally
```

Production delivery verifies the Sentry source-map upload before promotion. Local builds and ordinary CI skip uploads. Runtime error reporting uses the configured DSN.

## Notes

The public homepage at [https://embeddingviz.tsilva.eu/](https://embeddingviz.tsilva.eu/) is the canonical URL listed in `/sitemap.xml`.

- Models are loaded in the browser through `@huggingface/transformers`; remote Hugging Face model files are allowed and browser cache is enabled.
- There is no backend service or persistent app storage. Run history, selected points, and visibility toggles live in React state.
- Model embedding extraction and projection use Web Workers when available, with a main-thread fallback for non-image extraction.
- Token mode can project up to 50,000 tokenizer vocabulary entries.
- The CLIP preset routes text to the text encoder and images to the vision encoder in the shared CLIP embedding space.

## Architecture

![EmbeddingViz architecture diagram](./architecture.png)

## License

Licensed under the [MIT License](./LICENSE).

Production delivery keeps Vercel secret isolation enabled and distinguishes public configuration from private credentials; see [production delivery](docs/production-delivery.md).
