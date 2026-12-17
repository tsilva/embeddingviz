# EmbeddingViz development and model execution

## Install

Use Node.js 22.13+ (or Node.js 24+) and npm 11.20.0, pinned in `package.json`.
Install that npm version before cloning:

```bash
npm install --global npm@11.20.0
git clone https://github.com/tsilva/embeddingviz.git
cd embeddingviz
npm ci
npm run dev -- --port auto
```

Open the URL printed by Vite.

## Commands

```bash
npm run dev      # start the Vite dev server on 127.0.0.1
npm run build    # type-check, bundle, and prerender the homepage
npm run preview  # preview the production build locally
```

Production delivery verifies the Sentry source-map upload before promotion. Local builds and ordinary CI skip uploads. Runtime error reporting uses the configured DSN.

## Configuration and behavior

The public homepage at [https://embeddingviz.tsilva.eu/](https://embeddingviz.tsilva.eu/) is the canonical URL listed in `/sitemap.xml`.

- Models are loaded in the browser through `@huggingface/transformers`; remote Hugging Face model files are allowed and browser cache is enabled.
- There is no backend service or persistent app storage. Run history, selected points, and visibility toggles live in React state.
- Model embedding extraction and projection use Web Workers when available, with a main-thread fallback for non-image extraction.
- Token mode can project up to 50,000 tokenizer vocabulary entries.
- The CLIP preset routes text to the text encoder and images to the vision encoder in the shared CLIP embedding space.

## Architecture

![EmbeddingViz architecture diagram](../architecture.png)

Production delivery keeps Vercel secret isolation enabled and distinguishes public configuration from private credentials; see [production delivery](production-delivery.md).
