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

## Explore a projection

The default dataset has 912 examples, 228 each for weather, hiking, AI and cooking. It combines the original 12 sentences with 900 deterministic variations built from observations, settings and follow-up sentences. The repeated phrases make the examples useful for exploring the visualization. Use independent data for model evaluation. Each point comes from the chosen model. Exact groupings depend on the projection and model.

The app opens with the 912-point PCA projection and the ten nearest neighbors for each sample. With the complete default sample set and model, choose **PCA**, **UMAP** or **t-SNE** to switch immediately without loading a model or starting a run. Points move from their current positions to the new layout. Switching again during the animation redirects them. With reduced motion enabled, positions update immediately. The selection, search and nearest neighbors stay in place. PCA and UMAP support 3D. Switching to t-SNE temporarily uses 2D. The first manual run replaces the preview and starts the run history.

Use **Inputs** to expand the list on small screens. The sidebar pages through 24 samples at a time. **Run** includes every remaining sample across all pages. Open **…** beside Inputs to **Remove samples**. Both removal and **Restore samples** leave your own text, drafts and files untouched. Remove the examples before a faster run on your own inputs. The t-SNE limit is 1,000 points including chunks.

- Use **+** to open the text field. Enter adds an input, Alt+Enter inserts a line break, and **Run** includes unfinished text. Use the paperclip or drop files anywhere in the app.
- **Input details** shows full sample sentences and token planning. The sample names, icons and colors indicate their original topics. Other inputs use the run color. The model still receives the full input text.
- With edited inputs, a different model or a custom result, the projection control sets the method for the next run. The heading identifies the displayed result. UMAP coordinates are centered on their bounds and scaled uniformly for display.
- Select an input to locate its first plotted chunk, or select a point directly. Expand the bottom inspector to read the chunk, token details and nearest points ranked by cosine similarity. **Show neighborhood** limits the plot to the selection and its visible neighbors.
- Switching between **2D** and **3D** animates the points in both sample and custom plots. The plot remembers your last 3D angle. Drag to pan in 2D or rotate in 3D. Hold the primary mouse button while scrolling to zoom, or use the plot controls. The 2D axes appear when the pointer enters the plot.
- In 3D the plot turns once per minute. Hover over a point to hold it still, or drag to choose an angle. Rotation resumes after 1.5 seconds of inactivity. Use **Pause rotation** in the plot controls to keep the view still until you choose **Resume rotation**. Reduced motion disables automatic rotation.
- After a second run, use the saved runs shortcut to switch projections. The session keeps the four most recent runs. Selecting a neighbor from another compatible run switches to that projection.

## Regenerate the sample embeddings

Run `npm run precompute` after changing the sample text or ordering, the default model, preprocessing, projection algorithms or neighbor ranking. The script downloads the public default model (`Xenova/paraphrase-MiniLM-L3-v2`, q8) into a temporary directory, runs the same embedding and projection code as the app and removes its temporary cache. Keep both generated files together and run `npm test` to check them.

- `src/samples.preview.json` contains PCA, UMAP and t-SNE coordinates, token counts, neighbor indices and cosine scores. It ships in the initial bundle.
- `src/samples.f32` stores the 384-dimensional vectors as row-major float32 values in sample order. Vite packages the matrix in a separate JavaScript module that loads only for a manual sample-only run with the default model. If the module is unavailable, the normal inference path takes over. Other models, personal text and compatible files use browser inference.

## Architecture

![EmbeddingViz architecture diagram](../architecture.png)

Production delivery keeps Vercel secret isolation enabled and distinguishes public configuration from private credentials; see [production delivery](production-delivery.md).
