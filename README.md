<p align="center">
  <img src="./logo.png" alt="EmbeddingViz" width="420" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🔎 Explore embedding spaces in your browser 🧭</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/embeddingviz/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/embeddingviz/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/embeddingviz/actions/workflows/production-delivery.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/embeddingviz/production-delivery.yml?branch=main&amp;label=Deploy" alt="Production delivery workflow status on main" /></a>
  <a href="https://github.com/tsilva/embeddingviz/blob/main/docs/development.md"><img src="https://img.shields.io/badge/Node.js-22.13%2B%20or%2024%2B-blue" alt="Node.js 22.13+ or 24+" /></a>
  <a href="https://github.com/tsilva/embeddingviz/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

EmbeddingViz shows how an embedding model represents text, files and tokens as points in a plot. Choose a point to inspect its input or compare projections of the same data.

## Try it

[Open EmbeddingViz](https://embeddingviz.tsilva.eu/) to explore 912 precomputed examples. Select a point to see its closest matches under **Nearest points**. Expand the bottom panel to read the original text.

To try your own phrases, open **…** beside **Inputs**, choose **Remove samples**, then enter at least two phrases. Press Enter after each and choose **Run**. The model runs in your browser and may download files from Hugging Face.

[Model options, local setup and development](docs/development.md)

## License

Licensed under the [MIT License](./LICENSE).
