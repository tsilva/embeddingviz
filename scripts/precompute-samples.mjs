import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { createServer } from "vite";
import { env } from "@huggingface/transformers";

const vite = await createServer({
  configFile: false,
  appType: "custom",
  server: { middlewareMode: true, ws: false, watch: null },
});
const cache = await mkdtemp(join(tmpdir(), "embeddingviz-samples-"));
env.cacheDir = cache;

try {
  const { SAMPLE_SNIPPETS: snippets } = await vite.ssrLoadModule("/src/samples.ts");
  const { MODEL_PRESETS } = await vite.ssrLoadModule("/src/data.ts");
  const { buildEmbeddingInputPlan, createEmbeddingRun } = await vite.ssrLoadModule("/src/lib/embeddings.ts");
  const { embeddingSpaceId, nearestNeighborsForPoint } = await vite.ssrLoadModule("/src/lib/comparisons.ts");
  const { projectReduction } = await vite.ssrLoadModule("/src/lib/reductions.ts");
  const model = MODEL_PRESETS[0];
  const onStatus = ({ phase, message }) => {
    if (phase !== "loading") console.log(message);
  };
  const request = { model, inputType: "text", snippets, files: [], onStatus };
  const inputPlan = await buildEmbeddingInputPlan(request);
  const { points } = await createEmbeddingRun({ ...request, inputPlan, outputMode: "final", reduction: "PCA" });
  if (points.length !== snippets.length || points.some((point, i) => point.inputId !== snippets[i].id || point.chunkCount !== 1)) {
    throw new Error("Expected one point per example in source order");
  }

  const dimensions = points[0].vector.length;
  const vectors = new Float32Array(points.length * dimensions);
  const spaceId = embeddingSpaceId(model, "final");
  const coordinates = { PCA: points.map(({ x, y, z }) => [x, y, z]) };
  const embeddings = points.map((point) => point.vector);
  for (const method of ["UMAP", "t-SNE"]) {
    const result = await projectReduction(embeddings, method, onStatus);
    coordinates[method] = result.coordinates;
  }

  for (const [method, layout] of Object.entries(coordinates)) {
    if (layout.length !== points.length || layout.some((row) => row.length !== 3 || !row.every(Number.isFinite))) {
      throw new Error(`Invalid ${method} sample coordinates`);
    }
    coordinates[method] = layout.map((row) => row.map((n) => Number(n.toFixed(6))));
  }

  const indices = new Map(points.map((point, i) => [point, i]));
  const rows = points.map((point, i) => {
    if (point.vector.length !== dimensions || !Array.from(point.vector).every(Number.isFinite)) {
      throw new Error("Invalid sample embedding");
    }
    vectors.set(point.vector, i * dimensions);
    const neighbors = nearestNeighborsForPoint(point, [{ points, spaceId }], 10);
    return [
      point.tokenCount,
      ...neighbors.flatMap(({ point: other, similarity }) => [indices.get(other), Number(similarity.toFixed(4))]),
    ];
  });
  const sha256 = (data) => createHash("sha256").update(data).digest("hex");
  const metadata = {
    spaceId,
    dimensions,
    chunkSize: inputPlan.chunkSize,
    overlapTokens: inputPlan.overlapTokens,
    sourceHash: sha256(JSON.stringify(snippets)),
    vectorHash: sha256(vectors),
  };
  const preview = JSON.stringify({ ...metadata, coordinates, rows }) + "\n";
  await writeFile(new URL("../src/samples.f32", import.meta.url), vectors);
  await writeFile(new URL("../src/samples.preview.json", import.meta.url), preview);
  console.log(`Generated ${points.length} × ${dimensions} embeddings and PCA, UMAP and t-SNE layouts`);
} finally {
  await vite.close();
  await rm(cache, { recursive: true, force: true });
}
