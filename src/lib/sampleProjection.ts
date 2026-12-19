import { MODEL_PRESETS } from "../data";
import { SAMPLE_SNIPPETS } from "../samples";
import preview from "../samples.preview.json";
import type { EmbeddingInputPlan, EmbeddingPoint, TextSnippet, RunRecord, ReductionMethod } from "../types";

// All three layouts share the same sample order, token counts and neighbors.
const points: EmbeddingPoint[] = SAMPLE_SNIPPETS.map(({ id, text }, index) => {
  const [x, y, z] = preview.coordinates.PCA[index];
  const [tokenCount, ...pairs] = preview.rows[index];
  const neighbors = [];
  for (let i = 0; i < pairs.length; i += 2) {
    neighbors.push({ index: pairs[i], similarity: pairs[i + 1] });
  }
  return {
    id,
    inputId: id,
    label: text,
    parentLabel: text,
    snippet: text,
    source: "Typed text",
    kind: "input",
    output: "Final embedding",
    x,
    y,
    z,
    tokenCount,
    chunkIndex: 1,
    chunkCount: 1,
    tokenStart: 1,
    tokenEnd: tokenCount,
    vector: null,
    preview: { dimensions: preview.dimensions, neighbors },
  };
});

export const sampleRun: RunRecord = {
  id: "samples",
  name: "Samples",
  model: MODEL_PRESETS[0].label,
  spaceId: preview.spaceId,
  output: "Final embedding",
  reduction: "PCA",
  color: "#007aff",
  count: points.length,
  visible: true,
  current: true,
  points,
};

export function hasSampleLayouts(run: RunRecord | undefined): run is RunRecord {
  return (
    run?.spaceId === preview.spaceId &&
    run.points.length === points.length &&
    run.points.every((point, index) => point.inputId === points[index].inputId)
  );
}

export function sampleLayout(run: RunRecord, reduction: ReductionMethod): RunRecord {
  if (run.reduction === reduction) return run;
  const coordinates = preview.coordinates[reduction];
  return {
    ...run,
    reduction,
    points: run.points.map((point, index) => {
      const [x, y, z] = coordinates[index];
      return { ...point, x, y, z };
    }),
  };
}

const sampleIndex = new Map(SAMPLE_SNIPPETS.map((snippet, index) => [snippet.id, index]));

export function precomputedSamples(snippets: TextSnippet[], spaceId: string) {
  if (!snippets.length || spaceId !== preview.spaceId) return null;
  const indices: number[] = [];
  for (const snippet of snippets) {
    const index = sampleIndex.get(snippet.id);
    if (index === undefined || SAMPLE_SNIPPETS[index].text !== snippet.text) return null;
    indices.push(index);
  }

  const items = indices.map((index) => ({
    id: points[index].id,
    label: points[index].label,
    source: points[index].source,
    tokenCount: preview.rows[index][0],
    chunkCount: 1,
    status: "ready" as const,
    message: "Fits in one model call",
  }));
  const plan: EmbeddingInputPlan = {
    inputType: "text",
    modelId: MODEL_PRESETS[0].id,
    chunkSize: preview.chunkSize,
    overlapTokens: preview.overlapTokens,
    items,
    samples: items.map(({ id, label, source, tokenCount }) => ({
      id: id + "-0",
      inputId: id,
      label,
      parentLabel: label,
      text: label,
      source,
      kind: "input",
      tokenCount,
      chunkIndex: 1,
      chunkCount: 1,
      tokenStart: 1,
      tokenEnd: tokenCount,
    })),
    totalTokens: items.reduce((total, item) => total + item.tokenCount, 0),
    totalChunks: items.length,
    skippedCount: 0,
  };

  async function loadVectors() {
    try {
      // Ship the matrix in a lazy JS chunk since production does not serve .f32 assets.
      const { default: vectorsUrl } = await import("../samples.f32?url&inline");
      const response = await fetch(vectorsUrl);
      if (!response.ok) return null;
      const matrix = new Float32Array(await response.arrayBuffer());
      const width = preview.dimensions;
      if (matrix.length !== points.length * width || !matrix.every(Number.isFinite)) return null;
      return indices.map((i) => matrix.subarray(i * width, (i + 1) * width));
    } catch {
      // A stale or offline asset can still fall back to local inference.
      return null;
    }
  }

  const complete = indices.length === points.length && indices.every((index, i) => index === i);
  return { plan, loadVectors, complete };
}
