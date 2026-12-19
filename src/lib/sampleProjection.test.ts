import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MODEL_PRESETS } from "../data";
import { SAMPLE_SNIPPETS } from "../samples";
import preview from "../samples.preview.json";
import { embeddingSpaceId, nearestNeighborsForPoint } from "./comparisons";
import { hasSampleLayouts, precomputedSamples, sampleLayout, sampleRun } from "./sampleProjection";

const matrix = readFileSync("src/samples.f32");
const sha256 = (data: string | Buffer) => createHash("sha256").update(data).digest("hex");

afterEach(() => vi.unstubAllGlobals());

describe("precomputed samples", () => {
  it("matches the current inputs, model and vector matrix", () => {
    expect(preview.sourceHash).toBe(sha256(JSON.stringify(SAMPLE_SNIPPETS)));
    expect(preview.vectorHash).toBe(sha256(matrix));
    expect(preview.spaceId).toBe(embeddingSpaceId(MODEL_PRESETS[0], "final"));
    expect(preview.rows).toHaveLength(SAMPLE_SNIPPETS.length);
    expect(matrix.byteLength).toBe(4 * preview.dimensions * SAMPLE_SNIPPETS.length);
    expect(preview.rows.every((row) => row.length === 21 && row.every(Number.isFinite))).toBe(true);
  });

  it("keeps all three layouts aligned with the same samples and neighbors", () => {
    expect(hasSampleLayouts(sampleRun)).toBe(true);
    expect(hasSampleLayouts({ ...sampleRun, points: sampleRun.points.slice(1) })).toBe(false);
    expect(hasSampleLayouts({ ...sampleRun, spaceId: "another model" })).toBe(false);
    const positions = new Set<string>();
    for (const method of ["PCA", "UMAP", "t-SNE"] as const) {
      const layout = sampleLayout(sampleRun, method);
      const coords = layout.points.map(({ x, y, z }) => [x, y, z]);
      expect(coords).toEqual(preview.coordinates[method]);
      expect(coords.every((row) => row.every(Number.isFinite))).toBe(true);
      expect(coords.every((row) => row[2] === 0)).toBe(method === "t-SNE");
      expect(
        layout.points.every((point, i) => point.inputId === SAMPLE_SNIPPETS[i].id && point.preview === sampleRun.points[i].preview),
      ).toBe(true);
      positions.add(JSON.stringify(coords[4]));
    }
    expect(positions.size).toBe(3);
  });

  it("returns the same nearest points and scores as full-vector comparisons", async () => {
    const fetchVectors = vi.fn(globalThis.fetch);
    vi.stubGlobal("fetch", fetchVectors);
    const cached = precomputedSamples(SAMPLE_SNIPPETS, preview.spaceId)!;
    expect(cached.complete).toBe(true);
    const point = sampleRun.points[4];
    const neighbors = nearestNeighborsForPoint(point, [sampleRun], 10);
    expect(fetchVectors).not.toHaveBeenCalled();
    const vectors = (await cached.loadVectors())!;
    expect(sha256(Buffer.from(vectors[0].buffer))).toBe(preview.vectorHash);
    const points = sampleRun.points.map((item, i) => ({ ...item, preview: undefined, vector: vectors[i] }));
    const actual = nearestNeighborsForPoint(points[4], [{ ...sampleRun, points }], 10);
    expect(neighbors.map((n) => n.point.id)).toEqual(actual.map((n) => n.point.id));
    expect(neighbors.map((n) => n.similarity)).toEqual(actual.map((n) => Number(n.similarity.toFixed(4))));
  });

  it("only reuses matching samples, in input order, and supports missing assets", async () => {
    const [a, b] = SAMPLE_SNIPPETS;
    expect(precomputedSamples([a, b], "other model")).toBeNull();
    expect(precomputedSamples([a, { ...b, text: "new text" }], preview.spaceId)).toBeNull();
    const subset = precomputedSamples([b, a], preview.spaceId)!;
    expect(subset.complete).toBe(false);
    expect(subset.plan.samples.map((s) => s.inputId)).toEqual([b.id, a.id]);
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(new Response(matrix))
        .mockResolvedValueOnce(new Response("missing", { status: 404 })),
    );
    const vectors = (await subset.loadVectors())!;
    expect(vectors[0][0]).toBe(matrix.readFloatLE(4 * preview.dimensions));
    expect(vectors[1][0]).toBe(matrix.readFloatLE(0));
    expect(await subset.loadVectors()).toBeNull();
  });
});
