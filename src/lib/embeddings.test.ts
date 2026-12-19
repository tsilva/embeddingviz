import { beforeEach, describe, expect, it, vi } from "vitest";
import { MODEL_PRESETS } from "../data";
import type { ModelPreset, PlannedEmbeddingSample } from "../types";
import { __testing, buildEmbeddingInputPlan, createEmbeddingRun, extractVectorsCore } from "./embeddings";
import { projectReduction } from "./reductions";
import { pipeline } from "@huggingface/transformers";

vi.mock("@huggingface/transformers", () => ({
  env: {},
  pipeline: vi.fn(async () => async () => ({
    tolist: () => [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
  })),
  AutoProcessor: {
    from_pretrained: vi.fn(async () => async (images: unknown[] | unknown) => ({
      __images: Array.isArray(images) ? images : [images],
    })),
  },
  AutoTokenizer: {
    from_pretrained: vi.fn(async () => {
      const tokenizer = ((texts: string[]) => ({ __texts: texts })) as {
        (texts: string[]): { __texts: string[] };
        encode: (text: string) => number[];
        decode: (ids: number[]) => string;
        get_vocab: () => Map<string, number>;
      };
      tokenizer.encode = (text: string) => text.split(/\s+/).filter(Boolean).map((_, index) => index + 1);
      tokenizer.decode = (ids: number[]) => ids.map((id) => `token-${id}`).join(" ");
      tokenizer.get_vocab = () => new Map();
      return tokenizer;
    }),
  },
  AutoModelForCausalLM: {
    from_pretrained: vi.fn(),
  },
  CLIPTextModelWithProjection: {
    from_pretrained: vi.fn(async () => async (inputs: { __texts: string[] }) => {
      const rows = inputs.__texts.map((_, index) => (index === 0 ? [1, 0, 0] : [0, 0, 1]));
      return {
        text_embeds: {
          dims: [rows.length, 3],
          data: rows.flat(),
        },
      };
    }),
  },
  CLIPVisionModelWithProjection: {
    from_pretrained: vi.fn(async () => async (inputs: { __images: unknown[] }) => {
      const rows = inputs.__images.map(() => [0, 1, 0]);
      return {
        image_embeds: {
          dims: [rows.length, 3],
          data: rows.flat(),
        },
      };
    }),
  },
  RawImage: {
    fromBlob: vi.fn(async (blob: Blob) => blob),
  },
}));

vi.mock("./reductions", () => ({
  projectReduction: vi.fn(async () => ({
    coordinates: [
      [-5, 0, 0],
      [0, 5, 0],
      [5, -5, 0],
    ],
    explained: [0.7, 0.2, 0.1],
  })),
}));

const textModel: ModelPreset = {
  id: "test/text-model",
  label: "Text Model",
  task: "feature-extraction",
  summary: "Text test model",
  recommendedOutput: "final",
  outputModes: ["final"],
  maxInputTokens: 128,
  supportsImages: false,
  note: "Test fixture",
};

const clipModel: ModelPreset = {
  id: "test/clip-model",
  label: "CLIP Model",
  task: "clip-text",
  summary: "CLIP test model",
  recommendedOutput: "final",
  outputModes: ["final"],
  maxInputTokens: 77,
  supportsImages: true,
  note: "Test fixture",
};

describe("embedding internals", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("loads the L6 preset with its published q4 external data and retries a failed download", async () => {
    const model = MODEL_PRESETS[1];
    const snippets = ["alpha", "beta", "gamma"].map((text, index) => ({ id: `retry-${index}`, text }));
    const inputPlan = await buildEmbeddingInputPlan({ model, inputType: "text", snippets, files: [], onStatus: () => {} });
    const request = { model, inputType: "text" as const, outputMode: "final" as const, reduction: "PCA" as const, snippets, files: [], inputPlan, onStatus: () => {} };
    vi.mocked(pipeline).mockRejectedValueOnce(new Error("Temporary model download failure"));
    await expect(createEmbeddingRun(request)).rejects.toThrow("Temporary model download failure");
    await expect(createEmbeddingRun(request)).resolves.toHaveProperty("points");
    expect(pipeline).toHaveBeenCalledTimes(2);
    expect(pipeline).toHaveBeenLastCalledWith("feature-extraction", model.id, expect.objectContaining({ dtype: "q4", use_external_data_format: true }));
  });

  it("batches larger inputs in order and includes the final partial batch", async () => {
    const samples = Array.from({ length: 67 }, (_, i) => ({ text: String(i), label: String(i), source: "text" }));
    const extract = vi.fn(async (texts: string[]) => ({ tolist: () => texts.map((text) => [Number(text), 1]) }));
    vi.mocked(pipeline).mockResolvedValueOnce(extract as never);
    const status = vi.fn();
    const vectors = await extractVectorsCore({ ...textModel, id: "test/batches" }, samples, "text", "final", status);
    expect(extract.mock.calls.map(([texts]) => texts.length)).toEqual([32, 32, 3]);
    expect(vectors.map((row) => row[0])).toEqual(samples.map(({ text }) => Number(text)));
    expect(status).toHaveBeenLastCalledWith(expect.objectContaining({ message: "Embedded 67 of 67 inputs" }));
  });

  it("chunks token ids with bounded overlap and complete coverage", () => {
    const tokenIds = Array.from({ length: 80 }, (_, index) => index + 1);
    const chunks = __testing.chunkTokenIds(tokenIds, 32);

    expect(chunks[0]).toEqual({ ids: tokenIds.slice(0, 32), start: 0, end: 32 });
    expect(chunks[1]).toEqual({ ids: tokenIds.slice(8, 40), start: 8, end: 40 });
    expect(chunks.at(-1)).toEqual({ ids: tokenIds.slice(48, 80), start: 48, end: 80 });
  });

  it("filters special and blank tokenizer samples while preserving token id order", () => {
    const samples = __testing.resolveTokenSamples(
      new Map([
        ["<s>", 0],
        ["[PAD]", 1],
        ["Ġ", 2],
        ["Ġweather", 3],
        ["model", 4],
        ["▁vector", 5],
      ]),
    );

    expect(samples).toEqual([
      ["Ġweather", 3],
      ["model", 4],
      ["▁vector", 5],
    ]);
  });

  it("lists SmolLM2 layer outputs from final to first layer", () => {
    const model = MODEL_PRESETS.find((preset) => preset.id === "HuggingFaceTB/SmolLM2-135M-Instruct");

    expect(model?.recommendedOutput).toBe("final");
    expect(model?.outputModes).toEqual([
      "final",
      ...Array.from({ length: 30 }, (_, index) => `hidden-${29 - index}`),
      "tokens",
    ]);
    expect(__testing.outputLabel("hidden-29", "text-generation")).toBe("Layer 29 · LM value state");
    expect(__testing.outputLabel("hidden-0", "text-generation")).toBe("Layer 0 · LM value state");
    expect(__testing.layerFromOutputMode("hidden-12")).toBe(12);
  });

  it("rejects files incompatible with the selected model", () => {
    const imageFile = new File(["png"], "plot.png", { type: "image/png" });
    const markdownFile = new File(["# notes"], "notes.md", { type: "" });
    const pdfFile = new File(["%PDF"], "notes.pdf", { type: "application/pdf" });

    expect(() => __testing.validateFiles(textModel, "files", [markdownFile])).not.toThrow();
    expect(() => __testing.validateFiles(textModel, "files", [pdfFile])).not.toThrow();
    expect(() => __testing.validateFiles(textModel, "files", [imageFile])).toThrow("Text Model cannot embed image/png");
  });

  it("extracts PDF text before token planning and chunking", async () => {
    const pdfFile = new File([makePdf("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi")], "notes.pdf", {
      type: "application/pdf",
    });
    const statuses: string[] = [];

    const plan = await buildEmbeddingInputPlan({
      model: { ...textModel, maxInputTokens: 4 },
      inputType: "text",
      snippets: [],
      files: [pdfFile],
      onStatus: (status) => statuses.push(status.message),
    });

    expect(plan.items).toEqual([
      expect.objectContaining({
        label: "notes.pdf",
        source: "notes.pdf",
        status: "chunked",
      }),
    ]);
    expect(plan.items[0].tokenCount).toBeGreaterThan(8);
    expect(plan.items[0].chunkCount).toBeGreaterThan(1);
    expect(plan.samples.length).toBe(plan.items[0].chunkCount);
    expect(plan.totalChunks).toBe(plan.items[0].chunkCount);
    expect(statuses.at(-1)).toMatch(/\d+ tokens · \d+ chunks/);
  });

  it("rejects malformed PDF input without executing embedded content", async () => {
    Object.defineProperty(globalThis, "__EMBEDDINGVIZ_PDF_EXECUTED__", {
      configurable: true,
      value: false,
      writable: true,
    });
    const maliciousPdf = new File(
      ["%PDF-1.4\n1 0 obj << /OpenAction << /S /JavaScript /JS (globalThis.__EMBEDDINGVIZ_PDF_EXECUTED__=true) >> >>"],
      "malformed.pdf",
      { type: "application/pdf" },
    );

    await expect(
      buildEmbeddingInputPlan({
        model: textModel,
        inputType: "text",
        snippets: [],
        files: [maliciousPdf],
        onStatus: () => {},
      }),
    ).rejects.toThrow();
    expect((globalThis as typeof globalThis & { __EMBEDDINGVIZ_PDF_EXECUTED__?: boolean }).__EMBEDDINGVIZ_PDF_EXECUTED__).toBe(false);
    delete (globalThis as typeof globalThis & { __EMBEDDINGVIZ_PDF_EXECUTED__?: boolean }).__EMBEDDINGVIZ_PDF_EXECUTED__;
  });

  it("creates a projected run from planned text samples", async () => {
    const samples: PlannedEmbeddingSample[] = ["alpha", "beta", "gamma"].map((label, index) => ({
      id: `sample-${index}`,
      inputId: `input-${index}`,
      text: `${label} text`,
      label,
      parentLabel: label,
      source: "Text snippets",
      kind: "input",
      tokenCount: 2,
      chunkIndex: 1,
      chunkCount: 1,
      tokenStart: 1,
      tokenEnd: 2,
    }));
    const statuses: string[] = [];

    const result = await createEmbeddingRun({
      model: textModel,
      outputMode: "final",
      inputType: "text",
      reduction: "PCA",
      snippets: [],
      files: [],
      inputPlan: {
        inputType: "text",
        modelId: textModel.id,
        chunkSize: 120,
        overlapTokens: 24,
        items: [],
        samples,
        totalTokens: 6,
        totalChunks: 3,
        skippedCount: 0,
      },
      onStatus: (status) => statuses.push(status.phase),
    });

    expect(projectReduction).toHaveBeenCalledWith(
      [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      "PCA",
      expect.any(Function),
      undefined,
    );
    expect(result.explained).toEqual([0.7, 0.2, 0.1]);
    expect(result.points.map((point) => point.inputId)).toEqual(["input-0", "input-1", "input-2"]);
    expect(result.points.map((point) => [point.label, point.x, point.y])).toEqual([
      ["alpha", -5, 0],
      ["beta", 0, 5],
      ["gamma", 5, -5],
    ]);
    expect(statuses).toContain("ready");
  });

  it("routes CLIP text and image inputs to their matching encoders while preserving order", async () => {
    const imageFile = new File(["png"], "plot.png", { type: "image/png" });
    const textFile = new File(["delta notes"], "notes.md", { type: "text/markdown" });

    await createEmbeddingRun({
      model: clipModel,
      outputMode: "final",
      inputType: "text",
      reduction: "PCA",
      snippets: [{ id: "s1", text: "alpha prompt" }],
      files: [imageFile, textFile],
      inputPlan: null,
      onStatus: () => {},
    });

    expect(projectReduction).toHaveBeenLastCalledWith(
      [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      "PCA",
      expect.any(Function),
      undefined,
    );
  });
});

function makePdf(text: string) {
  const stream = `BT /F1 8 Tf 20 120 Td (${escapePdfText(text)}) Tj ET`;
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1200 160] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`,
  ];
  let pdf = "%PDF-1.4\n";
  const offsets = [0];
  objects.forEach((object, index) => {
    offsets.push(pdf.length);
    pdf += `${index + 1} 0 obj\n${object}\nendobj\n`;
  });
  const xrefOffset = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += "0000000000 65535 f \n";
  offsets.slice(1).forEach((offset) => {
    pdf += `${String(offset).padStart(10, "0")} 00000 n \n`;
  });
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  return pdf;
}

function escapePdfText(text: string) {
  return text.replace(/[\\()]/g, (match) => `\\${match}`);
}
