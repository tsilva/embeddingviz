import { act } from "react";
import { createRoot, hydrateRoot, type Root } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { SAMPLE_SNIPPETS } from "./samples";
import { MAX_TSNE_POINTS } from "./lib/reductionLimits";
import { buildEmbeddingInputPlan, createEmbeddingRun } from "./lib/embeddings";

vi.mock("./lib/embeddings", () => ({ buildEmbeddingInputPlan: vi.fn(), createEmbeddingRun: vi.fn(), runColor: () => "#2563eb" }));

let root: Root;
let container: HTMLDivElement;
async function click(selector: string) {
  const button = container.querySelector<HTMLButtonElement>(selector);
  expect(button).not.toBeNull();
  await act(async () => { button!.click(); });
}
const twoDimensions = '[aria-label="Projection dimension"] button:first-child';
const threeDimensions = '[aria-label="Projection dimension"] button:last-child';

function animationClock() {
  vi.useFakeTimers({ toFake: ["performance", "requestAnimationFrame", "cancelAnimationFrame", "setTimeout", "clearTimeout"] });
  const advance = (ms: number) => act(async () => { vi.advanceTimersByTime(ms); });
  const marker = () => Number(container.querySelector('[data-testid="selected-point-marker"]')!.getAttribute("cx"));
  return { advance, marker };
}

async function select(selector: string, value: string) {
  await act(async () => {
    const element = container.querySelector<HTMLSelectElement>(selector)!;
    element.value = value;
    element.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

beforeEach(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  vi.mocked(buildEmbeddingInputPlan).mockImplementation(async ({ inputType, model, onStatus }) => {
    onStatus({ phase: "ready", message: "Plan complete", progress: 1 });
    return { inputType, modelId: model.id, chunkSize: 126, overlapTokens: 24, items: [], samples: [], totalTokens: 2, totalChunks: 2, skippedCount: 0 };
  });
  vi.mocked(createEmbeddingRun).mockImplementation(async ({ onStatus }) => {
    onStatus({ phase: "ready", message: "Run complete", progress: 1 });
    return { explained: [1, 0, 0], points: ["alpha", "beta"].map((label, index) => ({ id: label, label, snippet: label, source: "test", output: "Final embedding", vector: [index, 1], x: index, y: 0, z: 1 })) };
  });
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => { root.render(<App />); });
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  container.remove();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

describe("run workflow", () => {
  it("reuses the prerendered markup and runs a projection after hydration", async () => {
    await act(async () => { root.unmount(); });
    container.innerHTML = renderToString(<App />);
    const button = container.querySelector('[data-testid="run-projection"]');
    expect(button).not.toBeNull();
    expect(container.querySelector(".plotCaption")?.textContent).toContain("912 points · 384 dimensions");
    expect(container.querySelector('[data-testid="selected-point-label"]')?.textContent).toBe("Alpine meadows");
    expect(container.querySelectorAll('[data-testid="nearest-row"]')).toHaveLength(10);
    const onRecoverableError = vi.fn();

    await act(async () => {
      root = hydrateRoot(container, <App />, { onRecoverableError });
    });

    expect(onRecoverableError).not.toHaveBeenCalled();
    expect(buildEmbeddingInputPlan).not.toHaveBeenCalled();
    expect(createEmbeddingRun).not.toHaveBeenCalled();
    expect(container.querySelector(".runCard")).toBeNull();
    await click('[data-testid="nearest-row"]');
    expect(container.querySelector('[data-testid="selected-point-label"]')?.textContent).not.toBe("Alpine meadows");
    expect(container.querySelector('[data-testid="run-projection"]')).toBe(button);
    await click('[data-testid="run-projection"]');
    expect(createEmbeddingRun).toHaveBeenCalledTimes(1);
  });

  it("draws the sample preview immediately and clears a filtered plot", async () => {
    const getContext = vi.mocked(HTMLCanvasElement.prototype.getContext);
    expect(getContext).toHaveBeenCalledWith("webgl", { antialias: true });

    const context = {
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      stroke: vi.fn(),
    };
    getContext.mockImplementation((type) =>
      type === "2d" ? context as unknown as CanvasRenderingContext2D : null,
    );

    await click(".inputChoice");
    expect(createEmbeddingRun).not.toHaveBeenCalled();
    expect(context.arc).toHaveBeenCalledTimes(SAMPLE_SNIPPETS.length);
    context.clearRect.mockClear();
    context.arc.mockClear();

    const search = container.querySelector<HTMLInputElement>('[aria-label="Search points"]')!;
    const setInputValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    await act(async () => {
      setInputValue.call(search, "no matching point");
      search.dispatchEvent(new Event("input", { bubbles: true }));
    });

    expect(container.querySelector(".emptyPlot")?.textContent).toContain("No points match");
    expect(context.clearRect).toHaveBeenCalledTimes(1);
    expect(context.arc).not.toHaveBeenCalled();
  });

  it("shows inference errors after a successful plan and recovers on retry", async () => {
    vi.mocked(createEmbeddingRun).mockRejectedValueOnce(new Error("Model download failed"));
    await click('[data-testid="run-projection"]');
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("Model download failed");
    expect(container.querySelector<HTMLButtonElement>('[data-testid="run-projection"]')?.disabled).toBe(false);
    await click('[data-testid="run-projection"]');
    expect(container.querySelector('[role="alert"]')).toBeNull();
    expect(container.querySelectorAll(".runCard")).toHaveLength(1);
  });

  it("switches immediately with reduced motion without running or losing the selected sample", async () => {
    vi.stubGlobal("matchMedia", (query: string) =>
      Object.assign(new EventTarget(), { matches: query === "(prefers-reduced-motion: reduce)" }),
    );
    await act(async () => { root.render(<App key="reduced-motion" />); });
    await click(".inputChoice");
    const marker = () => container.querySelector('[data-testid="selected-point-marker"]')!.getAttribute("cx");
    const pca = marker();
    const neighbors = container.querySelector(".nearestGroups")!.textContent;
    const { advance } = animationClock();
    await click(threeDimensions);
    expect(marker()).not.toBe(pca);
    const still = marker();
    await advance(2300);
    expect(marker()).toBe(still);
    expect(container.querySelector('[title="Pause rotation"]')).toBeNull();
    await click(twoDimensions);
    expect(marker()).toBe(pca);
    await click('[data-testid="reduction-UMAP"]');
    const umap = marker();
    await click('[data-testid="reduction-t-SNE"]');
    expect(new Set([pca, umap, marker()]).size).toBe(3);
    expect(container.querySelector(".plotCaption")?.textContent).toContain("t-SNE");
    expect(container.querySelector('[data-testid="selected-point-label"]')?.textContent).toBe("Harbor storms");
    expect(container.querySelector(".nearestGroups")?.textContent).toBe(neighbors);
    await click('[data-testid="reduction-PCA"]');
    expect(marker()).toBe(pca);
    expect(container.querySelector(".runCard")).toBeNull();
    expect(buildEmbeddingInputPlan).not.toHaveBeenCalled();
    expect(createEmbeddingRun).not.toHaveBeenCalled();
  });

  it("moves the point cloud and marker together and redirects an unfinished transition", async () => {
    const { advance, marker } = animationClock();
    const context = { clearRect: vi.fn(), beginPath: vi.fn(), arc: vi.fn(), fill: vi.fn(), stroke: vi.fn() };
    vi.mocked(HTMLCanvasElement.prototype.getContext).mockImplementation((type) =>
      type === "2d" ? context as unknown as CanvasRenderingContext2D : null,
    );
    const pca = marker();
    await click('[data-testid="reduction-UMAP"]');
    expect(marker()).toBeCloseTo(pca);
    const start = context.arc.mock.calls.slice(-SAMPLE_SNIPPETS.length);
    await advance(160);
    const mid = marker();
    const moving = context.arc.mock.calls.slice(-SAMPLE_SNIPPETS.length);
    expect(mid).not.toBe(pca);
    expect(moving[4][0]).toBeCloseTo(mid);
    expect(moving.every(([x, y], i) => x !== start[i][0] || y !== start[i][1])).toBe(true);

    await click('[data-testid="reduction-t-SNE"]');
    expect(marker()).toBeCloseTo(mid);
    await advance(160);
    const redirected = marker();
    await advance(400);
    const tsne = marker();
    expect(redirected).toBeGreaterThan(Math.min(mid, tsne));
    expect(redirected).toBeLessThan(Math.max(mid, tsne));
    expect(vi.getTimerCount()).toBe(0);
    await click('[data-testid="reduction-PCA"]');
    await advance(550);
    expect(marker()).toBe(pca);
    expect(createEmbeddingRun).not.toHaveBeenCalled();
  });

  it("animates both dimensions and reverses mid-flight without moving the selection", async () => {
    const { advance, marker } = animationClock();
    const flat = marker();
    await click(threeDimensions);
    expect(marker()).toBeCloseTo(flat);
    await advance(160);
    const outward = marker();
    await advance(400);
    const rotated = marker();
    expect(outward).toBeGreaterThan(Math.min(flat, rotated));
    expect(outward).toBeLessThan(Math.max(flat, rotated));

    await click(twoDimensions);
    expect(marker()).toBeCloseTo(rotated);
    await advance(160);
    const returning = marker();
    expect(returning).toBeGreaterThan(Math.min(flat, rotated));
    expect(returning).toBeLessThan(Math.max(flat, rotated));
    await click(threeDimensions);
    expect(marker()).toBeCloseTo(returning);
    await advance(550);
    expect(marker()).toBe(rotated);
    await click(twoDimensions);
    await advance(550);
    expect(marker()).toBe(flat);
    expect(container.querySelector('[data-testid="selected-point-label"]')?.textContent).toBe("Alpine meadows");
    expect(vi.getTimerCount()).toBe(0);
    expect(createEmbeddingRun).not.toHaveBeenCalled();
  });

  it("rotates only in 3D and pauses for interaction and manual inspection", async () => {
    const { advance, marker } = animationClock();
    const flat = marker();
    await click(threeDimensions);
    await advance(550);
    const start = marker();
    await advance(1000);
    expect(marker()).not.toBe(start);

    const canvas = container.querySelector("canvas")!;
    const move = () => act(async () => { canvas.dispatchEvent(new Event("pointermove", { bubbles: true })); });
    await move();
    const paused = marker();
    await advance(1200);
    await move();
    await advance(1200);
    expect(marker()).toBe(paused);
    await advance(400);
    await advance(500);
    expect(marker()).not.toBe(paused);

    await click('[title="Pause rotation"]');
    const stopped = marker();
    await advance(3000);
    expect(marker()).toBe(stopped);
    await click('[title="Resume rotation"]');
    await advance(400);
    expect(marker()).not.toBe(stopped);
    await click(twoDimensions);
    await advance(550);
    await advance(1000);
    expect(marker()).toBe(flat);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("waits for a long drag to finish and resumes from the manual camera angle", async () => {
    const { advance, marker } = animationClock();
    await click(threeDimensions);
    await advance(550);
    const canvas = container.querySelector("canvas")!;
    canvas.setPointerCapture = vi.fn();
    vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 860, 640));
    const pointer = (type: string, clientX: number) => act(async () => {
      canvas.dispatchEvent(new PointerEvent(type, { bubbles: true, isPrimary: true, clientX, clientY: 300 }));
    });
    const initial = marker();
    await pointer("pointerdown", 300);
    await pointer("pointermove", 420);
    const dragged = marker();
    expect(dragged).not.toBe(initial);
    await advance(3000);
    expect(marker()).toBe(dragged);
    await pointer("pointerup", 420);
    await advance(1400);
    expect(marker()).toBe(dragged);
    await advance(200);
    await advance(150);
    expect(marker()).not.toBe(dragged);
    expect(Math.abs(marker() - dragged)).toBeLessThan(8);
  });

  it("stops automatic rotation in t-SNE and resumes when returning to a 3D projection", async () => {
    const { advance, marker } = animationClock();
    await click(threeDimensions);
    await advance(550);
    await click('[data-testid="reduction-t-SNE"]');
    await advance(550);
    const flat = marker();
    await advance(2200);
    expect(marker()).toBe(flat);
    expect(container.querySelector('[title="Pause rotation"]')).toBeNull();
    await click('[data-testid="reduction-UMAP"]');
    await advance(550);
    const initial = marker();
    await advance(500);
    expect(marker()).not.toBe(initial);
  });

  it("animates dimension changes on a manual run without rerunning the model", async () => {
    await click('[data-testid="run-projection"]');
    const { advance, marker } = animationClock();
    const start = marker();
    await click(threeDimensions);
    expect(marker()).toBeCloseTo(start);
    await advance(160);
    const mid = marker();
    await advance(400);
    expect(new Set([start, mid, marker()]).size).toBe(3);
    expect(createEmbeddingRun).toHaveBeenCalledOnce();
  });

  it("uses Run for edited samples and other models, then restores instant switching", async () => {
    await click('[data-testid="reduction-UMAP"]');
    await select("#model", "Xenova/clip-vit-base-patch32");
    await click('[data-testid="reduction-t-SNE"]');
    expect(container.querySelector(".plotCaption")?.textContent).toContain("UMAP");
    await select("#model", "Xenova/paraphrase-MiniLM-L3-v2");
    expect(container.querySelector('[data-testid="reduction-UMAP"]')?.getAttribute("aria-pressed")).toBe("true");
    await click('[data-testid="remove-input"]');
    await click('[data-testid="reduction-PCA"]');
    expect(container.querySelector(".plotCaption")?.textContent).toContain("UMAP");
    await click('[data-testid="run-projection"]');
    expect(createEmbeddingRun).toHaveBeenCalledOnce();
    expect(vi.mocked(createEmbeddingRun).mock.calls[0][0].reduction).toBe("PCA");
  });

  it("keeps the displayed PCA label when next-run UMAP is chosen", async () => {
    await click('[data-testid="run-projection"]');
    await click('[data-testid="reduction-UMAP"]');
    expect(container.querySelector(".plotCaption")?.textContent).toContain("PCA");
    expect(container.querySelector('[data-testid="reduction-UMAP"]')?.getAttribute("aria-pressed")).toBe("true");
    expect(createEmbeddingRun).toHaveBeenCalledTimes(1);
  });

  it("shows one independent projection and excludes other-model neighbors", async () => {
    await click('[data-testid="run-projection"]');
    await select("#model", "Xenova/clip-vit-base-patch32");
    await click('[data-testid="run-projection"]');
    expect(container.querySelectorAll('.runCard input:checked')).toHaveLength(1);
    expect(container.querySelectorAll('[data-testid="nearest-row"]')).toHaveLength(1);
    await click('.runCard:nth-of-type(2) input');
    expect(container.querySelector(".plotCaption")?.textContent).toContain("paraphrase-MiniLM-L3-v2");
    expect(container.querySelectorAll('.runCard input:checked')).toHaveLength(1);
  });

  it("switches plot and inspector together when a saved neighbor is selected", async () => {
    await click('[data-testid="run-projection"]');
    await click('[data-testid="run-projection"]');
    // The same source ID in a second run is distinct and a valid neighbor.
    expect(container.querySelectorAll('[data-testid="nearest-row"]')).toHaveLength(3);
    await click('[data-testid="nearest-row"]');
    expect(container.querySelector<HTMLInputElement>('.runCard:nth-of-type(2) input')?.checked).toBe(true);
    expect(container.querySelectorAll('.runCard input:checked')).toHaveLength(1);
  });

  it("provides unique, evenly balanced sample inputs within the t-SNE limit", () => {
    expect(SAMPLE_SNIPPETS).toHaveLength(912);
    expect(SAMPLE_SNIPPETS.length).toBeLessThan(MAX_TSNE_POINTS);
    for (const key of ["id", "text", "name"] as const) {
      expect(new Set(SAMPLE_SNIPPETS.map((example) => example[key])).size).toBe(SAMPLE_SNIPPETS.length);
    }
    for (const topic of ["weather", "trails", "ai", "cooking"]) {
      expect(SAMPLE_SNIPPETS.filter((example) => example.topic === topic)).toHaveLength(228);
    }
  });

  it("pages only the sidebar and keeps personal inputs when removing and restoring examples", async () => {
    await click('[title="Next samples"]');
    expect(container.querySelector(".inputChoice")?.textContent).not.toContain("Harbor storms");
    expect(container.querySelectorAll(".inputChoice")).toHaveLength(24);
    await click('[title="Add input"]');
    const composer = container.querySelector("textarea")!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(composer, "Personal text");
      composer.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await click('[title="Add text"]');
    await click('[title="Input details"]');
    await click(".sampleControls > button");
    expect(container.querySelectorAll(".inputChoice")).toHaveLength(1);
    expect(container.querySelector('[data-testid="selected-point-marker"]')).toBeNull();
    expect(container.querySelector(".inputChoice")?.textContent).toContain("Personal text");
    await click(".sampleControls > button");
    expect(container.querySelector('[data-testid="selected-point-marker"]')).not.toBeNull();
    await click('[data-testid="run-projection"]');
    expect(buildEmbeddingInputPlan).toHaveBeenCalledOnce();
    expect(vi.mocked(createEmbeddingRun).mock.calls[0][0].loadVectors).toBeUndefined();
    const inputs = vi.mocked(createEmbeddingRun).mock.calls[0][0].snippets;
    expect(inputs).toHaveLength(913);
    expect(inputs.at(-1)?.text).toBe("Personal text");
  });

  it("selects the matching sample from the sidebar and retains the original input in details", async () => {
    vi.mocked(createEmbeddingRun).mockImplementationOnce(async ({ snippets, onStatus }) => {
      onStatus({ phase: "ready", message: "Complete", progress: 1 });
      return {
        explained: [1, 0, 0],
        points: snippets.map(({ id, text }, index) => ({
          inputId: id, id, label: text.slice(0, 10), snippet: text, source: "Typed text",
          output: "Final embedding", vector: [1, index], x: index, y: 1, z: 0,
        })),
      };
    });
    await click('[data-testid="run-projection"]');
    await click('[data-testid="reduction-UMAP"]');
    expect(container.querySelector(".plotCaption")?.textContent).toContain("UMAP");
    expect(container.querySelector(".runCard")?.textContent).toContain("PCA");
    expect(createEmbeddingRun).toHaveBeenCalledOnce();
    await click('[data-testid="input-row"]:nth-child(5) .inputChoice');
    expect(container.querySelector('.selected .inputChoice')?.getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector('[data-testid="selected-point-label"]')?.textContent).toBe("Alpine meadows");
    expect(container.querySelector('[data-testid="selected-point-tooltip-label"]')?.textContent).toBe("Alpine meadows");
    await click(".expand");
    expect(container.querySelector(".selectedSummary")?.textContent).toContain("Backpackers followed");
    expect(container.querySelectorAll('[data-testid="nearest-row"]')).toHaveLength(10);
    await click('[data-testid="nearest-row"]');
    expect(container.querySelector('[data-testid="selected-point-label"]')?.textContent).not.toBe("Alpine meadows");
  });

  it("disables 3D for a two-dimensional t-SNE result", async () => {
    vi.mocked(createEmbeddingRun).mockImplementationOnce(async ({ onStatus }) => {
      onStatus({ phase: "ready", message: "Complete", progress: 1 });
      return { explained: [0, 0, 0], points: Array.from({ length: 4 }, (_, index) => ({ id: `${index}`, label: `${index}`, snippet: "test", source: "test", output: "final", vector: [1, index], x: index, y: 0, z: 0 })) };
    });
    await click('[data-testid="reduction-t-SNE"]');
    await click('[data-testid="run-projection"]');
    const button = [...container.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "3D");
    expect(button?.disabled).toBe(true);
  });
});
