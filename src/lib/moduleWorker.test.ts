import { afterEach, expect, it, vi } from "vitest";
import { moduleWorker } from "./moduleWorker";

afterEach(() => vi.unstubAllGlobals());

it("loads the CDN module from a same-origin worker and releases the temporary URL", () => {
  const src = "https://assets-embeddingviz.tsilva.eu/site-assets/vite/group/assets/test.js";
  const created = vi.fn(() => "blob:local");
  const released = vi.fn();
  const construct = vi.fn();
  vi.stubGlobal("URL", class extends URL {
    static createObjectURL = created;
    static revokeObjectURL = released;
  });
  vi.stubGlobal("Worker", class { constructor(...args: unknown[]) { construct(...args); } });
  moduleWorker(src);
  expect(created).toHaveBeenCalledOnce();
  expect(construct).toHaveBeenCalledWith("blob:local", { type: "module" });
  expect(released).toHaveBeenCalledWith("blob:local");
  expect(() => moduleWorker("https://example.org/run.js")).toThrow("Unexpected worker origin");
  expect(() => moduleWorker("https://assets-embeddingviz.tsilva.eu/unregistered.js")).toThrow();
  expect(construct).toHaveBeenCalledOnce();
});
