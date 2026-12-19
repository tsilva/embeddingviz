// A worker entry must share the document origin. Load the reviewed, immutable
// module from the asset host without sending any user input over the network.
export function moduleWorker(src: string) {
  const url = new URL(src, location.href);
  if (url.origin === location.origin) return new Worker(url, { type: "module" });
  if (url.origin !== "https://assets-embeddingviz.tsilva.eu" || !url.pathname.startsWith("/site-assets/vite/")) {
    throw new Error("Unexpected worker origin");
  }
  const entry = URL.createObjectURL(new Blob([`import ${JSON.stringify(url.href)};`], { type: "text/javascript" }));
  try {
    return new Worker(entry, { type: "module" });
  } finally {
    URL.revokeObjectURL(entry);
  }
}
