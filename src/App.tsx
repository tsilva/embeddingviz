import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Ellipsis,
  Paperclip,
  Plus,
  Search,
  FileText,
  Image as ImageIcon,
  Loader2,
  Play,
  Type,
  X,
} from "lucide-react";
import { SAMPLE_SNIPPETS } from "./samples";
import { MODEL_PRESETS, filePlanItemId } from "./data";
import { sampleLabel } from "./components/sampleLabels";
import { ScatterPlot } from "./components/ScatterPlot";
import { embeddingSpaceId, nearestNeighborsForPoint } from "./lib/comparisons";
import type {
  EmbeddingInputPlan,
  EmbeddingPoint,
  InputPlanItem,
  InputType,
  OutputMode,
  PipelineStatus,
  ReductionMethod,
  RunRecord,
  TextSnippet,
} from "./types";

import { hasSampleLayouts, sampleLayout, sampleRun, precomputedSamples } from "./lib/sampleProjection";

const previewRuns = [sampleRun];
const NEAREST_NEIGHBOR_LIMIT = 10;
const SAMPLE_PAGE_SIZE = 24;
type DragOverlayState = "hidden" | "supported" | "unsupported";

type EmbeddingServices = Pick<typeof import("./lib/embeddings"), "buildEmbeddingInputPlan" | "createEmbeddingRun" | "runColor">;

declare global {
  interface Window {
    __EMBEDDINGVIZ_TEST__?: Partial<EmbeddingServices>;
  }
}

function App({ embeddingServices }: { embeddingServices?: Partial<EmbeddingServices> } = {}) {
  const [modelId, setModelId] = useState(MODEL_PRESETS[0].id);
  const [outputMode, setOutputMode] = useState<OutputMode>("final");
  const [nextReduction, setNextReduction] = useState<ReductionMethod>("PCA");
  const [snippets, setSnippets] = useState<TextSnippet[]>(SAMPLE_SNIPPETS);
  const [samplePage, setSamplePage] = useState(0);
  const samples = useMemo(() => snippets.filter((item) => sampleLabel(item.id)), [snippets]);
  const lastPage = Math.max(0, Math.ceil(samples.length / SAMPLE_PAGE_SIZE) - 1);
  const page = Math.min(samplePage, lastPage);
  const start = page * SAMPLE_PAGE_SIZE;
  const visibleSnippets = useMemo(
    () => [...snippets.filter((item) => !sampleLabel(item.id)), ...samples.slice(start, start + SAMPLE_PAGE_SIZE)],
    [snippets, samples, start],
  );
  const sidebarRef = useRef<HTMLDivElement>(null);
  const selectedRowRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const [addingInput, setAddingInput] = useState(false);
  const [mobileInputsOpen, setMobileInputsOpen] = useState(false);
  const [showPlan, setShowPlan] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [previewId, setPreviewId] = useState<string | null>(null);
  const [composerText, setComposerText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [fileMessage, setFileMessage] = useState("");
  const [dragOverlayState, setDragOverlayState] = useState<DragOverlayState>("hidden");
  const [imagePreviewUrls, setImagePreviewUrls] = useState<Record<string, string>>({});
  const [preparedPlan, setInputPlan] = useState<EmbeddingInputPlan | null>(null);
  const [inputPlanStatus, setInputPlanStatus] = useState<PipelineStatus>({
    phase: "idle",
    message: "Counting tokens",
    progress: 0,
  });
  const runSequence = useRef(0);
  const historyRef = useRef<HTMLElement>(null);
  const [savedRuns, setRuns] = useState<RunRecord[]>([]);
  const baseRuns = savedRuns.length || !samples.length ? savedRuns : previewRuns;
  // Switching layouts changes only the view, never the saved run or its vectors.
  const [sampleMethod, setSampleMethod] = useState<ReductionMethod | null>(null);
  const runs = useMemo(
    () => (sampleMethod ? baseRuns.map((run) => (run.visible ? sampleLayout(run, sampleMethod) : run)) : baseRuns),
    [baseRuns, sampleMethod],
  );
  const [selectedPointId, setSelectedPointId] = useState<string | null>(null);
  const [showNeighborhood, setShowNeighborhood] = useState(false);
  const [query, setQuery] = useState("");
  const [is3d, setIs3d] = useState(false);
  const [autoRotate, setAutoRotate] = useState(true);
  const [status, setStatus] = useState<PipelineStatus>({
    phase: "idle",
    message: "Ready",
    progress: 0,
  });

  const model = useMemo(() => MODEL_PRESETS.find((preset) => preset.id === modelId) ?? MODEL_PRESETS[0], [modelId]);
  const activeOutputMode = model.outputModes.includes(outputMode) ? outputMode : model.recommendedOutput;
  const draftSnippetText = composerText.trim();
  const selectedRun = runs.find((run) => run.visible);
  const selectedPoint = useMemo(
    () => selectedRun?.points.find((point) => point.id === (selectedPointId ?? "s5")) ?? selectedRun?.points[0],
    [selectedPointId, selectedRun],
  );
  const inputPoints = useMemo(() => {
    const first = new Map<string, EmbeddingPoint>();
    for (const point of selectedRun?.points ?? []) {
      if (point.inputId && !first.has(point.inputId)) first.set(point.inputId, point);
    }
    return first;
  }, [selectedRun]);
  const selectedSample = sampleLabel(selectedPoint?.inputId);

  // Scroll only the sidebar, so a point selection never moves the mobile plot.
  useEffect(() => {
    const sidebar = sidebarRef.current;
    const row = selectedRowRef.current;
    if (!sidebar || !row) return;
    const bounds = sidebar.getBoundingClientRect();
    const target = row.getBoundingClientRect();
    const top = bounds.top + (sidebar.querySelector(".inputWidgetHeader")?.clientHeight ?? 0);
    if (target.top < top) sidebar.scrollTop += target.top - top;
    if (target.bottom > bounds.bottom) sidebar.scrollTop += target.bottom - bounds.bottom;
  }, [selectedPoint?.id]);

  const nearestNeighbors = useMemo(
    () => (selectedPoint ? nearestNeighborsForPoint(selectedPoint, runs, NEAREST_NEIGHBOR_LIMIT) : []),
    [runs, selectedPoint],
  );
  const neighborhoodPointIds = useMemo(() => {
    if (!showNeighborhood || !selectedPoint) return null;
    return new Set([selectedPoint.id, ...nearestNeighbors.map((neighbor) => neighbor.point.id)]);
  }, [nearestNeighbors, selectedPoint, showNeighborhood]);
  const isImageModel = model.task === "image-feature-extraction";
  const isClipTextModel = model.task === "clip-text";
  const effectiveInputType: InputType = activeOutputMode === "tokens" ? "tokens" : isImageModel ? "files" : "text";
  const activeFiles = useMemo(() => files.filter((file) => isFileCompatibleWithModel(file, model)), [files, model]);
  const isWorking = status.phase === "loading" || status.phase === "embedding" || status.phase === "projecting";
  const isPlanning = inputPlanStatus.phase === "loading";
  const showComposer = addingInput || composerText.length > 0 || !samples.length || model !== MODEL_PRESETS[0];
  const draftInputCount = !isImageModel && draftSnippetText ? 1 : 0;
  const candidateInputCount =
    effectiveInputType === "tokens"
      ? 2
      : isImageModel
        ? activeFiles.length
        : snippets.filter((snippet) => snippet.text.trim()).length + activeFiles.length + draftInputCount;
  const showInputCount = candidateInputCount !== selectedRun?.count || model.label !== selectedRun?.model || showPlan;
  const canRun = !isWorking && !isPlanning && candidateInputCount >= 2 && (!isImageModel || effectiveInputType === "files");
  const cachedSamples = useMemo(
    () => (activeFiles.length || draftSnippetText ? null : precomputedSamples(snippets, embeddingSpaceId(model, activeOutputMode))),
    [activeFiles, draftSnippetText, snippets, model, activeOutputMode],
  );
  const instantProjection = cachedSamples?.complete === true && hasSampleLayouts(selectedRun);
  const reduction = instantProjection ? selectedRun.reduction : nextReduction;
  const inputPlan = draftSnippetText ? null : (preparedPlan ?? cachedSamples?.plan ?? null);
  const inputPlanItemsById = useMemo(() => new Map(inputPlan?.items.map((item) => [item.id, item]) ?? []), [inputPlan]);
  const canAcceptDroppedFiles = activeOutputMode !== "tokens";
  const isDragOverlayVisible = dragOverlayState !== "hidden";
  const dragDepthRef = useRef(0);
  const projectionController = useRef<AbortController | null>(null);

  useEffect(() => {
    setInputPlan(null);
    if (effectiveInputType === "tokens") {
      setInputPlanStatus({ phase: "idle", message: "Token table loads vocabulary on Run", progress: 0 });
      return;
    }

    if (isImageModel) {
      setInputPlanStatus({ phase: "idle", message: "Vision processor loads on Run", progress: 0 });
      return;
    }

    if (isClipTextModel) {
      setInputPlanStatus({ phase: "idle", message: "Text chunks will be prepared on Run", progress: 0 });
      return;
    }

    setInputPlanStatus({ phase: "idle", message: "Token plan will be prepared on Run", progress: 0 });
  }, [effectiveInputType, files, isClipTextModel, isImageModel, model, snippets]);

  useEffect(() => {
    const nextPreviewUrls = Object.fromEntries(
      files.filter((file) => classifyFile(file) === "image").map((file) => [filePlanItemId(file), URL.createObjectURL(file)]),
    );

    setImagePreviewUrls(nextPreviewUrls);
    return () => {
      Object.values(nextPreviewUrls).forEach((url) => URL.revokeObjectURL(url));
    };
  }, [files]);

  function chooseReduction(method: ReductionMethod) {
    setNextReduction(method);
    if (instantProjection) setSampleMethod(method);
  }

  async function handleRun() {
    const controller = new AbortController();
    projectionController.current = controller;
    try {
      const runSnippets =
        !isImageModel && draftSnippetText
          ? [
              ...snippets,
              {
                id: crypto.randomUUID(),
                text: draftSnippetText,
              },
            ]
          : snippets;
      if (runSnippets !== snippets) {
        setSnippets(runSnippets);
        setComposerText("");
      }

      setStatus({ phase: "loading", message: "Loading projection pipeline", progress: 0.02 });
      const embeddingModule = await import("./lib/embeddings");
      const services: EmbeddingServices = {
        buildEmbeddingInputPlan: embeddingModule.buildEmbeddingInputPlan,
        createEmbeddingRun: embeddingModule.createEmbeddingRun,
        runColor: embeddingModule.runColor,
        ...devMockEmbeddingServices(),
        ...(typeof window === "undefined" ? {} : window.__EMBEDDINGVIZ_TEST__),
        ...embeddingServices,
      };
      const preparedInputPlan =
        effectiveInputType === "tokens" || isImageModel
          ? null
          : (cachedSamples?.plan ??
            (await services.buildEmbeddingInputPlan({
              model,
              inputType: effectiveInputType,
              snippets: runSnippets,
              files: activeFiles,
              onStatus: setInputPlanStatus,
            })));

      setInputPlan(preparedInputPlan);
      setStatus({ phase: "loading", message: cachedSamples ? "Loading sample embeddings" : "Preparing model", progress: 0.04 });
      const result = await services.createEmbeddingRun({
        model,
        outputMode: activeOutputMode,
        inputType: effectiveInputType,
        reduction,
        snippets: runSnippets,
        files: activeFiles,
        inputPlan: preparedInputPlan,
        loadVectors: cachedSamples?.loadVectors,
        onStatus: setStatus,
        signal: controller.signal,
      });

      const runIndex = runSequence.current++;
      const runId = crypto.randomUUID();
      const run: RunRecord = {
        id: runId,
        name: `Run ${runIndex + 1}`,
        inputLabel: runName(effectiveInputType),
        model: model.label,
        spaceId: embeddingSpaceId(model, activeOutputMode),
        output: outputLabel(activeOutputMode, model.task),
        reduction: result.points.length < 4 ? "PCA" : reduction,
        color: services.runColor(runIndex),
        count: result.points.length,
        current: true,
        visible: true,
        points: result.points.map((point) => ({ ...point, id: `${runId}-${point.id}` })),
      };

      setSampleMethod(null);
      setRuns((current) => [run, ...current.map((item) => ({ ...item, current: false, visible: false }))].slice(0, 4));
      setPreviewId(null);
      setSamplePage(0);
      setSelectedPointId(run.points[0]?.id ?? null);
      setQuery("");
      setShowNeighborhood(false);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Embedding run failed";
      setStatus({
        phase: "error",
        message,
        progress: 0,
      });
      setInputPlanStatus((current) => (current.phase === "loading" ? { phase: "error", message, progress: 0 } : current));
    } finally {
      projectionController.current = null;
    }
  }

  function addComposerText() {
    const text = composerText.trim();
    if (!text || isImageModel) return;

    setMobileInputsOpen(true);
    setSnippets((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        text,
      },
    ]);
    setComposerText("");
  }

  function activateInput(id: string) {
    const point = inputPoints.get(id);
    if (point && selectedPoint?.inputId !== id) {
      selectPoint(point);
    } else {
      setPreviewId(previewId === id ? null : id);
      if (point) setQuery("");
    }
  }

  function changeSamplePage(nextPage: number) {
    setSamplePage(nextPage);
    if (sidebarRef.current) sidebarRef.current.scrollTop = 0;
  }

  function toggleSamples() {
    setShowPlan(false);
    setSnippets((current) => (samples.length ? current.filter((item) => !sampleLabel(item.id)) : [...SAMPLE_SNIPPETS, ...current]));
    setSamplePage(0);
    setPreviewId(null);
    if (!savedRuns.length) {
      setQuery("");
      setSelectedPointId(null);
      setShowNeighborhood(false);
    }
  }

  function removeSnippet(id: string) {
    setSnippets((current) => current.filter((snippet) => snippet.id !== id));
  }

  function removeFile(id: string) {
    setFiles((current) => current.filter((file) => filePlanItemId(file) !== id));
    setFileMessage("");
  }

  function toggleRunVisibility(id: string) {
    setSampleMethod(null);
    setRuns((current) => current.map((run) => ({ ...run, visible: run.id === id })));
    setPreviewId(null);
    setSamplePage(0);
    setSelectedPointId(null);
    setQuery("");
    setShowNeighborhood(false);
  }

  function selectPoint(point: EmbeddingPoint) {
    setPreviewId(null);
    if (!selectedRun?.points.includes(point)) {
      setSampleMethod(null);
      setRuns((current) => current.map((run) => ({ ...run, visible: run.points.includes(point) })));
    }
    const sampleIndex = samples.findIndex((sample) => sample.id === point.inputId);
    if (sampleIndex >= 0) setSamplePage(Math.floor(sampleIndex / SAMPLE_PAGE_SIZE));
    setSelectedPointId(point.id);
    setQuery("");
  }

  function handleModelChange(nextModelId: string) {
    const next = MODEL_PRESETS.find((preset) => preset.id === nextModelId) ?? MODEL_PRESETS[0];
    setModelId(next.id);
    setOutputMode(next.recommendedOutput);
    if (next.task === "image-feature-extraction") {
      setComposerText("");
    }
    const unsupportedCount = files.filter((file) => !isFileCompatibleWithModel(file, next)).length;
    if (unsupportedCount > 0) {
      setFileMessage(`${unsupportedCount} selected ${unsupportedCount === 1 ? "file is" : "files are"} disabled for ${next.label}.`);
    } else {
      setFileMessage("");
    }
  }

  function chooseOutputMode(nextOutputMode: OutputMode) {
    if (model.outputModes.includes(nextOutputMode)) {
      setOutputMode(nextOutputMode);
    }
  }

  function handleFilesSelected(nextFiles: File[]) {
    setMobileInputsOpen(true);
    const compatibleFiles = nextFiles.filter((file) => isFileCompatibleWithModel(file, model));
    const rejectedCount = nextFiles.length - compatibleFiles.length;

    setFiles((current) => {
      const existingIds = new Set(current.map(filePlanItemId));
      const additions = compatibleFiles.filter((file) => !existingIds.has(filePlanItemId(file)));
      return [...current, ...additions];
    });
    if (rejectedCount > 0) {
      setFileMessage(
        `${rejectedCount} ${rejectedCount === 1 ? "file was" : "files were"} not added because ${model.label} cannot embed that type.`,
      );
    } else {
      setFileMessage("");
    }
  }

  function fileDragState(dataTransfer: DataTransfer): DragOverlayState {
    const fileItems = Array.from(dataTransfer.items).filter((item) => item.kind === "file");
    if (fileItems.length === 0) return canAcceptDroppedFiles ? "supported" : "unsupported";
    if (!canAcceptDroppedFiles) return "unsupported";

    const hasUnsupportedFile = fileItems.some((item) => item.type && !isMimeCompatibleWithModel(item.type, model));
    if (hasUnsupportedFile) return "unsupported";
    return "supported";
  }

  function hasFileDrag(dataTransfer: DataTransfer) {
    return Array.from(dataTransfer.types).includes("Files");
  }

  function handleGlobalDragEnter(event: DragEvent<HTMLDivElement>) {
    if (!hasFileDrag(event.dataTransfer)) return;

    event.preventDefault();
    dragDepthRef.current += 1;
    setDragOverlayState(fileDragState(event.dataTransfer));
  }

  function handleGlobalDragOver(event: DragEvent<HTMLDivElement>) {
    if (!hasFileDrag(event.dataTransfer)) return;

    const nextState = fileDragState(event.dataTransfer);
    event.preventDefault();
    event.dataTransfer.dropEffect = nextState === "supported" ? "copy" : "none";
    setDragOverlayState(nextState);
  }

  function handleGlobalDragLeave(event: DragEvent<HTMLDivElement>) {
    if (!hasFileDrag(event.dataTransfer)) return;

    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setDragOverlayState("hidden");
    }
  }

  function handleGlobalDrop(event: DragEvent<HTMLDivElement>) {
    if (!hasFileDrag(event.dataTransfer)) return;

    event.preventDefault();
    dragDepthRef.current = 0;
    setDragOverlayState("hidden");

    if (canAcceptDroppedFiles) {
      handleFilesSelected(Array.from(event.dataTransfer.files));
    } else {
      setFileMessage("File is not supported in token table mode.");
    }
  }

  return (
    <div
      className="appShell"
      data-testid="app-shell"
      onDragEnter={handleGlobalDragEnter}
      onDragOver={handleGlobalDragOver}
      onDragLeave={handleGlobalDragLeave}
      onDrop={handleGlobalDrop}
    >
      {isDragOverlayVisible ? (
        <div
          className={`globalDropOverlay ${dragOverlayState === "unsupported" ? "unsupported" : ""}`}
          role="status"
          aria-live="polite"
          data-testid="global-drop-overlay"
        >
          <div className="globalDropOverlayPanel">
            <strong>{dragOverlayState === "unsupported" ? "File is not supported" : "Drop files to add them"}</strong>
            <span>
              {dragOverlayState === "unsupported" ? supportedFileLabel(model, activeOutputMode) : "Release anywhere in the app."}
            </span>
          </div>
        </div>
      ) : null}
      <aside className="leftPanel" aria-label="Workspace sidebar">
        <header className="brand">
          <img src={(typeof document !== "undefined" && document.querySelector<HTMLMetaElement>('meta[name="embeddingviz-icon"]')?.content) || "/brand/web-seo/android-chrome-192.png"} width="38" height="38" alt="" />
          EmbeddingViz
          <a
            className="githubLink"
            href="https://github.com/tsilva/embeddingviz"
            target="_blank"
            rel="noreferrer"
            aria-label="Open EmbeddingViz on GitHub"
            title="Open EmbeddingViz on GitHub"
          >
            <GitHubMark />
          </a>
        </header>
        <label className="searchBox">
          <Search size={20} />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search points"
            aria-label="Search points"
            disabled={!selectedRun}
          />
        </label>

        {runs.length > 1 && (
          <button
            className="runShortcut"
            type="button"
            onClick={() => {
              historyRef.current?.querySelector<HTMLInputElement>("input:checked")?.focus();
            }}
          >
            {selectedRun?.name} · {runs.length} saved runs <ChevronDown size={15} />
          </button>
        )}
        <div ref={sidebarRef} className={mobileInputsOpen ? "sidebarScroll open" : "sidebarScroll"}>
          {activeOutputMode === "tokens" ? (
            <section className="tokenMode">
              <h2>Token table</h2>
              <p>Plots the tokenizer vocabulary with a WebGL point layer.</p>
            </section>
          ) : (
            <section>
              <div className="inputWidgetHeader">
                <h2>Inputs</h2>
                <button
                  className="mobileInputs"
                  type="button"
                  aria-expanded={mobileInputsOpen}
                  onClick={() => {
                    setMobileInputsOpen(!mobileInputsOpen);
                    setShowPlan(false);
                  }}
                >
                  Inputs <ChevronDown size={16} />
                </button>
                <span className={showInputCount ? undefined : "srOnly"}>
                  {candidateInputCount.toLocaleString()} {candidateInputCount === 1 ? "item" : "items"}
                </span>
                {!isImageModel && lastPage > 0 && (
                  <div className="samplePages" role="group" aria-label="Sample pages">
                    <button type="button" title="Previous samples" disabled={!page} onClick={() => changeSamplePage(page - 1)}>
                      <ChevronLeft size={17} />
                    </button>
                    <span aria-live="polite" className={showInputCount ? "srOnly" : undefined}>
                      <span className="srOnly">Page </span>
                      {page + 1} / {lastPage + 1}
                    </span>
                    <button type="button" title="Next samples" disabled={page === lastPage} onClick={() => changeSamplePage(page + 1)}>
                      <ChevronRight size={17} />
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  aria-label="Input details"
                  title="Input details"
                  aria-expanded={showPlan}
                  onClick={() => {
                    setShowPlan(!showPlan);
                    setMobileInputsOpen(true);
                    if (sidebarRef.current) sidebarRef.current.scrollTop = 0;
                  }}
                >
                  <Ellipsis size={19} />
                </button>
                <button
                  type="button"
                  aria-label="Add input"
                  title="Add input"
                  onClick={() => {
                    setAddingInput(true);
                    if (composerRef.current) composerRef.current.focus();
                  }}
                >
                  <Plus size={21} />
                </button>
              </div>
              {!isImageModel && (showPlan || !samples.length) && (
                <div className="sampleControls">
                  <button type="button" onClick={toggleSamples} disabled={isWorking}>
                    {samples.length ? "Remove samples" : "Restore samples"}
                  </button>
                </div>
              )}
              <div className={showPlan || isPlanning || inputPlanStatus.phase === "error" ? "plan" : "plan collapsed"}>
                <TokenPlanOverview
                  inputPlan={inputPlan}
                  status={inputPlanStatus}
                  maxInputTokens={model.maxInputTokens}
                  isImageModel={isImageModel}
                  isClipTextModel={isClipTextModel}
                />
              </div>
              <div className={`unifiedInputList ${showPlan ? "withPlan" : ""}`} aria-label="Added inputs">
                {!candidateInputCount && <p className="emptyInputList">Add at least two inputs to run a projection.</p>}
                {!isImageModel &&
                  visibleSnippets.map((snippet) => {
                    const sample = sampleLabel(snippet.id);
                    const Icon = sample?.icon ?? Type;
                    const selected = selectedPoint?.inputId === snippet.id;
                    return (
                      <div
                        ref={selected ? selectedRowRef : null}
                        className={`unifiedInputRow ${selected ? "selected" : ""}`}
                        key={snippet.id}
                        data-testid="input-row"
                      >
                        <button
                          className="inputChoice"
                          type="button"
                          aria-pressed={selected}
                          title={snippet.text}
                          onClick={() => activateInput(snippet.id)}
                        >
                          <Icon size={21} />
                          <span className="unifiedInputText">
                            <strong>{sample?.name ?? trimText(snippet.text, 54)}</strong>
                            {(showPlan || previewId === snippet.id) && <span className="inputTextPreview">{snippet.text}</span>}
                            <InputItemMetadata item={inputPlanItemsById.get(snippet.id)} status={inputPlanStatus} />
                          </span>
                        </button>
                        <button
                          className="remove"
                          type="button"
                          title="Remove input"
                          onClick={() => removeSnippet(snippet.id)}
                          data-testid="remove-input"
                        >
                          <X size={15} />
                        </button>
                      </div>
                    );
                  })}
                {files.map((file) => {
                  const itemId = filePlanItemId(file);
                  const fileKind = classifyFile(file);
                  const isImageFile = fileKind === "image";
                  const isUnsupportedFile = !isFileCompatibleWithModel(file, model);
                  const FileIcon = isImageFile ? ImageIcon : FileText;
                  const previewUrl = isImageFile ? imagePreviewUrls[itemId] : undefined;
                  return (
                    <div
                      className={`unifiedInputRow ${selectedPoint?.inputId === itemId ? "selected" : ""} ${previewUrl ? "hasImagePreview" : ""} ${isUnsupportedFile ? "unsupportedInput" : ""}`}
                      key={itemId}
                      ref={selectedPoint?.inputId === itemId ? selectedRowRef : null}
                      aria-disabled={isUnsupportedFile}
                      data-testid="input-row"
                    >
                      <button
                        className="inputChoice"
                        type="button"
                        aria-pressed={selectedPoint?.inputId === itemId}
                        onClick={() => activateInput(itemId)}
                      >
                        <FileIcon size={20} />
                        <span className="unifiedInputText">
                          <strong title={file.name}>{file.name}</strong>
                          {previewId === itemId && <span>{file.name}</span>}
                          <span>
                            {fileKind === "image" ? "Image" : fileKind === "pdf" ? "PDF" : "File"} · {fileDetailLabel(file)}
                          </span>
                          {isUnsupportedFile ? (
                            <span className="inputItemMeta skipped" data-testid="input-item-meta">
                              <span>Unsupported</span>
                              <small>Not embedded by {model.label}</small>
                            </span>
                          ) : (
                            <InputItemMetadata
                              item={inputPlanItemsById.get(itemId)}
                              status={inputPlanStatus}
                              isImageModel={isImageModel}
                            />
                          )}
                        </span>
                      </button>
                      {previewUrl ? (
                        <div className="imageHoverPreview" data-testid="image-hover-preview" aria-hidden="true">
                          <img src={previewUrl} alt="" />
                        </div>
                      ) : null}
                      <button
                        className="remove"
                        type="button"
                        title="Remove input"
                        onClick={() => removeFile(itemId)}
                        data-testid="remove-input"
                      >
                        <X size={15} />
                      </button>
                    </div>
                  );
                })}
              </div>
            </section>
          )}
          {savedRuns.length > 0 && (
            <section ref={historyRef} className="runsList" hidden={runs.length === 1 && !showPlan}>
              <h2>Runs</h2>
              <p>Each projection has its own axes.</p>
              {savedRuns.map((run) => (
                <div className={`runCard ${run.current ? "current" : ""}`} key={run.id}>
                  <span className="swatch" style={{ backgroundColor: run.color }} />
                  <div className="runCardBody">
                    <strong>
                      {run.name} · {run.inputLabel}
                      {run.current ? " (latest)" : ""}
                    </strong>
                    <span>
                      {run.reduction} · {run.count} points · {run.model}
                    </span>
                    <span>{run.output}</span>
                  </div>
                  <label className="checkbox">
                    <span className="srOnly">
                      View {run.name} · {run.model} · {run.output} · {run.reduction}
                    </span>
                    <input type="radio" name="displayed-run" checked={run.visible} onChange={() => toggleRunVisibility(run.id)} />
                  </label>
                </div>
              ))}
            </section>
          )}
        </div>

        <footer className="controls">
          {fileMessage && (
            <p className="inputMessage" role="status">
              {fileMessage}
            </p>
          )}
          {activeOutputMode !== "tokens" && showComposer && (
            <div className="composer">
              <textarea
                ref={composerRef}
                autoFocus={addingInput}
                rows={1}
                value={composerText}
                onChange={(event) => setComposerText(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Escape" && !composerText) setAddingInput(false);
                  if (event.key === "Enter" && !event.altKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    addComposerText();
                  }
                }}
                placeholder={isImageModel ? "Drag image files here. This model embeds images only." : "Add text or drop files"}
                readOnly={isImageModel}
                title="Enter to add, Alt+Enter for a new line"
                aria-label="Input text or dropped files"
                data-testid="input-composer"
              />
              <label className="attach" title="Choose files">
                <Paperclip size={18} />
                <input
                  type="file"
                  multiple
                  aria-label="Choose files"
                  onChange={(event) => {
                    handleFilesSelected(Array.from(event.target.files ?? []));
                    event.target.value = "";
                  }}
                />
              </label>
              {addingInput && !composerText && samples.length > 0 && model === MODEL_PRESETS[0] && (
                <button type="button" aria-label="Close input" onClick={() => setAddingInput(false)}>
                  <X size={16} />
                </button>
              )}
              {draftSnippetText && (
                <button type="button" title="Add text" onClick={addComposerText}>
                  <Plus size={19} />
                </button>
              )}
            </div>
          )}
          {(showPlan || isClipTextModel || model.outputModes.length > 1) && <p className="compatLine">{model.summary}</p>}
          <div className="output" hidden={model.outputModes.length === 1 && !showPlan}>
            <div className="selectShell">
              <select
                id="output"
                aria-label="Output"
                disabled={isWorking}
                value={activeOutputMode}
                onChange={(event) => chooseOutputMode(event.target.value as OutputMode)}
              >
                {model.outputModes.map((mode) => (
                  <option key={mode} value={mode}>
                    {outputLabel(mode, model.task)}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </div>
          </div>
          <div className="modelRow">
            <div className="selectShell">
              <select
                id="model"
                aria-label="Model"
                title={model.id}
                disabled={isWorking}
                value={modelId}
                onChange={(event) => handleModelChange(event.target.value)}
              >
                {MODEL_PRESETS.map((preset) => (
                  <option key={preset.id} value={preset.id}>
                    {preset === MODEL_PRESETS[0] ? "MiniLM-L3-v2" : preset.label}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </div>
            <button className="runButton" type="button" onClick={handleRun} disabled={!canRun} data-testid="run-projection">
              {isWorking ? <Loader2 size={17} className="spin" /> : <Play size={17} />}
              Run
            </button>
          </div>
        </footer>
      </aside>

      <div className="workspace">
        {(isWorking || status.phase === "error" || status.message.includes("needs at least")) && (
          <div className={`runStatus ${status.phase}`} role={status.phase === "error" ? "alert" : "status"}>
            {status.message}
            {status.phase === "error" && runs.length > 0 ? " Previous result is still available in the inspector." : ""}
            {!isWorking && (
              <button type="button" onClick={() => setStatus({ phase: "idle", message: "Ready", progress: 0 })}>
                Dismiss
              </button>
            )}
            {status.phase === "projecting" && (
              <button type="button" onClick={() => projectionController.current?.abort()}>
                Cancel projection
              </button>
            )}
          </div>
        )}
        <div
          className={`progressTrack ${isWorking ? "active" : ""}`}
          role="progressbar"
          aria-label="Embedding run progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(status.progress * 100)}
        >
          <span style={{ width: `${Math.round(status.progress * 100)}%` }} />
        </div>
        <ScatterPlot
          key={selectedRun?.id ?? "empty"}
          runs={runs}
          selectedPointId={selectedPoint?.id ?? null}
          query={query}
          is3d={is3d}
          autoRotate={autoRotate}
          onAutoRotateChange={setAutoRotate}
          reduction={reduction}
          isWorking={isWorking}
          inputCount={candidateInputCount}
          tokenMode={activeOutputMode === "tokens"}
          neighborhoodPointIds={neighborhoodPointIds}
          onPointSelect={selectPoint}
          instantProjection={instantProjection}
          onReductionChange={chooseReduction}
          onToggle3d={setIs3d}
        />

        <aside className={`rightPanel ${expanded ? "expanded" : ""}`} aria-label="Inspector">
          {selectedPoint && selectedRun ? (
            <>
              <div className="selection">
                <div className="pointTitle">
                  <span className="swatch" style={{ backgroundColor: selectedSample?.color ?? selectedRun.color }} />
                  <h2 title={selectedPoint.label} data-testid="selected-point-label">
                    {selectedSample?.name ?? selectedPoint.label}
                  </h2>
                </div>
                {(expanded || selectedRun.id !== sampleRun.id || model.label !== selectedRun.model) && (
                  <span className="runInfo" title={selectedRun.output}>
                    {runs.length > 1 && `${selectedRun.name} · `}
                    {selectedRun.model} · {selectedRun.count} points
                  </span>
                )}
                {expanded && (
                  <div className="pointDetails">
                    <p className="selectedSummary">
                      {selectedPoint.kind === "token"
                        ? `Raw token ${selectedPoint.rawToken ?? selectedPoint.snippet}${selectedPoint.tokenId === undefined ? "" : ` · id ${selectedPoint.tokenId}`}`
                        : selectedPoint.snippet}
                    </p>
                    <div className="selectedMetaStrip">
                      <span>{selectedPoint.source}</span>
                      <span>{selectedPoint.output}</span>
                      <span>{selectedPoint.vector?.length ?? selectedPoint.preview?.dimensions} dims</span>
                    </div>

                    {selectedPoint.kind !== "token" && selectedPoint.chunkIndex ? (
                      <p>
                        Chunk {selectedPoint.chunkIndex} of {selectedPoint.chunkCount ?? 1}
                        {selectedPoint.tokenStart && selectedPoint.tokenEnd
                          ? ` · tokens ${selectedPoint.tokenStart.toLocaleString()}-${selectedPoint.tokenEnd.toLocaleString()}`
                          : ""}
                        {selectedPoint.tokenCount ? ` · ${selectedPoint.tokenCount.toLocaleString()} tokens` : ""}
                      </p>
                    ) : null}
                    <p>
                      {selectedPoint.kind === "token"
                        ? "Tokenizer item"
                        : selectedPoint.kind === "image"
                          ? "Image embedding"
                          : "Text embedding"}
                    </p>
                  </div>
                )}
              </div>
              <div className="nearestPanel">
                <div className="nearestHeader">
                  <h3 title="Cosine similarity across compatible saved runs">Nearest points</h3>
                  {(expanded || showNeighborhood) && (
                    <label className="neighborhoodToggle">
                      <input
                        type="checkbox"
                        checked={showNeighborhood}
                        onChange={(event) => setShowNeighborhood(event.target.checked)}
                      />
                      Show neighborhood
                    </label>
                  )}
                </div>
                {expanded && <p>{runs.length > 1 ? "Cosine similarity across compatible runs" : "Cosine similarity"}</p>}
                <div className="nearestGroups" key={selectedPoint.id}>
                  {!nearestNeighbors.length && <p>No comparable points in saved runs.</p>}
                  {nearestNeighbors.map(({ point, run, similarity }) => (
                    <button
                      className="nearestRow"
                      type="button"
                      key={point.id}
                      onClick={() => selectPoint(point)}
                      title={point.label + " · " + point.source + " · " + run.name}
                      data-testid="nearest-row"
                    >
                      <span>
                        <strong>{sampleLabel(point.inputId)?.name ?? point.label}</strong>
                        {expanded && (
                          <small>
                            {point.source} · {run.name} · {run.reduction} · {run.current ? "Current" : "Previous"}
                          </small>
                        )}
                      </span>
                      {!expanded && runs.length > 1 && (
                        <small className="neighborRun">
                          {run.name} · {run.reduction}
                        </small>
                      )}
                      <code>{similarity.toFixed(4)}</code>
                    </button>
                  ))}
                </div>
              </div>
              <button
                type="button"
                className="expand"
                aria-expanded={expanded}
                onClick={() => setExpanded(!expanded)}
                title={expanded ? "Collapse details" : "Show details"}
              >
                {expanded ? <ChevronDown size={20} /> : <ChevronUp size={20} />}
              </button>
            </>
          ) : null}
        </aside>
      </div>
    </div>
  );
}

function GitHubMark() {
  return (
    <svg className="githubMark" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <path
        fill="currentColor"
        d="M12 2C6.48 2 2 6.58 2 12.23c0 4.52 2.87 8.35 6.84 9.71.5.09.68-.22.68-.49 0-.24-.01-.88-.01-1.73-2.78.62-3.37-1.37-3.37-1.37-.45-1.18-1.11-1.49-1.11-1.49-.91-.64.07-.63.07-.63 1 .07 1.53 1.05 1.53 1.05.89 1.56 2.34 1.11 2.91.85.09-.66.35-1.11.63-1.37-2.22-.26-4.56-1.14-4.56-5.06 0-1.12.39-2.03 1.03-2.75-.1-.26-.45-1.3.1-2.71 0 0 .84-.28 2.75 1.05A9.36 9.36 0 0 1 12 6.95c.85 0 1.7.12 2.5.35 1.91-1.33 2.75-1.05 2.75-1.05.55 1.41.2 2.45.1 2.71.64.72 1.03 1.63 1.03 2.75 0 3.93-2.34 4.8-4.57 5.05.36.32.68.94.68 1.9 0 1.37-.01 2.48-.01 2.82 0 .27.18.59.69.49A10.04 10.04 0 0 0 22 12.23C22 6.58 17.52 2 12 2Z"
      />
    </svg>
  );
}

function TokenPlanOverview({
  inputPlan,
  status,
  maxInputTokens,
  isImageModel,
  isClipTextModel,
}: {
  inputPlan: EmbeddingInputPlan | null;
  status: PipelineStatus;
  maxInputTokens: number;
  isImageModel: boolean;
  isClipTextModel: boolean;
}) {
  if (isImageModel) {
    return (
      <div className="unifiedTokenPlan" data-testid="token-plan-overview">
        <div className="tokenPlanTitle">
          <span>Input plan</span>
          <small>Vision run</small>
        </div>
        <div className="tokenPlanStats">
          <span>No token chunks</span>
          <span>Embeds images directly</span>
        </div>
      </div>
    );
  }

  if (isClipTextModel && !inputPlan && status.phase === "idle") {
    return (
      <div className="unifiedTokenPlan" data-testid="token-plan-overview">
        <div className="tokenPlanTitle">
          <span>Text/image plan</span>
          <small>Chunks appear after Run</small>
        </div>
        <div className="tokenPlanStats">
          <span>{maxInputTokens.toLocaleString()} token model max</span>
          <span>Images route direct</span>
        </div>
      </div>
    );
  }

  if (!inputPlan && status.phase === "idle") {
    return (
      <div className="unifiedTokenPlan" data-testid="token-plan-overview">
        <div className="tokenPlanTitle">
          <span>Token plan</span>
          <small>Chunks appear after Run</small>
        </div>
        <div className="tokenPlanStats">
          <span>{maxInputTokens.toLocaleString()} token model max</span>
          <span>Prepared before projection</span>
        </div>
      </div>
    );
  }

  if (status.phase === "loading") {
    return (
      <div className="unifiedTokenPlan" data-testid="token-plan-overview">
        <div className="tokenPlanTitle">
          <span>Token plan</span>
          <small>Counting...</small>
        </div>
        <div className="inputPlanProgress">
          <span style={{ width: `${Math.round(status.progress * 100)}%` }} />
        </div>
      </div>
    );
  }

  if (status.phase === "error") {
    return (
      <div className="unifiedTokenPlan warning" data-testid="token-plan-overview">
        <div className="tokenPlanTitle">
          <span>Token plan</span>
          <small>Error</small>
        </div>
        <p>{status.message}</p>
      </div>
    );
  }

  if (!inputPlan) {
    return null;
  }

  return (
    <div className="unifiedTokenPlan" data-testid="token-plan-overview">
      <div className="tokenPlanTitle">
        <span>Token plan</span>
        <small>{inputPlan.totalChunks.toLocaleString()} plot points</small>
      </div>
      <div className="inputPlanStats">
        <span>{inputPlan.totalTokens.toLocaleString()} tokens</span>
        <span>{inputPlan.totalChunks.toLocaleString()} chunks</span>
        <span>
          {inputPlan.chunkSize.toLocaleString()} usable / {maxInputTokens.toLocaleString()} max
        </span>
        <span>{inputPlan.overlapTokens.toLocaleString()} token overlap</span>
      </div>
    </div>
  );
}

function InputItemMetadata({
  item,
  status,
  isImageModel = false,
}: {
  item?: InputPlanItem;
  status: PipelineStatus;
  isImageModel?: boolean;
}) {
  if (isImageModel) {
    return null;
  }

  if (item) {
    return (
      <span className={`inputItemMeta ${item.status}`} title={item.message} data-testid="input-item-meta">
        <span>{item.tokenCount.toLocaleString()} tokens</span>
        <span>
          {item.chunkCount.toLocaleString()} {item.chunkCount === 1 ? "chunk" : "chunks"}
        </span>
        {item.status !== "ready" && <small>{item.message}</small>}
      </span>
    );
  }

  if (status.phase === "loading") {
    return (
      <span className="inputItemMeta pending" data-testid="input-item-meta">
        <span>Counting...</span>
        <small>tokenizing input</small>
      </span>
    );
  }

  if (status.phase === "error") {
    return (
      <span className="inputItemMeta skipped" data-testid="input-item-meta">
        <span>Plan failed</span>
        <small>{status.message}</small>
      </span>
    );
  }

  return null;
}

function devMockEmbeddingServices(): Partial<EmbeddingServices> {
  if (!import.meta.env.DEV || typeof window === "undefined" || !new URLSearchParams(window.location.search).has("mockEmbeddings")) {
    return {};
  }

  return {
    buildEmbeddingInputPlan: async ({ model, inputType, snippets, files, onStatus }) => {
      const fileInputs = await Promise.all(
        files
          .filter((file) => classifyFile(file) !== "image")
          .map(async (file) => ({
            id: filePlanItemId(file),
            label: file.name,
            text: (await file.text()).trim() || file.name,
            source: file.name,
          })),
      );
      const textInputs = snippets.map((snippet, index) => {
        const label = snippet.text.trim();
        return {
          id: snippet.id,
          label: label || `Snippet ${index + 1}`,
          text: label,
          source: "Typed text",
        };
      });
      const rawInputs = inputType === "files" ? fileInputs : [...textInputs, ...fileInputs];
      const items = rawInputs.map((input) => ({
        id: input.id,
        label: input.label,
        source: input.source,
        tokenCount: input.text ? 3 : 0,
        chunkCount: input.text ? 1 : 0,
        status: input.text ? ("ready" as const) : ("skipped" as const),
        message: input.text ? "Fits in one model call" : "Skipped empty input",
      }));
      const samples = rawInputs
        .filter((input) => input.text)
        .map((input, index) => ({
          id: `mock-input-${index}`,
          inputId: input.id,
          text: input.text,
          label: input.label,
          parentLabel: input.label,
          source: input.source,
          kind: "input" as const,
          tokenCount: 3,
          chunkIndex: 1,
          chunkCount: 1,
          tokenStart: 1,
          tokenEnd: 3,
        }));

      onStatus({ phase: "ready", message: `${samples.length} chunks`, progress: 1 });
      return {
        inputType,
        modelId: model.id,
        chunkSize: model.maxInputTokens,
        overlapTokens: 24,
        items,
        samples,
        totalTokens: samples.length * 3,
        totalChunks: samples.length,
        skippedCount: items.filter((item) => item.status === "skipped").length,
      };
    },
    createEmbeddingRun: async ({ snippets, inputPlan, reduction, onStatus }) => {
      const labels =
        inputPlan?.samples.map((sample) => sample.label) ??
        snippets.filter((snippet) => snippet.text.trim()).map((snippet) => snippet.text.trim());
      onStatus({ phase: "embedding", message: "Mock embeddings", progress: 0.6 });
      onStatus({ phase: "projecting", message: `Running ${reduction}`, progress: 0.85 });
      onStatus({ phase: "ready", message: `Mock ${reduction} complete`, progress: 1 });

      return {
        explained: [0.8, 0.15, 0.05],
        points: labels.map((label, index) => ({
          id: `mock-point-${index}`,
          inputId: inputPlan?.samples[index]?.inputId,
          label,
          parentLabel: label,
          snippet: label,
          source: "Typed text",
          output: "Final embedding",
          vector: [index + 1, index === 1 ? 1 : 0, index === 2 ? 1 : 0],
          x: [-5, 0, 5][index] ?? 0,
          y: [0, 5, -5][index] ?? 0,
          z: 0,
          kind: "input" as const,
          tokenCount: 3,
          chunkIndex: 1,
          chunkCount: 1,
          tokenStart: 1,
          tokenEnd: 3,
        })),
      };
    },
    runColor: () => "#2563eb",
  };
}

function runName(inputType: InputType) {
  if (inputType === "tokens") return "Token table";
  if (inputType === "files") return "Image inputs";
  return "Inputs";
}

function outputLabel(outputMode: OutputMode, task?: (typeof MODEL_PRESETS)[number]["task"]) {
  if (task === "clip-text") return "CLIP embedding";
  if (task === "text-generation") {
    if (outputMode === "final") return "Final LM value state";
    if (outputMode === "tokens") return "Tokenizer subword features";
    const layer = layerFromOutputMode(outputMode);
    return layer === null ? "LM value state" : `Layer ${layer} · LM value state`;
  }
  const layer = layerFromOutputMode(outputMode);
  if (layer !== null) return `Layer ${layer} · hidden state`;
  if (outputMode === "tokens") return "Token table · embeddings";
  return "Final embedding";
}

function supportedFileLabel(model: (typeof MODEL_PRESETS)[number], outputMode: OutputMode) {
  if (outputMode === "tokens") return "Switch Output away from Token table to add files.";
  if (model.task === "image-feature-extraction") return "Supported files: images.";
  if (model.supportsImages) return "Supported files: text, PDF, and images.";
  return "Supported files: text and PDF.";
}

function layerFromOutputMode(outputMode: OutputMode) {
  const match = outputMode.match(/^hidden-(\d+)$/);
  return match ? Number(match[1]) : null;
}

function classifyFileMime(mimeType: string): "text" | "image" | "pdf" | "unsupported" {
  if (mimeType === "application/pdf") return "pdf";
  if (mimeType.startsWith("image/")) return "image";
  if (mimeType.startsWith("text/")) return "text";
  if (["application/json", "application/csv", "application/xml", "application/x-ndjson"].includes(mimeType)) return "text";
  return "unsupported";
}

function classifyFile(file: File) {
  const mimeKind = classifyFileMime(file.type);
  if (mimeKind !== "unsupported") return mimeKind;
  if (/\.pdf$/i.test(file.name)) return "pdf";
  if (/\.(txt|md|csv|json|jsonl|ndjson|xml)$/i.test(file.name)) return "text";
  return "unsupported";
}

function isMimeCompatibleWithModel(mimeType: string, model: (typeof MODEL_PRESETS)[number]) {
  const kind = classifyFileMime(mimeType);
  if (kind === "image") return model.supportsImages;
  if (kind === "text" || kind === "pdf") return model.task !== "image-feature-extraction";
  return false;
}

function isFileCompatibleWithModel(file: File, model: (typeof MODEL_PRESETS)[number]) {
  const kind = classifyFile(file);
  if (kind === "image") return model.supportsImages;
  if (kind === "text" || kind === "pdf") return model.task !== "image-feature-extraction";
  return false;
}

function fileDetailLabel(file: File) {
  const type = file.type || "unknown type";
  return `${type} · ${formatBytes(file.size)}`;
}

function trimText(value: string, maxLength: number) {
  const normalized = value.replace(/\s+/g, " ").trim();
  return normalized.length > maxLength ? `${normalized.slice(0, maxLength - 1)}…` : normalized;
}

function formatBytes(bytes: number) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024).toLocaleString()} KB`;
  return `${bytes.toLocaleString()} B`;
}

export default App;
