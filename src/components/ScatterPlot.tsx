import { useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Plus, Minus, Pause, Play, RotateCcw, ChartScatter } from "lucide-react";
import { sampleLabel } from "./sampleLabels";
import type { EmbeddingPoint, ReductionMethod, RunRecord } from "../types";
import { INITIAL_CAMERA, rotatePoint, type CameraAngles } from "../lib/camera";

interface ScatterPlotProps {
  runs: RunRecord[];
  selectedPointId: string | null;
  query: string;
  is3d: boolean;
  autoRotate: boolean;
  onAutoRotateChange: (enabled: boolean) => void;
  reduction: ReductionMethod;
  instantProjection: boolean;
  isWorking: boolean;
  neighborhoodPointIds: Set<string> | null;
  inputCount: number;
  tokenMode: boolean;
  onPointSelect: (point: EmbeddingPoint) => void;
  onReductionChange: (reduction: ReductionMethod) => void;
  onToggle3d: (enabled: boolean) => void;
}

interface PlotPoint {
  point: EmbeddingPoint;
  color: string;
}

interface ProjectedPoint {
  point: EmbeddingPoint;
  color: string;
  cx: number;
  cy: number;
  depth: number;
}

type ProjectionOrigins = Map<string, { x: number; y: number; depth: number }>;

interface ViewState {
  scale: number;
  offsetX: number;
  offsetY: number;
}

const WIDTH = 860;
const HEIGHT = 640;
const PADDING = 58;
const AXIS_LIMIT = 6;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const PICK_RADIUS = 12;
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 12;
const ZOOM_STEP = 1.35;
const PROJECTION_DURATION_MS = 480;
const ROTATION_PERIOD_MS = 60_000;
const ROTATION_IDLE_MS = 1500;
const REDUCED_MOTION = "(prefers-reduced-motion: reduce)";
const INITIAL_VIEW: ViewState = { scale: 1, offsetX: 0, offsetY: 0 };
const PLOT_LABEL_MAX_CHARS = 32;
const PLOT_LABEL_EDGE_GUTTER = 14;
const SEARCH_LABEL_LIMIT = 8;
const REDUCTION_METHODS: ReductionMethod[] = ["PCA", "UMAP", "t-SNE"];
const webGlPrograms = new WeakMap<WebGLRenderingContext, NonNullable<ReturnType<typeof createProgram>>>();

function useReducedMotion() {
  const [reducedMotion, setReducedMotion] = useState(false);
  useEffect(() => {
    const preference = window.matchMedia?.(REDUCED_MOTION);
    if (!preference) return;
    const update = () => setReducedMotion(preference.matches);
    update();
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, []);
  return reducedMotion;
}

export function ScatterPlot({
  runs,
  selectedPointId,
  query,
  is3d: requested3d,
  autoRotate,
  onAutoRotateChange,
  reduction,
  instantProjection,
  isWorking,
  neighborhoodPointIds,
  inputCount,
  tokenMode,
  onPointSelect,
  onReductionChange,
  onToggle3d,
}: ScatterPlotProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hasDrawnPoints = useRef(false);
  const dragRef = useRef<{ startX: number; startY: number; startView: ViewState; startCamera: CameraAngles; moved: boolean } | null>(
    null,
  );
  const suppressClick = useRef(false);
  const [view, setView] = useState<ViewState>(INITIAL_VIEW);
  const [camera, setCamera] = useState<CameraAngles>(INITIAL_CAMERA);
  const reducedMotion = useReducedMotion();
  const [interacting, setInteracting] = useState(false);
  const resumeTimer = useRef<number | undefined>(undefined);
  const [hoveredPointId, setHoveredPointId] = useState<string | null>(null);
  const [motion, setMotion] = useState<{ origins: ProjectionOrigins; progress: number } | null>(null);
  const origins = motion?.origins;

  useEffect(() => {
    if (!origins) return;
    const start = performance.now();
    const advance = (now: number) => {
      const t = clamp((now - start) / PROJECTION_DURATION_MS, 0, 1);
      // Accelerate gently, then spend more of the transition settling into place.
      const progress = 1 - (1 - t) ** 3 * (1 + 3 * t);
      setMotion((current) => {
        if (current?.origins !== origins) return current;
        return t === 1 ? null : { origins, progress };
      });
      if (t < 1) frame = requestAnimationFrame(advance);
    };
    let frame = requestAnimationFrame(advance);
    return () => cancelAnimationFrame(frame);
  }, [origins]);

  const points = useMemo<PlotPoint[]>(
    () =>
      runs
        .filter((run) => run.visible)
        .flatMap((run) => run.points.map((point) => ({ point, color: sampleLabel(point.inputId)?.color ?? run.color }))),
    [runs],
  );
  const hasPoints = points.length > 0;
  const displayedRun = runs.find((run) => run.visible);
  const is3d = requested3d && displayedRun?.reduction !== "t-SNE";
  const selected = points.find(({ point }) => point.id === selectedPointId) ?? points[0];
  const filtered = useMemo(() => {
    const normalizedQuery = query.toLowerCase();
    return points.filter(({ point }) => {
      if (neighborhoodPointIds && !neighborhoodPointIds.has(point.id)) return false;
      const target = `${sampleLabel(point.inputId)?.name ?? ""} ${point.label} ${point.snippet} ${point.source}`.toLowerCase();
      return target.includes(normalizedQuery);
    });
  }, [neighborhoodPointIds, points, query]);

  function pauseForInteraction() {
    if (!is3d || !autoRotate || reducedMotion) return;
    setInteracting(true);
    window.clearTimeout(resumeTimer.current);
    resumeTimer.current = window.setTimeout(() => {
      if (!dragRef.current) setInteracting(false);
    }, ROTATION_IDLE_MS);
  }

  // Sidebar selections, searches and neighborhood filters also need time to inspect.
  const pauseForSelection = useEffectEvent(pauseForInteraction);
  useEffect(() => {
    pauseForSelection();
  }, [selectedPointId, query, neighborhoodPointIds]);
  useEffect(() => () => window.clearTimeout(resumeTimer.current), []);

  const rotating =
    is3d && autoRotate && !reducedMotion && !isWorking && !motion && !interacting && !hoveredPointId && filtered.length > 0;
  useEffect(() => {
    if (!rotating) return;
    let frame = 0;
    let last: number;
    const advance = (now: number) => {
      const elapsed = now - last;
      // Limit redraws for slow movement and avoid jumping after a suspended tab.
      if (elapsed >= 1000 / 30 - 1) {
        last = now;
        const delta = (Math.min(elapsed, 100) * 2 * Math.PI) / ROTATION_PERIOD_MS;
        setCamera((current) => ({ ...current, yaw: current.yaw + delta }));
      }
      frame = requestAnimationFrame(advance);
    };
    const updateVisibility = () => {
      cancelAnimationFrame(frame);
      if (document.hidden) return;
      last = performance.now();
      frame = requestAnimationFrame(advance);
    };
    updateVisibility();
    document.addEventListener("visibilitychange", updateVisibility);
    return () => {
      document.removeEventListener("visibilitychange", updateVisibility);
      cancelAnimationFrame(frame);
    };
  }, [rotating]);

  const projected = useMemo(
    () =>
      filtered
        .map(({ point, color }) => {
          const rotated = is3d ? rotatePoint(point.x, point.y, point.z, camera) : { x: point.x, y: point.y, depth: 0 };
          const from = motion?.origins.get(point.id);
          const x = mapX(rotated.x);
          const y = mapY(rotated.y);
          const transformed = applyView(
            from && motion ? from.x + (x - from.x) * motion.progress : x,
            from && motion ? from.y + (y - from.y) * motion.progress : y,
            view,
          );
          return {
            point,
            color,
            cx: transformed.x,
            cy: transformed.y,
            depth: from && motion ? from.depth + (rotated.depth - from.depth) * motion.progress : rotated.depth,
          };
        })
        .sort((a, b) => a.depth - b.depth),
    [camera, filtered, is3d, motion, view],
  );

  const selectedProjected = useMemo(() => {
    if (!selected) return null;
    return projected.find(({ point }) => point.id === selected.point.id) ?? null;
  }, [projected, selected]);
  const hoveredProjected = useMemo(() => {
    if (!hoveredPointId || hoveredPointId === selectedProjected?.point.id) return null;
    return projected.find(({ point }) => point.id === hoveredPointId) ?? null;
  }, [hoveredPointId, projected, selectedProjected?.point.id]);

  const searchLabels = useMemo(() => {
    if (!query) return [];
    return projected
      .filter(({ point }) => point.id !== selectedProjected?.point.id && point.id !== hoveredProjected?.point.id)
      .slice(0, SEARCH_LABEL_LIMIT);
  }, [hoveredProjected?.point.id, projected, query, selectedProjected?.point.id]);
  const axisTicks = useMemo(() => buildAxisTicks(view), [view]);
  const emptyMessage =
    points.length === 0
      ? runs.length > 0
        ? "No visible points. Turn a run back on to show embeddings."
        : isWorking
          ? "Preparing projection…"
          : tokenMode
            ? "Run to explore the tokenizer vocabulary."
            : inputCount < 2
              ? "Add at least two inputs to get started."
              : "Choose Run to plot your inputs."
      : projected.length === 0
        ? query
          ? "No points match the current search."
          : "No points in the selected neighborhood."
        : "";

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    // An unused canvas is already clear. An existing plot still needs an empty redraw.
    if (!canvas || (projected.length === 0 && !hasDrawnPoints.current)) return;
    renderWebGlPoints(canvas, projected, selected?.point.id ?? null, neighborhoodPointIds);
    hasDrawnPoints.current = projected.length > 0;
  }, [neighborhoodPointIds, projected, selected?.point.id]);

  function startPointMotion() {
    if (!projected.length || reducedMotion) {
      setMotion(null);
      return;
    }

    // Snapshot the visible frame so a second switch can redirect moving points.
    // Store positions before pan/zoom, keyed by ID since 3D changes draw order.
    const origins: ProjectionOrigins = new Map();
    for (const { point, cx, cy, depth } of projected) {
      origins.set(point.id, { ...invertView(cx, cy, view), depth });
    }
    setMotion({ origins, progress: 0 });
  }

  function changeProjection(method: ReductionMethod) {
    if (instantProjection && method !== displayedRun?.reduction) startPointMotion();
    onReductionChange(method);
  }

  function changeDimension(next3d: boolean) {
    if (next3d !== is3d) startPointMotion();
    onToggle3d(next3d);
  }

  function handleZoomIn() {
    setView((current) => zoomAt(current, ZOOM_STEP, CENTER_X, CENTER_Y));
  }

  function handleZoomOut() {
    setView((current) => zoomAt(current, 1 / ZOOM_STEP, CENTER_X, CENTER_Y));
  }

  function handleResetView() {
    setView(INITIAL_VIEW);
    setCamera(INITIAL_CAMERA);
  }

  function handleCanvasWheel(event: React.WheelEvent<HTMLCanvasElement>) {
    if (!dragRef.current) return;

    event.preventDefault();
    const { x, y } = canvasPoint(event);
    const factor = event.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP;
    setView((current) => zoomAt(current, factor, x, y));
  }

  function handleCanvasPointerDown(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!event.isPrimary || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);

    suppressClick.current = false;
    const { x, y } = canvasPoint(event);
    dragRef.current = { startX: x, startY: y, startView: view, startCamera: camera, moved: false };
  }

  function handleCanvasPointerMove(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!event.isPrimary) return;
    const { x, y } = canvasPoint(event);
    const drag = dragRef.current;
    if (drag) {
      const dx = x - drag.startX;
      const dy = y - drag.startY;
      if (Math.abs(dx) + Math.abs(dy) > 2) {
        drag.moved = true;
        setHoveredPointId(null);
      }
      if (!drag.moved) return;
      if (is3d) {
        setCamera({
          yaw: drag.startCamera.yaw + dx * 0.01,
          pitch: clamp(drag.startCamera.pitch + dy * 0.01, -Math.PI / 2, Math.PI / 2),
        });
      } else {
        setView({ ...drag.startView, offsetX: drag.startView.offsetX + dx, offsetY: drag.startView.offsetY + dy });
      }
      return;
    }

    setHoveredPointId(nearestPoint(projected, x, y)?.point.id ?? null);
  }

  function handleCanvasPointerUp() {
    if (dragRef.current?.moved) suppressClick.current = true;
    dragRef.current = null;
  }

  function handleCanvasPointerLeave() {
    setHoveredPointId(null);
    handleCanvasPointerUp();
  }

  function handleCanvasClick(event: React.MouseEvent<HTMLCanvasElement>) {
    if (suppressClick.current) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const { x, y } = canvasPoint(event);
    const nearest = nearestPoint(projected, x, y);
    if (nearest) {
      onPointSelect(nearest.point);
    }
  }

  return (
    <main className="plotRegion" aria-label="Embedding projection">
      <div className="plotToolbar">
        <div className="plotTitle">
          <h1>Projection</h1>
          <p className="plotCaption" role="status">
            {displayedRun ? (
              <>
                {displayedRun.reduction !== reduction && displayedRun.reduction + " · "}
                {displayedRun.count.toLocaleString()} points ·{" "}
                {(selected?.point.vector?.length ?? selected?.point.preview?.dimensions)?.toLocaleString()} dimensions
                <span className="srOnly">
                  {" "}
                  · {displayedRun.reduction} · {displayedRun.model} · {displayedRun.output} ·{" "}
                  {is3d ? "3D, drag to rotate" : "2D, drag to pan"}
                </span>
              </>
            ) : tokenMode ? (
              "Token table"
            ) : (
              `${inputCount.toLocaleString()} ${inputCount === 1 ? "input" : "inputs"}`
            )}
          </p>
        </div>
        <div className="plotSwitches">
          <div
            className="segmented projectionMethods"
            role="group"
            aria-label={instantProjection ? "Sample projection" : "Next run reduction"}
          >
            {REDUCTION_METHODS.map((method) => (
              <button
                key={method}
                className={reduction === method ? "active" : ""}
                aria-pressed={reduction === method}
                disabled={isWorking}
                type="button"
                onClick={() => changeProjection(method)}
                title={instantProjection ? `Show ${method}` : `Use ${method} for the next run`}
                data-testid={`reduction-${method}`}
              >
                {method}
              </button>
            ))}
          </div>
          <div className="segmented small" aria-label="Projection dimension">
            <button
              className={!is3d ? "active" : ""}
              aria-pressed={!is3d}
              type="button"
              onClick={() => changeDimension(false)}
              disabled={!hasPoints}
            >
              2D
            </button>
            <button
              className={is3d ? "active" : ""}
              aria-pressed={is3d}
              title={displayedRun?.reduction === "t-SNE" ? "t-SNE produces a 2D projection" : "Rotate a 3D projection"}
              type="button"
              onClick={() => changeDimension(true)}
              disabled={!hasPoints || displayedRun?.reduction === "t-SNE"}
            >
              3D
            </button>
          </div>
        </div>
      </div>
      <div
        className="plotCanvas"
        onPointerDown={pauseForInteraction}
        onPointerMove={pauseForInteraction}
        onPointerUp={pauseForInteraction}
        onPointerCancel={pauseForInteraction}
        onPointerLeave={pauseForInteraction}
        onWheel={pauseForInteraction}
        onClick={pauseForInteraction}
      >
        <canvas
          title={is3d ? "Drag to rotate" : "Drag to pan"}
          ref={canvasRef}
          className={is3d ? "pointCloudCanvas rotate" : "pointCloudCanvas"}
          width={WIDTH}
          height={HEIGHT}
          aria-label={`${is3d ? "3D" : "2D"} embedding point cloud`}
          data-testid="point-cloud-canvas"
          onWheel={handleCanvasWheel}
          onPointerDown={handleCanvasPointerDown}
          onPointerMove={handleCanvasPointerMove}
          onPointerUp={handleCanvasPointerUp}
          onPointerLeave={handleCanvasPointerLeave}
          onPointerCancel={handleCanvasPointerLeave}
          onClick={handleCanvasClick}
        />
        <svg
          className="plotOverlay"
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={`${is3d ? "3D" : "2D"} embedding scatter plot`}
        >
          {!is3d ? (
            <>
              <defs>
                <pattern id="plot-grid" width="64" height="64" patternUnits="userSpaceOnUse" x={view.offsetX} y={view.offsetY}>
                  <Plus x={28} y={28} size={8} strokeWidth={2} />
                </pattern>
              </defs>
              <rect width={WIDTH} height={HEIGHT} fill="url(#plot-grid)" className="plotGrid" />
              {hasPoints && (
                <g className="plotAxes">
                  {axisTicks.x.map(({ value, position }) => (
                    <g key={`x-${value}`}>
                      <line className="gridLine" x1={position} x2={position} y1={PADDING} y2={HEIGHT - PADDING} />
                      <text className="axisTick" x={position} y={HEIGHT - 24} textAnchor="middle" data-testid="x-axis-tick">
                        {formatTick(value)}
                      </text>
                    </g>
                  ))}

                  {axisTicks.y.map(({ value, position }) => (
                    <g key={`y-${value}`}>
                      <line className="gridLine" x1={PADDING} x2={WIDTH - PADDING} y1={position} y2={position} />
                      <text className="axisTick" x={28} y={position + 4} textAnchor="middle" data-testid="y-axis-tick">
                        {formatTick(value)}
                      </text>
                    </g>
                  ))}

                  <line className="axisLine" x1={PADDING} x2={WIDTH - PADDING} y1={HEIGHT - PADDING} y2={HEIGHT - PADDING} />
                  <line className="axisLine" x1={PADDING} x2={PADDING} y1={PADDING} y2={HEIGHT - PADDING} />
                  <text className="axisLabel" x={WIDTH / 2} y={HEIGHT - 6} textAnchor="middle">
                    Axis 1
                  </text>
                  <text className="axisLabel" transform={`translate(14 ${HEIGHT / 2}) rotate(-90)`} textAnchor="middle">
                    Axis 2
                  </text>
                </g>
              )}
            </>
          ) : (
            ["Axis 1", "Axis 2", "Axis 3"].map((label, index) => {
              const axis = [0, 0, 0];
              axis[index] = 5;
              const rotated = rotatePoint(axis[0], axis[1], axis[2], camera);
              const end = applyView(mapX(rotated.x), mapY(rotated.y), view);
              const center = applyView(mapX(0), mapY(0), view);
              return (
                <g key={label}>
                  <line className="axisLine" x1={center.x} y1={center.y} x2={end.x} y2={end.y} />
                  <text className="axisLabel" x={end.x} y={end.y - 10} textAnchor="middle">
                    {label}
                  </text>
                </g>
              );
            })
          )}

          {searchLabels.map((item) => (
            <PlotPointLabel key={item.point.id} projected={item} />
          ))}

          {selectedProjected ? <SelectedPointMarker selected={selectedProjected} /> : null}
          {hoveredProjected ? <HoverPointMarker hovered={hoveredProjected} /> : null}
        </svg>

        {selectedProjected ? <PointTooltip projected={selectedProjected} tone="selected" /> : null}
        {hoveredProjected ? <PointTooltip projected={hoveredProjected} tone="hovered" /> : null}

        {hasPoints && (
          <div className="iconGroup" aria-label="Plot controls">
            {is3d && !reducedMotion && (
              <button
                type="button"
                title={autoRotate ? "Pause rotation" : "Resume rotation"}
                onClick={() => {
                  window.clearTimeout(resumeTimer.current);
                  setInteracting(false);
                  onAutoRotateChange(!autoRotate);
                }}
              >
                {autoRotate ? <Pause size={17} /> : <Play size={17} />}
              </button>
            )}
            <button type="button" title="Zoom in" onClick={handleZoomIn} disabled={!hasPoints}>
              <Plus size={18} />
            </button>
            <button type="button" title="Zoom out" onClick={handleZoomOut} disabled={!hasPoints}>
              <Minus size={18} />
            </button>
            <button type="button" title="Reset view" onClick={handleResetView} disabled={!hasPoints}>
              <RotateCcw size={18} />
            </button>
          </div>
        )}
        {emptyMessage ? (
          <div className="emptyPlot">
            <ChartScatter size={44} strokeWidth={1.4} />
            <span>{emptyMessage}</span>
          </div>
        ) : null}
      </div>
    </main>
  );
}

function PlotPointLabel({ projected }: { projected: ProjectedPoint }) {
  const labelX = clamp(projected.cx + (projected.cx > WIDTH - 170 ? -12 : 12), PLOT_LABEL_EDGE_GUTTER, WIDTH - PLOT_LABEL_EDGE_GUTTER);
  const labelY = clamp(projected.cy - 8, PADDING - 16, HEIGHT - PADDING + 16);
  const labelAnchor = projected.cx > WIDTH - 170 ? "end" : "start";
  const label = truncatePlotLabel(sampleLabel(projected.point.inputId)?.name ?? projected.point.label);
  return (
    <text className="pointLabel searchPointLabel" x={labelX} y={labelY} textAnchor={labelAnchor} data-testid="point-label">
      <title>{projected.point.label}</title>
      {label}
    </text>
  );
}

function SelectedPointMarker({ selected }: { selected: ProjectedPoint }) {
  return (
    <g>
      <circle cx={selected.cx} cy={selected.cy} r="21" fill={selected.color} opacity="0.14" />
      <circle
        className="selectedPointRing"
        cx={selected.cx}
        cy={selected.cy}
        r="8"
        fill={selected.color}
        data-testid="selected-point-marker"
      />
    </g>
  );
}

function HoverPointMarker({ hovered }: { hovered: ProjectedPoint }) {
  return <circle className="hoveredPointRing" cx={hovered.cx} cy={hovered.cy} r="7" fill="none" data-testid="hovered-point-marker" />;
}

function PointTooltip({ projected, tone }: { projected: ProjectedPoint; tone: "selected" | "hovered" }) {
  // Slide the tooltip across its anchor instead of flipping at the center line.
  const anchor = clamp((projected.cx / WIDTH - 0.38) / 0.24, 0, 1);
  const lift = 4 * anchor * (1 - anchor) * (tone === "selected" ? -12 : 12);
  const style = {
    left: `${(projected.cx / WIDTH) * 100}%`,
    translate: `calc(${-100 * anchor}% + ${14 - 28 * anchor}px) ${lift}px`,
    top: `${(projected.cy / HEIGHT) * 100}%`,
  };

  return (
    <div className={`pointTooltip ${tone}`} style={style}>
      <span className="pointTooltipLabel" title={projected.point.label} data-testid={`${tone}-point-tooltip-label`}>
        {sampleLabel(projected.point.inputId)?.name ?? projected.point.label}
      </span>
    </div>
  );
}

// Keep dense projections legible without shrinking the point picking target.
function pointDiameter(count: number) {
  return clamp(120 / Math.sqrt(Math.max(1, count)), 3, 9);
}

function renderWebGlPoints(
  canvas: HTMLCanvasElement,
  points: ProjectedPoint[],
  selectedPointId: string | null,
  neighborhoodPointIds: Set<string> | null,
) {
  const gl = canvas.getContext("webgl", { antialias: true });
  if (!gl) {
    renderCanvasPoints(canvas, points, selectedPointId, neighborhoodPointIds);
    return;
  }

  const program = webGlPrograms.get(gl) ?? createProgram(gl);
  if (!program) {
    renderCanvasPoints(canvas, points, selectedPointId, neighborhoodPointIds);
    return;
  }
  webGlPrograms.set(gl, program);

  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.useProgram(program.program);
  gl.uniform1f(program.diameter, pointDiameter(points.length));

  if (program.vertices.length !== points.length * 6) program.vertices = new Float32Array(points.length * 6);
  const vertices = program.vertices;
  points.forEach(({ point, color, cx, cy }, index) => {
    const rgb = hexToRgb(color);
    const offset = index * 6;
    vertices[offset] = (cx / WIDTH) * 2 - 1;
    vertices[offset + 1] = 1 - (cy / HEIGHT) * 2;
    vertices[offset + 2] = rgb[0];
    vertices[offset + 3] = rgb[1];
    vertices[offset + 4] = rgb[2];
    vertices[offset + 5] = point.id === selectedPointId ? 1 : neighborhoodPointIds?.has(point.id) ? 0.55 : 0;
  });

  gl.bindBuffer(gl.ARRAY_BUFFER, program.buffer);
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STREAM_DRAW);

  const stride = 6 * Float32Array.BYTES_PER_ELEMENT;
  gl.enableVertexAttribArray(program.position);
  gl.vertexAttribPointer(program.position, 2, gl.FLOAT, false, stride, 0);
  gl.enableVertexAttribArray(program.color);
  gl.vertexAttribPointer(program.color, 3, gl.FLOAT, false, stride, 2 * Float32Array.BYTES_PER_ELEMENT);
  gl.enableVertexAttribArray(program.selected);
  gl.vertexAttribPointer(program.selected, 1, gl.FLOAT, false, stride, 5 * Float32Array.BYTES_PER_ELEMENT);

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.drawArrays(gl.POINTS, 0, points.length);
}

function createProgram(gl: WebGLRenderingContext) {
  const vertexShader = compileShader(
    gl,
    gl.VERTEX_SHADER,
    `
      attribute vec2 a_position;
      attribute vec3 a_color;
      attribute float a_focus;
      uniform float u_diameter;
      varying vec3 v_color;
      varying float v_focus;

      void main() {
        v_color = a_color;
        v_focus = a_focus;
        gl_Position = vec4(a_position, 0.0, 1.0);
        gl_PointSize = mix(u_diameter, 18.0, v_focus);
      }
    `,
  );
  const fragmentShader = compileShader(
    gl,
    gl.FRAGMENT_SHADER,
    `
      precision mediump float;
      varying vec3 v_color;
      varying float v_focus;

      void main() {
        vec2 delta = gl_PointCoord - vec2(0.5);
        float dist = length(delta);
        if (dist > 0.5) discard;
        float alpha = smoothstep(0.5, 0.38, dist);
        float edge = smoothstep(0.37, 0.48, dist);
        vec3 fill = mix(v_color, vec3(0.04, 0.07, 0.13), v_focus * 0.18);
        vec3 rim = mix(vec3(1.0), vec3(0.06, 0.09, 0.16), 0.42 + v_focus * 0.28);
        vec3 color = mix(fill, rim, edge);
        gl_FragColor = vec4(color, alpha * 0.96);
      }
    `,
  );

  if (!vertexShader || !fragmentShader) {
    if (vertexShader) gl.deleteShader(vertexShader);
    if (fragmentShader) gl.deleteShader(fragmentShader);
    return null;
  }

  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vertexShader);
    gl.deleteShader(fragmentShader);
    return null;
  }
  gl.attachShader(program, vertexShader);
  gl.attachShader(program, fragmentShader);
  gl.linkProgram(program);
  gl.deleteShader(vertexShader);
  gl.deleteShader(fragmentShader);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }

  const buffer = gl.createBuffer();
  if (!buffer) {
    gl.deleteProgram(program);
    return null;
  }

  return {
    program,
    buffer,
    vertices: new Float32Array(0),
    position: gl.getAttribLocation(program, "a_position"),
    color: gl.getAttribLocation(program, "a_color"),
    diameter: gl.getUniformLocation(program, "u_diameter"),
    selected: gl.getAttribLocation(program, "a_focus"),
  };
}

function compileShader(gl: WebGLRenderingContext, type: number, source: string) {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (gl.getShaderParameter(shader, gl.COMPILE_STATUS)) return shader;
  gl.deleteShader(shader);
  return null;
}

function renderCanvasPoints(
  canvas: HTMLCanvasElement,
  points: ProjectedPoint[],
  selectedPointId: string | null,
  neighborhoodPointIds: Set<string> | null,
) {
  const context = canvas.getContext("2d");
  if (!context) return;

  context.clearRect(0, 0, canvas.width, canvas.height);
  const radius = pointDiameter(points.length) / 2;
  for (const { point, color, cx, cy } of points) {
    const selected = point.id === selectedPointId;
    const neighbor = !selected && neighborhoodPointIds?.has(point.id);
    context.beginPath();
    context.arc(cx, cy, selected ? 9 : neighbor ? 6.5 : radius, 0, Math.PI * 2);
    context.fillStyle = selected ? "#0f172a" : color;
    context.globalAlpha = selected || neighbor ? 1 : 0.94;
    context.fill();
    context.lineWidth = Math.min(1.2, radius / 4);
    context.strokeStyle = "#ffffff";
    context.stroke();
  }
  context.globalAlpha = 1;
}

function nearestPoint(points: ProjectedPoint[], x: number, y: number) {
  let nearest: ProjectedPoint | null = null;
  let nearestDistance = PICK_RADIUS * PICK_RADIUS;
  for (const point of points) {
    const dx = point.cx - x;
    const dy = point.cy - y;
    const distance = dx * dx + dy * dy;
    if (distance <= nearestDistance) {
      nearest = point;
      nearestDistance = distance;
    }
  }
  return nearest;
}

function truncatePlotLabel(label: string) {
  const normalized = label.replace(/\s+/g, " ").trim();
  return normalized.length > PLOT_LABEL_MAX_CHARS ? `${normalized.slice(0, PLOT_LABEL_MAX_CHARS - 3)}...` : normalized;
}

function hexToRgb(hex: string) {
  const value = Number.parseInt(hex.slice(1), 16);
  return [((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255] as const;
}

function canvasPoint(event: React.MouseEvent<HTMLCanvasElement> | React.WheelEvent<HTMLCanvasElement>) {
  const rect = event.currentTarget.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * WIDTH,
    y: ((event.clientY - rect.top) / rect.height) * HEIGHT,
  };
}

function applyView(x: number, y: number, view: ViewState) {
  return {
    x: CENTER_X + (x - CENTER_X) * view.scale + view.offsetX,
    y: CENTER_Y + (y - CENTER_Y) * view.scale + view.offsetY,
  };
}

function invertView(x: number, y: number, view: ViewState) {
  return {
    x: CENTER_X + (x - CENTER_X - view.offsetX) / view.scale,
    y: CENTER_Y + (y - CENTER_Y - view.offsetY) / view.scale,
  };
}

function zoomAt(view: ViewState, factor: number, anchorX: number, anchorY: number) {
  const nextScale = clamp(view.scale * factor, MIN_ZOOM, MAX_ZOOM);
  const scaleRatio = nextScale / view.scale;
  return {
    scale: nextScale,
    offsetX: anchorX - CENTER_X - (anchorX - CENTER_X - view.offsetX) * scaleRatio,
    offsetY: anchorY - CENTER_Y - (anchorY - CENTER_Y - view.offsetY) * scaleRatio,
  };
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function mapX(value: number) {
  return PADDING + ((value + AXIS_LIMIT) / (AXIS_LIMIT * 2)) * (WIDTH - PADDING * 2);
}

function mapY(value: number) {
  return PADDING + ((AXIS_LIMIT - value) / (AXIS_LIMIT * 2)) * (HEIGHT - PADDING * 2);
}

function unmapX(position: number) {
  return ((position - PADDING) / (WIDTH - PADDING * 2)) * (AXIS_LIMIT * 2) - AXIS_LIMIT;
}

function unmapY(position: number) {
  return AXIS_LIMIT - ((position - PADDING) / (HEIGHT - PADDING * 2)) * (AXIS_LIMIT * 2);
}

function buildAxisTicks(view: ViewState) {
  const left = unmapX(invertView(PADDING, CENTER_Y, view).x);
  const right = unmapX(invertView(WIDTH - PADDING, CENTER_Y, view).x);
  const bottom = unmapY(invertView(CENTER_X, HEIGHT - PADDING, view).y);
  const top = unmapY(invertView(CENTER_X, PADDING, view).y);

  return {
    x: visibleTicks(left, right).map((value) => ({ value, position: applyView(mapX(value), CENTER_Y, view).x })),
    y: visibleTicks(bottom, top).map((value) => ({ value, position: applyView(CENTER_X, mapY(value), view).y })),
  };
}

function visibleTicks(start: number, end: number) {
  const min = Math.min(start, end);
  const max = Math.max(start, end);
  const step = niceTickStep((max - min) / 6);
  const first = Math.ceil(min / step) * step;
  const ticks: number[] = [];

  for (let value = first; value <= max + step * 0.5; value += step) {
    ticks.push(roundTick(value));
  }

  return ticks;
}

function niceTickStep(rawStep: number) {
  if (!Number.isFinite(rawStep) || rawStep <= 0) return 1;
  const exponent = Math.floor(Math.log10(rawStep));
  const magnitude = 10 ** exponent;
  const normalized = rawStep / magnitude;
  const nice = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  return nice * magnitude;
}

function roundTick(value: number) {
  return Math.abs(value) < 1e-9 ? 0 : Number(value.toPrecision(12));
}

function formatTick(value: number) {
  if (Number.isInteger(value)) return String(value);
  return value.toFixed(Math.abs(value) >= 1 ? 1 : 2).replace(/\.?0+$/, "");
}
