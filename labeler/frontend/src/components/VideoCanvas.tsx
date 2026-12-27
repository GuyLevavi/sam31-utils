import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { getFrameAnnotations, saveBBoxAnnotation, savePolygonAnnotation } from "../api/annotation";
import { useAnnotationStore } from "../store/annotationStore";
import { addClick, clickPoint, useClickStore } from "../store/clickStore";
import { useProjectStore } from "../store/projectStore";
import { inRanges, useTrackStore } from "../store/trackStore";
import { objectsAt } from "../utils/hit";
import { displayBoxToImageBox, displayToImageCoord } from "../utils/coordinate";
import { rgb } from "../utils/color";
import { normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import MaskLayer from "./MaskLayer";

const MANUAL_CLOSE_RADIUS = 12;
const CLICK_SLOP = 4;  // screen pixels the mouse may move between press and release of a click
const PICK_REACH = 6;  // a wheel press this many screen pixels beside a small object still selects it
type BoxDragHandle = "move" | "top-left" | "top-right" | "bottom-left" | "bottom-right";
interface BoxDragState {
  handle: BoxDragHandle;
  pointerId: number;
  startClientX: number;
  startClientY: number;
  startBox: [number, number, number, number];
}

export default function VideoCanvas() {
  const shellRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [draftStart, setDraftStart] = useState<{ x: number; y: number }>();
  const [pan, setPan] = useState<{ pointerId: number; x: number; y: number; press?: { x: number; y: number } }>();  // press: where the wheel went down, until it moves
  const [boxDrag, setBoxDrag] = useState<BoxDragState>();
  const [manualPolygon, setManualPolygon] = useState<Array<[number, number]>>([]);
  const zoomAnchor = useRef<{ x: number; y: number; clientX: number; clientY: number }>();
  const { project, objects, selectedObjectId, setObjects, setSelectedObjectId } = useProjectStore();
  const { frameIndex, sessionObjectIds, tool, box, zoom, fit, sessionId, setBox, setZoom, setFit } = useAnnotationStore();
  const pointSets = useClickStore((state) => state.points);
  const waiting = useClickStore((state) => state.busy);
  const selectedObject = objects.find((object) => object.objectId === selectedObjectId);
  const promptColor = selectedObject ? rgb(selectedObject.color) : undefined;
  const pointing = tool === "point" || tool === "negative";

  const imageUrl = useMemo(() => {
    if (!project || project.frameCount === 0) return "";
    const params = project.activeVideoId ? `?video_id=${project.activeVideoId}` : "";
    return `api/projects/${project.projectId}/frames/${frameIndex}${params}`;
  }, [project, frameIndex]);

  // Fit the frame to the space there is, until the user zooms.
  useLayoutEffect(() => {
    const shell = shellRef.current;
    if (!shell || !project?.width || !project.height || !fit) return;
    const update = () => {
      const next = Math.min(shell.clientWidth / project.width, shell.clientHeight / project.height);
      if (next > 0) setZoom(next, true);
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(shell);
    return () => observer.disconnect();
  }, [fit, project?.projectId, project?.activeVideoId, project?.width, project?.height]);

  // Keep the image point under the cursor where it is while zooming.
  useLayoutEffect(() => {
    const anchor = zoomAnchor.current;
    const rect = containerRef.current?.getBoundingClientRect();
    zoomAnchor.current = undefined;
    if (!anchor || !rect || !shellRef.current) return;
    shellRef.current.scrollLeft += rect.left + anchor.x * rect.width - anchor.clientX;
    shellRef.current.scrollTop += rect.top + anchor.y * rect.height - anchor.clientY;
  }, [zoom]);

  // Wheel: next/previous object. Shift+wheel: frames. Ctrl or Alt+wheel: zoom at the cursor.
  useEffect(() => {
    const shell = shellRef.current;
    if (!shell) return;
    let travelled = 0;
    let last = 0;
    function onWheel(event: WheelEvent) {
      event.preventDefault();
      const state = useAnnotationStore.getState();
      const delta = (event.deltaY || event.deltaX) * (event.deltaMode === 1 ? 33 : 1);
      if (event.ctrlKey || event.altKey || event.metaKey) {
        const rect = containerRef.current?.getBoundingClientRect();
        if (rect) zoomAnchor.current = { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height, clientX: event.clientX, clientY: event.clientY };
        state.setZoom(state.zoom * Math.exp(-Math.max(-120, Math.min(120, delta)) / 600));
        return;
      }
      // one step per mouse notch; touchpads send many small deltas
      if (event.timeStamp - last > 250 || Math.sign(delta) !== Math.sign(travelled)) travelled = 0;
      last = event.timeStamp;
      travelled += delta;
      if (Math.abs(travelled) < 50) return;
      const step = Math.sign(travelled);
      travelled = 0;
      if (event.shiftKey) {
        const count = useProjectStore.getState().project?.frameCount ?? 1;
        state.setFrameIndex(Math.max(0, Math.min(count - 1, state.frameIndex + step)));
      } else {
        cycleObject(step);
      }
    }
    shell.addEventListener("wheel", onWheel, { passive: false });
    return () => shell.removeEventListener("wheel", onWheel);
  }, [Boolean(project?.frameCount)]);

  useEffect(() => {
    if (tool !== "manual-polygon") {
      setManualPolygon([]);
    }
  }, [tool]);

  useEffect(() => {
    if (!boxDrag) return;
    const activePointerId = boxDrag.pointerId;
    function onPointerMove(event: globalThis.PointerEvent) {
      moveBox(event);
    }
    function onPointerUp(event: globalThis.PointerEvent) {
      if (event.pointerId === activePointerId) setBoxDrag(undefined);
    }
    window.addEventListener("pointermove", onPointerMove, { capture: true });
    window.addEventListener("pointerup", onPointerUp, { capture: true });
    window.addEventListener("pointercancel", onPointerUp, { capture: true });
    return () => {
      window.removeEventListener("pointermove", onPointerMove, { capture: true });
      window.removeEventListener("pointerup", onPointerUp, { capture: true });
      window.removeEventListener("pointercancel", onPointerUp, { capture: true });
    };
  }, [boxDrag, project?.width, project?.height, zoom]);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (isEditableTarget(event.target)) return;
      if (tool !== "manual-polygon" && tool !== "manual-bbox") return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
        if (tool === "manual-polygon" && manualPolygon.length > 0) {
          event.preventDefault();
          undoManualPolygonPoint();
        }
        return;
      }
      if (event.key === "Escape") {
        event.preventDefault();
        clearManualDraft();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [tool, manualPolygon.length]);

  function localPoint(event: React.PointerEvent) {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0, width: 1, height: 1 };
    return { x: event.clientX - rect.left, y: event.clientY - rect.top, width: rect.width, height: rect.height };
  }

  function clientDeltaToImageDelta(clientDx: number, clientDy: number) {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || !project) return { dx: 0, dy: 0 };
    return {
      dx: (clientDx / rect.width) * project.width,
      dy: (clientDy / rect.height) * project.height
    };
  }

  function moveBox(event: globalThis.PointerEvent) {
    if (!boxDrag || !project) return;
    event.preventDefault();
    event.stopPropagation();
    const { dx, dy } = clientDeltaToImageDelta(event.clientX - boxDrag.startClientX, event.clientY - boxDrag.startClientY);
    setBox(nextBoxFromDrag(boxDrag.startBox, boxDrag.handle, dx, dy, project.width, project.height));
  }

  function pointerDown(event: React.PointerEvent) {
    if (!project) return;
    if (event.button === 1 || (event.altKey && event.button === 0)) {
      event.preventDefault();
      event.currentTarget.setPointerCapture(event.pointerId);
      const at = { x: event.clientX, y: event.clientY };
      setPan({ pointerId: event.pointerId, ...at, press: event.button === 1 ? at : undefined });
      setDraftStart(undefined);
      return;
    }
    const p = localPoint(event);
    const image = displayToImageCoord(p.x, p.y, p.width, p.height, project.width, project.height);
    if (event.button === 2) {
      if (pointing || tool === "view") addClick("new", { ...image, label: 1 });
      return;
    }
    if (event.button !== 0) return;
    if (pointing) {
      addClick("current", { ...image, label: event.shiftKey !== (tool === "negative") ? 0 : 1 });
    } else if (tool === "box" || tool === "manual-bbox") {
      setDraftStart({ x: p.x, y: p.y });
      setBox(undefined);
    } else if (tool === "manual-polygon") {
      if (manualPolygon.length >= 3 && isClosingManualPolygon(p.x, p.y, p.width, p.height)) {
        saveManualPolygon(manualPolygon);
        return;
      }
      setManualPolygon((current) => [...current, [image.x, image.y]]);
    }
  }

  function isClosingManualPolygon(x: number, y: number, displayWidth: number, displayHeight: number) {
    if (!project || manualPolygon.length < 3) return false;
    const [firstX, firstY] = manualPolygon[0];
    const displayX = (firstX / project.width) * displayWidth;
    const displayY = (firstY / project.height) * displayHeight;
    return Math.hypot(displayX - x, displayY - y) <= MANUAL_CLOSE_RADIUS;
  }

  function pointerMove(event: React.PointerEvent) {
    if (boxDrag) return;
    if (pan) {
      if (pan.press && Math.hypot(event.clientX - pan.press.x, event.clientY - pan.press.y) < CLICK_SLOP) return;
      const dx = event.clientX - pan.x;
      const dy = event.clientY - pan.y;
      if (shellRef.current) {
        shellRef.current.scrollLeft -= dx;
        shellRef.current.scrollTop -= dy;
      }
      setPan({ pointerId: pan.pointerId, x: event.clientX, y: event.clientY });
      return;
    }
    if (!project || !draftStart || (tool !== "box" && tool !== "manual-bbox")) return;
    const p = localPoint(event);
    setBox(displayBoxToImageBox([draftStart.x, draftStart.y, p.x, p.y], p.width, p.height, project.width, project.height));
  }

  function pointerUp(event: React.PointerEvent) {
    if (pan?.pointerId === event.pointerId) {
      setPan(undefined);
      if (pan.press && event.type === "pointerup") void selectObjectAt(event);
    }
    const shouldSaveManualBBox = tool === "manual-bbox" && draftStart && project;
    setBoxDrag(undefined);
    setDraftStart(undefined);
    if (shouldSaveManualBBox) {
      saveManualBBox();
    }
  }

  /** Wheel press: select the object under the cursor. Pressing again where masks overlap goes on to the next one. */
  async function selectObjectAt(event: React.PointerEvent) {
    if (!project) return;
    const p = localPoint(event);
    const at = displayToImageCoord(p.x, p.y, p.width, p.height, project.width, project.height);
    const reach = PICK_REACH * project.width / p.width;
    try {
      const annotation = await getFrameAnnotations(project.projectId, frameIndex, project.activeVideoId);
      const store = useProjectStore.getState();
      const shown = Object.values(annotation.objects).filter(({ objectId }) => store.objects.some(object => object.objectId === objectId && object.visible));
      const ids = objectsAt(shown, at.x, at.y, reach);
      if (ids.length) store.setSelectedObjectId(ids[(ids.indexOf(store.selectedObjectId ?? NaN) + 1) % ids.length]);
    } catch (error) { say(requestError(error)); }
  }

  function startBoxDrag(event: React.PointerEvent, handle: BoxDragHandle) {
    if (event.altKey || !box) return;
    event.stopPropagation();
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setDraftStart(undefined);
    setBoxDrag({
      handle,
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      startBox: box
    });
  }

  async function saveManualBBox() {
    if (!project || !box) return;
    const [x1, y1, x2, y2] = box;
    if (Math.abs(x2 - x1) < 2 || Math.abs(y2 - y1) < 2) {
      setBox(undefined);
      return;
    }
    try {
      const saved = await saveBBoxAnnotation(project.projectId, frameIndex, selectedObjectId, box, project.activeVideoId, { allowOverwrite: selectedObjectId !== undefined });
      applyManualObject(saved.object);
      useAnnotationStore.getState().refreshOverlay();
      setBox(undefined);
    } catch (error) {
      say(requestError(error, "Failed to save manual bbox."));
    }
  }

  async function saveManualPolygon(polygon = manualPolygon) {
    if (!project || polygon.length < 3) return;
    try {
      const existing = selectedObjectId !== undefined
        ? await getFrameAnnotations(project.projectId, frameIndex, project.activeVideoId, { force: true }).catch(() => undefined)
        : undefined;
      const existingObject = selectedObjectId !== undefined ? existing?.objects[selectedObjectId] : undefined;
      const objectId = selectedObjectId;
      const polygons = existingObject ? [...(existingObject.polygons ?? []), polygon] : [polygon];
      const saved = await savePolygonAnnotation(project.projectId, frameIndex, objectId, polygons, project.activeVideoId, { allowOverwrite: Boolean(objectId) });
      applyManualObject(saved.object);
      useAnnotationStore.getState().refreshOverlay();
      setManualPolygon([]);
    } catch (error) {
      say(requestError(error, "Failed to save manual polygon."));
    }
  }

  function undoManualPolygonPoint() {
    setManualPolygon((current) => current.slice(0, -1));
  }

  function clearManualDraft() {
    setDraftStart(undefined);
    setManualPolygon([]);
    if (tool === "manual-bbox") {
      setBox(undefined);
    }
  }

  function applyManualObject(rawObject: any) {
    if (!rawObject) return;
    const nextObject = normalizeObject(rawObject);
    const { objects } = useProjectStore.getState();  // clicks may have added some meanwhile
    const nextObjects = objects.some((object) => object.objectId === nextObject.objectId)
      ? objects.map((object) => object.objectId === nextObject.objectId ? nextObject : object)
      : [...objects, nextObject];
    setObjects(nextObjects);
    setSelectedObjectId(nextObject.objectId);
  }

  const tracks = useTrackStore((store) => store.tracks);
  const skipped = useTrackStore((store) => inRanges(store.skip, frameIndex));

  if (!project || project.frameCount === 0) {
    return <main className="canvas-empty">Create or open a project, then click Add from pod.</main>;
  }

  const track = selectedObjectId !== undefined ? tracks[selectedObjectId] : undefined;
  const state = selectedObject === undefined ? "" : selectedObject.objectId < 0 ? "asking SAM…"
    : inRanges(track?.stale, frameIndex) ? "out of date here: propagate"
    : inRanges(track?.masks, frameIndex) ? "on this frame"
    : inRanges(track?.empty, frameIndex) ? (pointing ? "not found here: click it to track it from this frame" : "not found here") : "no mask here yet";

  return (
    <main className="canvas-wrap" onContextMenu={(event) => event.preventDefault()}>
      <div ref={shellRef} className="canvas-shell">
      <div ref={stageRef} className="canvas-stage" style={{ width: project.width * zoom, height: project.height * zoom }}>
        <div
          ref={containerRef}
          className={`video-canvas ${pan ? "panning" : pointing ? "pointing" : ""}`}
          style={{
            aspectRatio: `${project.width} / ${project.height}`,
            width: project.width,
            transform: `scale(${zoom})`
          }}
          onPointerDown={pointerDown}
          onMouseDown={(event) => { if (event.button === 1) event.preventDefault(); }}
          onPointerMove={pointerMove}
          onPointerUp={pointerUp}
          onPointerCancel={pointerUp}
        >
          <img draggable={false} src={imageUrl} />
          <MaskLayer containerRef={containerRef} />
        {box && <BoxOverlay box={box} selected color={promptColor} onDragStart={startBoxDrag} />}
        {selectedObject && (pointSets[selectedObject.objectId]?.[frameIndex] ?? []).map((point, index) => (
          <span
            key={`${point.x}-${point.y}-${index}`}
            title={sessionObjectIds.includes(selectedObject.objectId) ? "Click to remove this point" : "Click to track this object again"}
            className={`point ${point.label === 1 ? "positive" : "negative"} ${waiting.some(job => job.objectId === selectedObject.objectId && job.frameIndex === frameIndex) ? "waiting" : ""}`}
            style={{
              left: `${(point.x / project.width) * 100}%`,
              top: `${(point.y / project.height) * 100}%`,
              borderColor: promptColor,
              transform: `scale(${1 / zoom})`
            }}
            onPointerDown={(event) => {
              if (event.button !== 0 || event.altKey) return;
              event.stopPropagation();
              clickPoint(selectedObject.objectId, frameIndex, index);
            }}
          >
            {point.label === 1 ? "+" : "−"}
          </span>
        ))}
        {manualPolygon.length > 0 && project && (
          <svg className="manual-draft-layer" viewBox={`0 0 ${project.width} ${project.height}`} preserveAspectRatio="none">
            {manualPolygon.length > 1 && <polyline points={manualPolygon.map((point) => point.join(",")).join(" ")} />}
            {manualPolygon.length > 2 && <polygon points={manualPolygon.map((point) => point.join(",")).join(" ")} />}
            {manualPolygon.map((point, index) => (
              <circle
                key={`${point[0]}-${point[1]}-${index}`}
                className={index === 0 && manualPolygon.length >= 3 ? "close-point" : ""}
                cx={point[0]}
                cy={point[1]}
                r={(index === 0 && manualPolygon.length >= 3 ? 6 : 4) / zoom}
              />
            ))}
          </svg>
        )}
        </div>
      </div>
      </div>
      <div className="canvas-hud">
        {selectedObject
          ? <><span className="swatch" style={{ background: rgb(selectedObject.color) }} /><strong>{selectedObject.objectId > 0 ? `#${selectedObject.objectId} ` : ""}{selectedObject.category.replace(/_/g, " ")}</strong><span className="canvas-hud-state">{state}{sessionId && selectedObject.objectId > 0 && !sessionObjectIds.includes(selectedObject.objectId) ? " · not tracked, click it to track again" : ""}</span></>
          : <strong>No object selected</strong>}
        {skipped && <span className="canvas-hud-skip">skipped in the export</span>}
        {pointing && <span className="canvas-hud-keys">left click: {tool === "negative" ? "cut from" : selectedObject ? "add to" : "new object"}{selectedObject ? " this object" : ""} · right click: new object · wheel press: pick the object under the mouse · wheel: switch object</span>}
        {tool === "box" && <span className="canvas-hud-keys">draw a box around one example, then Enter finds every match</span>}
      </div>
      <div className="zoom-controls">
        <button title="Zoom out (Ctrl+wheel)" onClick={() => setZoom(zoom / 1.25)}><ZoomOut size={15} /></button>
        <span>{Math.round(zoom * 100)}%</span>
        <button title="Zoom in (Ctrl+wheel)" onClick={() => setZoom(zoom * 1.25)}><ZoomIn size={15} /></button>
        <button className={fit ? "active" : ""} title="Fit to window (0)" onClick={setFit}><Maximize2 size={15} /></button>
      </div>
    </main>
  );
}

/** Select the next (1) or previous (-1) visible object, going round at the ends. */
export function cycleObject(step: number) {
  const { objects, selectedObjectId, setSelectedObjectId } = useProjectStore.getState();
  const visible = objects.filter((object) => object.visible);
  if (!visible.length) return;
  const at = visible.findIndex((object) => object.objectId === selectedObjectId);
  setSelectedObjectId(visible[at < 0 ? (step > 0 ? 0 : visible.length - 1) : (at + step + visible.length) % visible.length].objectId);
}

function isEditableTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  const tagName = target.tagName.toLowerCase();
  return tagName === "input" || tagName === "textarea" || tagName === "select" || target.isContentEditable;
}

function nextBoxFromDrag(box: [number, number, number, number], handle: BoxDragHandle, dx: number, dy: number, imageWidth: number, imageHeight: number): [number, number, number, number] {
  let [x1, y1, x2, y2] = box;
  if (handle === "move") {
    const width = x2 - x1;
    const height = y2 - y1;
    const nextX1 = clamp(x1 + dx, 0, imageWidth - width);
    const nextY1 = clamp(y1 + dy, 0, imageHeight - height);
    return [nextX1, nextY1, nextX1 + width, nextY1 + height];
  }
  if (handle.includes("left")) x1 = clamp(x1 + dx, 0, x2 - 1);
  if (handle.includes("right")) x2 = clamp(x2 + dx, x1 + 1, imageWidth);
  if (handle.includes("top")) y1 = clamp(y1 + dy, 0, y2 - 1);
  if (handle.includes("bottom")) y2 = clamp(y2 + dy, y1 + 1, imageHeight);
  return [x1, y1, x2, y2];
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function BoxOverlay({ box, selected, color, onDragStart }: {
  box: [number, number, number, number];
  selected: boolean;
  color?: string;
  onDragStart?: (event: React.PointerEvent, handle: BoxDragHandle) => void;
}) {
  const project = useProjectStore((s) => s.project);
  if (!project) return null;
  const left = (box[0] / project.width) * 100;
  const top = (box[1] / project.height) * 100;
  const width = ((box[2] - box[0]) / project.width) * 100;
  const height = ((box[3] - box[1]) / project.height) * 100;
  return (
    <button
      className={`box-overlay ${selected ? "selected" : ""}`}
      style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%`, color }}
      onPointerDown={(event) => {
        if (!event.altKey) event.stopPropagation();
        onDragStart?.(event, "move");
      }}
    >
      <span className="box-handle top-left" onPointerDown={(event) => onDragStart?.(event, "top-left")} />
      <span className="box-handle top-right" onPointerDown={(event) => onDragStart?.(event, "top-right")} />
      <span className="box-handle bottom-left" onPointerDown={(event) => onDragStart?.(event, "bottom-left")} />
      <span className="box-handle bottom-right" onPointerDown={(event) => onDragStart?.(event, "bottom-right")} />
    </button>
  );
}
