import { Eye, EyeOff, Link2Off, Trash2 } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { deleteObject, removeObjectFromSession, updateObject } from "../api/project";
import { useAnnotationStore } from "../store/annotationStore";
import { isRunning } from "../store/propagationStore";
import { useProjectStore } from "../store/projectStore";
import { countFrames, inRanges, type FrameRange, type Track } from "../store/trackStore";
import type { TrackedObject } from "../types/annotation";
import { rgb } from "../utils/color";
import { normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import type { TimeView } from "./Dock";

interface Props {
  object: TrackedObject; index: number; selected: boolean; tracked: boolean; track?: Track; view: TimeView; width: number; frameCount: number;
  onScrub: (event: ReactPointerEvent<HTMLElement>, objectId?: number) => void;
  frameAt: (clientX: number, left: number) => number;
}

const LANE_HEIGHT = 26;

function ObjectRow({ object, index, selected, tracked, track, view, width, frameCount, onScrub, frameAt }: Props) {
  const [name, setName] = useState(object.category);
  const row = useRef<HTMLDivElement>(null);
  const lane = useRef<HTMLCanvasElement>(null);
  const pending = object.objectId < 0;

  useEffect(() => setName(object.category), [object.category]);
  useEffect(() => { if (selected) row.current?.scrollIntoView({ block: "nearest" }); }, [selected]);
  useEffect(() => { if (lane.current) draw(lane.current, width, object.color, track, view); }, [width, object.color, track, view]);

  async function patch(change: Record<string, unknown>) {
    const project = useProjectStore.getState().project;
    if (!project || pending) return;
    try {
      const updated = normalizeObject(await updateObject(project.projectId, object.objectId, change, project.activeVideoId));
      useProjectStore.setState((state) => ({ objects: state.objects.map(item => item.objectId === updated.objectId ? updated : item) }));
    } catch (error) { say(requestError(error)); }
  }

  async function unlink() {
    const project = useProjectStore.getState().project;
    const { sessionId, removeSessionObjectId } = useAnnotationStore.getState();
    if (!project || !sessionId) return;
    if (isRunning()) { say("Propagation is running. Stop it first (G)."); return; }
    try {
      await removeObjectFromSession(project.projectId, object.objectId, sessionId, project.activeVideoId);
      removeSessionObjectId(object.objectId);
    } catch (error) { say(requestError(error)); }
  }

  async function remove() {
    const project = useProjectStore.getState().project;
    const store = useAnnotationStore.getState();
    if (!project) return;
    if (isRunning()) { say("Propagation is running. Stop it first (G)."); return; }
    if (!window.confirm(`Delete #${object.objectId} ${object.category} and its masks on ${countFrames(track?.masks)} frames?`)) return;
    try {
      await deleteObject(project.projectId, object.objectId, project.activeVideoId, store.sessionId);
      useProjectStore.setState((state) => {
        const objects = state.objects.filter(item => item.objectId !== object.objectId);
        return { objects, selectedObjectId: state.selectedObjectId === object.objectId ? objects[Math.min(index, objects.length - 1)]?.objectId : state.selectedObjectId };
      });
      store.removeSessionObjectId(object.objectId);
      store.refreshOverlay();
      window.dispatchEvent(new Event("video-stats-changed"));
    } catch (error) { say(requestError(error)); }
  }

  const commit = () => { const value = name.trim(); if (value && value !== object.category) void patch({ category: value }); else setName(object.category); };
  const describe = (frame: number) => `Frame ${frame}: ${inRanges(track?.stale, frame) ? "out of date" : track?.keys.includes(frame) ? "clicked or drawn here" : inRanges(track?.masks, frame) ? "has a mask" : inRanges(track?.empty, frame) ? "not found by SAM" : "not done yet"}`;
  const done = countFrames(track?.masks) + countFrames(track?.empty) - countFrames(track?.stale);

  return (
    <div ref={row} className={`dock-row ${selected ? "selected" : ""}`}>
      <div className="dock-label" onClick={() => useProjectStore.getState().setSelectedObjectId(object.objectId)}>
        <span className="swatch" style={{ background: rgb(object.color) }} />
        <span className="dock-id" title={index < 9 ? `Key ${index + 1} selects it` : undefined}>{pending ? "…" : `#${object.objectId}`}</span>
        <span className={`dock-dot ${tracked ? "on" : ""}`} title={tracked ? "Tracked: Propagate includes it" : "Not tracked now: select it and click on it in the video to track it again"} />
        <input aria-label={`Object ${object.objectId} class`} value={name} disabled={pending} onChange={(event) => setName(event.target.value)} onBlur={commit}
          onKeyDown={(event) => { if (event.key === "Enter") event.currentTarget.blur(); if (event.key === "Escape") { setName(object.category); event.currentTarget.blur(); } }} />
        <span className="dock-done" title={`${done} of ${frameCount} frames are up to date`}>{Math.floor((done / Math.max(1, frameCount)) * 100)}%</span>
        <button title="Show or hide (H)" disabled={pending} onClick={(event) => { event.stopPropagation(); void patch({ visible: !object.visible }); }}>{object.visible ? <Eye size={14} /> : <EyeOff size={14} />}</button>
        <button title="Stop tracking it (masks are kept)" disabled={!tracked} onClick={(event) => { event.stopPropagation(); void unlink(); }}><Link2Off size={14} /></button>
        <button className="danger" title="Delete object" disabled={pending} onClick={(event) => { event.stopPropagation(); void remove(); }}><Trash2 size={14} /></button>
      </div>
      <div className="dock-lane" onPointerDown={(event) => onScrub(event, object.objectId)}
        onPointerMove={(event) => { event.currentTarget.title = describe(frameAt(event.clientX, event.currentTarget.getBoundingClientRect().left)); }}>
        <canvas ref={lane} style={{ width, height: LANE_HEIGHT }} />
      </div>
    </div>
  );
}

export default memo(ObjectRow, (before, after) => (["object", "index", "selected", "tracked", "track", "view", "width", "frameCount"] as const).every(key => before[key] === after[key]));

function draw(canvas: HTMLCanvasElement, width: number, color: [number, number, number], track: Track | undefined, view: TimeView) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(width * ratio));
  canvas.height = LANE_HEIGHT * ratio;
  const paint = canvas.getContext("2d");
  if (!paint || !track) return;
  paint.scale(ratio, ratio);
  const perFrame = width / (view.end - view.start + 1);
  const bars = (ranges: FrameRange[], top: number, height: number) => {
    for (const [from, to] of ranges) {
      if (to < view.start || from > view.end) continue;
      const left = Math.max(0, (from - view.start) * perFrame);
      paint.fillRect(left, top, Math.max(1.5, Math.min(width, (to + 1 - view.start) * perFrame) - left), height);
    }
  };
  paint.fillStyle = "#9aa9b2";
  bars(track.empty, 12, 2);
  paint.fillStyle = rgb(color);
  bars(track.masks, 6, 14);
  if (track.stale.length) {
    const tile = document.createElement("canvas");
    tile.width = 8; tile.height = 8;
    const stripes = tile.getContext("2d")!;
    stripes.strokeStyle = "#ffffff"; stripes.lineWidth = 3;
    stripes.beginPath();
    stripes.moveTo(-2, 10); stripes.lineTo(10, -2); stripes.moveTo(-2, 2); stripes.lineTo(2, -2); stripes.moveTo(6, 10); stripes.lineTo(10, 6);
    stripes.stroke();
    paint.fillStyle = paint.createPattern(tile, "repeat")!;
    bars(track.stale, 6, 14);
  }
  for (const frame of track.keys) {
    if (frame < view.start || frame > view.end) continue;
    const x = (frame - view.start + 0.5) * perFrame;
    paint.beginPath();
    paint.moveTo(x, 6); paint.lineTo(x + 6, 13); paint.lineTo(x, 20); paint.lineTo(x - 6, 13); paint.closePath();
    paint.fillStyle = "#17212b"; paint.fill();
    paint.strokeStyle = "#ffffff"; paint.lineWidth = 1.5; paint.stroke();
  }
}
