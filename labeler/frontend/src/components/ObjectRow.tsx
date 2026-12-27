import { Check, Eye, EyeOff, Link2Off, Trash2 } from "lucide-react";
import { memo, useEffect, useRef } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { deleteObject, removeObjectFromSession, updateObject } from "../api/project";
import { useAnnotationStore } from "../store/annotationStore";
import { setObjectClass } from "../store/classStore";
import { changeBlocked, unqueueObject, usePropagationStore, type ObjectWork } from "../store/propagationStore";
import { useProjectStore } from "../store/projectStore";
import { countFrames, inRanges, type FrameRange, type Track } from "../store/trackStore";
import type { TrackedObject } from "../types/annotation";
import { lookOf, lookVars } from "../utils/look";
import { normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import ClassSelect from "./ClassSelect";
import ObjectMark from "./ObjectMark";
import { ROW_HEIGHT, type TimeView } from "./Dock";

interface Props {
  object: TrackedObject; index: number; selected: boolean; tracked: boolean; due: boolean; work?: ObjectWork; track?: Track; view: TimeView; width: number; frameCount: number;
  onScrub: (event: ReactPointerEvent<HTMLElement>, objectId?: number) => void;
  frameAt: (clientX: number, left: number) => number;
}

const LANE_HEIGHT = 21;  // a row less its border
const BAR = { top: 4, height: 13 };

function ObjectRow({ object, index, selected, tracked, due, work, track, view, width, frameCount, onScrub, frameAt }: Props) {
  const row = useRef<HTMLDivElement>(null);
  const lane = useRef<HTMLCanvasElement>(null);
  const pending = object.objectId < 0;

  useEffect(() => { if (selected) row.current?.scrollIntoView({ block: "nearest" }); }, [selected]);
  useEffect(() => { if (lane.current) draw(lane.current, width, lookOf(object.objectId).color, track, view, index, work?.ranges); }, [width, object.objectId, track, view, index, work]);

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
    const blocked = changeBlocked();
    if (blocked) { say(blocked); return; }
    try {
      await removeObjectFromSession(project.projectId, object.objectId, sessionId, project.activeVideoId);
      removeSessionObjectId(object.objectId);
    } catch (error) { say(requestError(error)); }
  }

  async function remove() {
    const project = useProjectStore.getState().project;
    const store = useAnnotationStore.getState();
    if (!project) return;
    const blocked = changeBlocked();
    if (blocked) { say(blocked); return; }
    if (!window.confirm(`Delete #${object.objectId} ${object.category} and its masks on ${countFrames(track?.masks)} frames?`)) return;
    try {
      await deleteObject(project.projectId, object.objectId, project.activeVideoId, store.sessionId);
      useProjectStore.setState((state) => {
        const objects = state.objects.filter(item => item.objectId !== object.objectId);
        return { objects, selectedObjectId: state.selectedObjectId === object.objectId ? objects[Math.min(index, objects.length - 1)]?.objectId : state.selectedObjectId };
      });
      unqueueObject(project.projectId, project.activeVideoId, object.objectId);
      store.removeSessionObjectId(object.objectId);
      store.refreshOverlay();
      window.dispatchEvent(new Event("video-stats-changed"));
    } catch (error) { say(requestError(error)); }
  }

  const describe = (frame: number) => `Frame ${frame}: ${inRanges(track?.absent, frame) ? "not in the picture, set by you" : inRanges(track?.stale, frame) ? "out of date" : track?.keys.includes(frame) ? "clicked or drawn here" : inRanges(track?.masks, frame) ? "has a mask" : inRanges(track?.empty, frame) ? "not found by SAM" : "not done yet"}`;
  const first = Math.min(...(track?.masks ?? []).map(([from]) => from), frameCount - 1);  // before that it counts as not in the picture, as in the export
  const before = (ranges?: FrameRange[]) => countFrames((ranges ?? []).filter(([from]) => from < first).map(([from, to]) => [from, Math.min(to, first - 1)]));
  const expected = Math.max(1, frameCount - first);
  const done = countFrames(track?.masks) + countFrames(track?.empty) + countFrames(track?.absent) - countFrames(track?.stale) - before(track?.empty) - before(track?.absent);

  return (
    <div ref={row} className={`dock-row ${selected ? "selected" : ""} ${work ? `work-${work.state}` : ""}`} aria-current={selected || undefined} style={lookVars(object.objectId)}>
      <div className="dock-label" onClick={() => useProjectStore.getState().setSelectedObjectId(object.objectId)}>
        <ObjectMark id={object.objectId} />
        <span className="dock-id" title={pending ? undefined : `Type ${object.objectId} to select it`}>{pending ? "…" : `#${object.objectId}`}</span>
        {work && work.state !== "idle" ? <span className="dock-work" title={WORK_TITLE[work.state]}>{work.state === "done" && <Check size={11} strokeWidth={3.5} />}</span>
        : tracked && !due ? <span className="dock-work" title="Nothing to do: Propagate leaves it alone with this direction, range and Redo setting"><Check size={11} strokeWidth={3} /></span>
        : <span className={`dock-dot ${tracked ? "on" : ""}`} title={tracked ? "Propagate will track it" : "Not tracked now: select it and click on it in the video to track it again"} />}
        <ClassSelect value={object.category} label={`Object ${object.objectId} class`} title="Class on all its frames (Shift+1 … for the selected object)" onPick={(category) => void setObjectClass(object.objectId, category)} />
        <span className="dock-done" title={`${done} of ${expected} frames are up to date, counted from its first mask`}>{Math.floor((done / expected) * 100)}%</span>
        <button title="Show or hide (H)" disabled={pending} onClick={(event) => { event.stopPropagation(); void patch({ visible: !object.visible }); }}>{object.visible ? <Eye size={14} /> : <EyeOff size={14} />}</button>
        <button title="Stop tracking it (masks are kept)" disabled={!tracked} onClick={(event) => { event.stopPropagation(); void unlink(); }}><Link2Off size={14} /></button>
        <button className="danger" title="Delete object" disabled={pending} onClick={(event) => { event.stopPropagation(); void remove(); }}><Trash2 size={14} /></button>
      </div>
      <div className="dock-lane" onPointerDown={(event) => onScrub(event, object.objectId)}
        onPointerMove={(event) => { event.currentTarget.title = describe(frameAt(event.clientX, event.currentTarget.getBoundingClientRect().left)); }}>
        <canvas ref={lane} style={{ width, height: LANE_HEIGHT }} />
        {work?.state === "now" && <Head view={view} width={width} />}
      </div>
    </div>
  );
}

export default memo(ObjectRow, (before, after) => (["object", "index", "selected", "tracked", "due", "work", "track", "view", "width", "frameCount"] as const).every(key => before[key] === after[key]));

const WORK_TITLE = { now: "Being tracked now", waiting: "Waiting: tracked later in this run", done: "Finished in this run" };

/** Where SAM is, on the rows of the objects it is tracking. */
function Head({ view, width }: { view: TimeView; width: number }) {
  const frame = usePropagationStore((state) => state.frame);
  if (frame < view.start || frame > view.end) return null;
  return <span className="dock-work-head" style={{ left: (frame - view.start + 0.5) * width / (view.end - view.start + 1) }} />;
}

function draw(canvas: HTMLCanvasElement, width: number, color: string, track: Track | undefined, view: TimeView, row: number, planned: FrameRange[] = []) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(width * ratio));
  canvas.height = LANE_HEIGHT * ratio;
  const paint = canvas.getContext("2d");
  if (!paint || !track) return;
  paint.scale(ratio, ratio);
  const perFrame = width / (view.end - view.start + 1);
  const hatch = (color: string, lineWidth: number) => {
    const tile = document.createElement("canvas");
    tile.width = tile.height = Math.round(8 * ratio);
    const stripes = tile.getContext("2d")!;
    stripes.scale(tile.width / 8, tile.width / 8);
    stripes.strokeStyle = color; stripes.lineWidth = lineWidth;
    stripes.beginPath();
    stripes.moveTo(-2, 10); stripes.lineTo(10, -2); stripes.moveTo(-2, 2); stripes.lineTo(2, -2); stripes.moveTo(6, 10); stripes.lineTo(10, 6);
    stripes.stroke();
    const pattern = paint.createPattern(tile, "repeat")!;
    pattern.setTransform(new DOMMatrix().translate(0, -(row * ROW_HEIGHT) % 8).scale(8 / tile.width));  // the stripes run on from row to row
    return pattern;
  };
  const bars = (ranges: FrameRange[], top: number, height: number) => {
    for (const [from, to] of ranges) {
      if (to < view.start || from > view.end) continue;
      const left = Math.max(0, (from - view.start) * perFrame);
      paint.fillRect(left, top, Math.max(1.5, Math.min(width, (to + 1 - view.start) * perFrame) - left), height);
    }
  };
  if (track.absent.length) {
    paint.fillStyle = hatch("#7a8b95", 1.2);
    bars(track.absent, 0, LANE_HEIGHT);
    paint.fillStyle = "#17212b";
    for (const [from, to] of track.absent) for (const edge of [from, to + 1]) {  // the edges of the time it is in the picture
      if (edge > view.start && edge <= view.end) paint.fillRect((edge - view.start) * perFrame - 1, 0, 2, LANE_HEIGHT);
    }
  }
  if (planned.length) {  // what this run is going to fill
    paint.globalAlpha = 0.28;
    paint.fillStyle = color;
    bars(planned, BAR.top, BAR.height);
    paint.globalAlpha = 1;
  }
  paint.fillStyle = "#9aa9b2";
  bars(track.empty, BAR.top + BAR.height / 2 - 1, 2);
  paint.fillStyle = color;
  bars(track.masks, BAR.top, BAR.height);
  if (track.stale.length) {
    paint.fillStyle = hatch("#ffffff", 3);
    bars(track.stale, BAR.top, BAR.height);
  }
  const middle = BAR.top + BAR.height / 2;
  for (const frame of track.keys) {
    if (frame < view.start || frame > view.end) continue;
    const x = (frame - view.start + 0.5) * perFrame;
    paint.beginPath();
    paint.moveTo(x, middle - 6.5); paint.lineTo(x + 5.5, middle); paint.lineTo(x, middle + 6.5); paint.lineTo(x - 5.5, middle); paint.closePath();
    paint.fillStyle = "#17212b"; paint.fill();
    paint.strokeStyle = "#ffffff"; paint.lineWidth = 1.5; paint.stroke();
  }
}
