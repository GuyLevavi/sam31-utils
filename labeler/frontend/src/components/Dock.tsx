// label_ui_kit: playback, propagation and one timeline row per object.
import { Scissors } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import { useObjectWork, usePropagationStore, type ObjectWork } from "../store/propagationStore";
import { closeNumberGaps } from "../store/renumberStore";
import { pendingStart, toggleSkip, useSkipStore } from "../store/skipStore";
import { inRanges, loadTracks, useTrackStore } from "../store/trackStore";
import HelpTip from "./HelpTip";
import ModalityRow from "./ModalityRow";
import ObjectRow from "./ObjectRow";
import PropagateBar from "./PropagateBar";
import Playback, { loadFrame } from "./Playback";

export interface TimeView { start: number; end: number }  // visible frames, inclusive

const LABEL_WIDTH = 320;
const MIN_HEIGHT = 112;
const HEAD_HEIGHT = 41;  // frame numbers and the RGB/IR strip
export const ROW_HEIGHT = 22;
const IDLE: ObjectWork = { state: "idle", ranges: [] };

export default function Dock() {
  const { project, objects, selectedObjectId, setSelectedObjectId } = useProjectStore();
  const frameIndex = useAnnotationStore((state) => state.frameIndex);
  const overlayVersion = useAnnotationStore((state) => state.overlayVersion);
  const sessionObjectIds = useAnnotationStore((state) => state.sessionObjectIds);
  const sessionId = useAnnotationStore((state) => state.sessionId);
  const tracks = useTrackStore((state) => state.tracks);
  const skip = useTrackStore((state) => state.skip);
  const skipStart = useSkipStore(pendingStart);
  const work = useObjectWork();
  const next = usePropagationStore((state) => state.next);
  const last = Math.max(0, (project?.frameCount ?? 1) - 1);
  const [view, setView] = useState<TimeView>({ start: 0, end: last });
  const [height, setHeight] = useState(() => { try { return Number(localStorage.getItem("dockHeight")) || 230; } catch { return 230; } });
  const [laneWidth, setLaneWidth] = useState(0);
  const [scrubFrame, setScrubFrame] = useState<number>();
  const [below, setBelow] = useState(0);  // object rows hidden under the lower edge
  const body = useRef<HTMLDivElement>(null);
  const viewRef = useRef(view);
  viewRef.current = view;

  useEffect(() => setView({ start: 0, end: last }), [project?.projectId, project?.activeVideoId, last]);
  useEffect(() => { void loadTracks(); }, [project?.projectId, project?.activeVideoId, project?.frameCount, overlayVersion]);

  useLayoutEffect(() => {
    if (!body.current) return;
    const element = body.current;
    const observer = new ResizeObserver(() => { setLaneWidth(Math.max(0, element.clientWidth - LABEL_WIDTH)); countBelow(); });
    observer.observe(element);
    return () => observer.disconnect();
  }, [Boolean(project?.frameCount)]);
  useLayoutEffect(countBelow, [objects.length]);

  function countBelow() {
    const element = body.current;
    if (element) setBelow(Math.max(0, Math.ceil((element.scrollHeight - element.clientHeight - element.scrollTop - 4) / ROW_HEIGHT)));
  }

  // keep the current frame in view when the timeline is zoomed in
  useEffect(() => {
    const { start, end } = viewRef.current;
    if (frameIndex >= start && frameIndex <= end) return;
    const span = end - start;
    const from = Math.max(0, Math.min(last - span, frameIndex - Math.round(span / 2)));
    setView({ start: from, end: from + span });
  }, [frameIndex, last]);

  // Over the timeline: Ctrl+wheel zooms in time, Shift+wheel moves; a plain wheel scrolls the object list.
  useEffect(() => {
    const element = body.current;
    if (!element) return;
    function onWheel(event: WheelEvent) {
      if (!event.ctrlKey && !event.metaKey && !event.shiftKey) return;
      event.preventDefault();
      const rect = element!.getBoundingClientRect();
      const width = Math.max(1, rect.width - LABEL_WIDTH);
      const at = Math.max(0, Math.min(1, (event.clientX - rect.left - LABEL_WIDTH) / width));
      const { start, end } = viewRef.current;
      const span = end - start;
      const delta = event.deltaY || event.deltaX;
      if (event.shiftKey) {
        const from = Math.max(0, Math.min(last - span, start + Math.sign(delta) * Math.max(1, Math.round(span / 10))));
        setView({ start: from, end: from + span });
        return;
      }
      const next = Math.max(Math.min(20, last), Math.min(last, Math.round(span * (delta > 0 ? 1.3 : 1 / 1.3))));
      const from = Math.max(0, Math.min(last - next, Math.round(start + at * (span - next))));
      setView({ start: from, end: from + next });
    }
    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  }, [last, Boolean(project?.frameCount)]);

  const tracked = useMemo(() => new Set(sessionId ? sessionObjectIds : []), [sessionId, sessionObjectIds]);
  if (!project || project.frameCount === 0) return null;

  const gaps = objects.every(object => object.objectId > 0) && objects.some(object => object.objectId > objects.length);

  function resize(event: ReactPointerEvent) {
    event.preventDefault();
    const from = event.clientY;
    const before = height;
    let now = before;
    const move = (next: PointerEvent) => {
      now = Math.max(MIN_HEIGHT, Math.min(window.innerHeight * 0.7, before + from - next.clientY));
      setHeight(now);
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      try { localStorage.setItem("dockHeight", String(Math.round(now))); } catch { /* private mode */ }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }

  const frameAt = (clientX: number, left: number) => Math.max(0, Math.min(last, Math.floor(view.start + ((clientX - left) / Math.max(1, laneWidth)) * (view.end - view.start + 1))));

  function scrub(event: ReactPointerEvent<HTMLElement>, objectId?: number) {
    if (event.button !== 0) return;
    if (objectId !== undefined) setSelectedObjectId(objectId);
    const left = event.currentTarget.getBoundingClientRect().left;
    const store = useAnnotationStore.getState();
    store.setPlaying(false);
    store.setFrameIndex(frameAt(event.clientX, left));
    let frame = frameAt(event.clientX, left);
    let loading = false;
    let held = true;
    const show = () => { if (frame !== useAnnotationStore.getState().frameIndex) store.setFrameIndex(frame); };
    // The picture and its masks follow the mouse together. Seeking far costs a decode, so one frame loads at a time and
    // the next one is wherever the mouse is by then.
    const follow = async () => {
      if (loading) return;
      loading = true;
      while (held && frame !== useAnnotationStore.getState().frameIndex) {
        const target = frame;
        await loadFrame(project!.projectId, target, project!.activeVideoId);
        if (held) store.setFrameIndex(target);
      }
      loading = false;
    };
    const move = (next: PointerEvent) => {
      frame = frameAt(next.clientX, left);
      if (!useAnnotationStore.getState().scrubbing) store.setScrubbing(true);
      setScrubFrame(frame);
      void follow();
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      held = false;
      show();
      setScrubFrame(undefined);
      store.setScrubbing(false);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  const span = view.end - view.start + 1;
  const shown = scrubFrame ?? frameIndex;
  const playhead = ((shown - view.start + 0.5) / span) * laneWidth;
  const zoomed = view.start > 0 || view.end < last;

  return (
    <footer className="dock" style={{ height }}>
      <div className="dock-resize" title="Drag to resize" onPointerDown={resize} />
      <div className="dock-bar">
        <Playback />
        <button className={`command skip-button ${skipStart !== undefined ? "active" : ""}`} onClick={toggleSkip}
          title="Leave a range of bad frames out of the YOLO export (X). Masks are kept and propagation still runs through it.">
          <Scissors size={14} /> {skipStart !== undefined ? `Skip ${Math.min(skipStart, frameIndex)}–${Math.max(skipStart, frameIndex)}` : inRanges(skip, frameIndex) ? "Unskip" : "Skip from here"}
        </button>
        <PropagateBar />
      </div>
      <div className="dock-body" ref={body} onScroll={countBelow}>
        <div className="dock-head">
          <div className="dock-head-label">
            Objects <span className="dock-count">{objects.length}</span>
            {below > 0 && <button className="dock-more" title="Scroll down to them. Drag the top edge of this bar to see more rows at once." onClick={() => body.current?.scrollBy({ top: body.current.clientHeight - 2 * ROW_HEIGHT, behavior: "smooth" })}>{below} more ↓</button>}
            {gaps && <button className="dock-reset" title="Deleting objects left gaps in the numbers. Move the higher numbers down; masks, classes and clicks stay with their object." onClick={() => void closeNumberGaps()}>Renumber 1–{objects.length}</button>}
            <HelpTip topic="timeline" title="objects bar" />
            {zoomed && <button className="dock-reset" title="Show the whole clip" onClick={() => setView({ start: 0, end: last })}>{view.start}–{view.end} ✕</button>}
          </div>
          <Ruler view={view} width={laneWidth} onScrub={scrub} frameIndex={shown} last={last} />
        </div>
        <ModalityRow view={view} width={laneWidth} frameIndex={shown} last={last} />
        {objects.length === 0 && <div className="dock-empty">No objects yet. Click on something in the video.</div>}
        {objects.map((object, index) => (
          <ObjectRow key={object.objectId} object={object} index={index} selected={object.objectId === selectedObjectId} tracked={tracked.has(object.objectId)} due={!next || next.object_ids.includes(object.objectId)}
            work={work && (work[object.objectId] ?? IDLE)}
            track={tracks[object.objectId]} view={view} width={laneWidth} frameCount={project.frameCount} onScrub={scrub} frameAt={frameAt} />
        ))}
        {[...skip, ...(skipStart !== undefined ? [[Math.min(skipStart, shown), Math.max(skipStart, shown)] as const] : [])].map(([from, to]) => {
          const left = Math.max(0, ((from - view.start) / span) * laneWidth);
          const right = Math.min(laneWidth, ((to + 1 - view.start) / span) * laneWidth);
          return right > left && <div key={`${from}-${to}`} className="dock-skip" style={{ left: LABEL_WIDTH + left, width: right - left, height: HEAD_HEIGHT + Math.max(1, objects.length) * ROW_HEIGHT }} />;
        })}
        {playhead >= 0 && playhead <= laneWidth && <div className="dock-playhead" style={{ left: LABEL_WIDTH + playhead, height: HEAD_HEIGHT + Math.max(1, objects.length) * ROW_HEIGHT }}>{scrubFrame !== undefined && <span>{scrubFrame}</span>}</div>}
      </div>
    </footer>
  );
}

function Ruler({ view, width, onScrub, frameIndex, last }: { view: TimeView; width: number; onScrub: (event: ReactPointerEvent<HTMLElement>) => void; frameIndex: number; last: number }) {
  const span = view.end - view.start + 1;
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000].find(value => (value / span) * width >= 56) ?? 20000;
  const ticks: number[] = [];
  for (let frame = Math.ceil(view.start / step) * step; frame <= view.end; frame += step) ticks.push(frame);
  const project = useProjectStore((state) => state.project);
  const { run, held } = usePropagationStore();
  const kept = run && project && run.projectId === project.projectId && run.videoId === project.activeVideoId ? held : [];
  const at = (frame: number) => ((frame - view.start) / span) * width;
  return (
    <div className="dock-ruler" role="slider" aria-label="Frame" aria-valuemin={0} aria-valuemax={last} aria-valuenow={frameIndex} onPointerDown={onScrub}>
      {ticks.map(frame => <span key={frame} style={{ left: ((frame - view.start + 0.5) / span) * width }}>{frame}</span>)}
      {kept.map(([from, to]) => <i key={from} className="held-frames" title="Frames SAM keeps in memory now" style={{ left: at(from), width: Math.max(2, at(to + 1) - at(from)) }} />)}
    </div>
  );
}
