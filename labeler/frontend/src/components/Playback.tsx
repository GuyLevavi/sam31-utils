import { ChevronLeft, ChevronRight, Pause, Play, SkipBack, SkipForward } from "lucide-react";
import { useEffect } from "react";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import { pictureIsCurrent } from "../store/viewStore";
import { say } from "../utils/say";

const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4, 8];

/** , and . : slower and faster. */
export function changeSpeed(direction: -1 | 1) {
  const { speed, setSpeed } = useAnnotationStore.getState();
  const at = SPEEDS.findIndex(value => value >= speed);
  const next = SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, (at < 0 ? SPEEDS.length - 1 : at) + direction))];
  setSpeed(next);
  say(`Playback speed ${next}×.`);
}

/** Play, step, frame number and speed. */
export default function Playback() {
  const project = useProjectStore((s) => s.project);
  const frameIndex = useAnnotationStore((s) => s.frameIndex);
  const annotatedFrames = useAnnotationStore((s) => s.annotatedFrames);
  const { playing, speed, setFrameIndex, setPlaying, setSpeed, togglePlaying } = useAnnotationStore();
  const last = Math.max(0, (project?.frameCount ?? 1) - 1);
  const fps = Math.max(1, project?.fps || 10);

  // Frames are shown when their time has come and their picture is there. Up to 1x every frame is shown, however late;
  // faster than that, late frames are skipped.
  useEffect(() => {
    if (!playing || !project?.frameCount) return;
    if (useAnnotationStore.getState().frameIndex >= last) setFrameIndex(0);
    const each = 1000 / (fps * speed);
    let shownAt = performance.now();
    let request = window.requestAnimationFrame(tick);
    function tick(now: number) {
      request = window.requestAnimationFrame(tick);
      if (!pictureIsCurrent()) return;
      const due = Math.floor((now - shownAt) / each);
      if (due < 1) return;
      const at = useAnnotationStore.getState().frameIndex;
      if (at >= last) { setPlaying(false); return; }
      const step = speed <= 1 ? 1 : Math.min(due, Math.ceil(speed) * 2);
      shownAt = Math.max(shownAt + step * each, now - each);
      setFrameIndex(Math.min(last, at + step));
    }
    return () => window.cancelAnimationFrame(request);
  }, [playing, speed, fps, last, project?.projectId, project?.activeVideoId]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!project || project.frameCount === 0) return null;

  const first = annotatedFrames[0];
  const latest = annotatedFrames[annotatedFrames.length - 1];
  return (
    <div className="playback">
      <button title="First labelled frame" disabled={first === undefined} onClick={() => setFrameIndex(first)}><SkipBack size={15} /></button>
      <button title="Previous frame (A or ←, Shift: 10)" onClick={() => setFrameIndex(Math.max(0, frameIndex - 1))}><ChevronLeft size={16} /></button>
      <button title="Play or pause (Space)" onClick={togglePlaying}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
      <button title="Next frame (D or →, Shift: 10)" onClick={() => setFrameIndex(Math.min(last, frameIndex + 1))}><ChevronRight size={16} /></button>
      <button title="Last labelled frame" disabled={latest === undefined} onClick={() => setFrameIndex(latest)}><SkipForward size={15} /></button>
      <select aria-label="Playback speed" title={`Playback speed: , slower, . faster. 1× is ${Math.round(fps * 10) / 10} frames per second.`} value={SPEEDS.includes(speed) ? speed : 1}
        onChange={(event) => { setSpeed(Number(event.target.value)); event.target.blur(); }}>
        {SPEEDS.map(value => <option key={value} value={value}>{value}×</option>)}
      </select>
      <input aria-label="Frame number" type="number" min={0} max={last} value={frameIndex} onChange={(e) => { const value = Math.round(Number(e.target.value)); if (Number.isFinite(value)) setFrameIndex(Math.min(last, Math.max(0, value))); }} />
      <span>/ {last}</span>
    </div>
  );
}
