import { Repeat, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useAnnotationStore } from "../store/annotationStore";
import { isRunning, memoryText, startPropagation, stopPropagation, usePropagationStore, type Direction } from "../store/propagationStore";
import { useProjectStore } from "../store/projectStore";
import { countFrames, useTrackStore } from "../store/trackStore";
import HelpTip from "./HelpTip";

export default function PropagateBar() {
  const project = useProjectStore((state) => state.project);
  const sessionId = useAnnotationStore((state) => state.sessionId);
  const linked = useAnnotationStore((state) => state.sessionObjectIds);
  const objects = useProjectStore((state) => state.objects);
  const tracked = linked.filter(id => objects.some(object => object.objectId === id));  // deleting masks can delete an object
  const { run, stopping, frame, done, total, message, speed } = usePropagationStore();
  const last = Math.max(0, (project?.frameCount ?? 1) - 1);
  const [direction, setDirection] = useState<Direction>(() => { try { return (localStorage.getItem("propagateDirection") as Direction) || "forward"; } catch { return "forward"; } });
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(last);
  const [redo, setRedo] = useState(false);

  useEffect(() => { setStart(0); setEnd(last); setRedo(false); }, [project?.projectId, project?.activeVideoId, last]);
  useEffect(() => { try { localStorage.setItem("propagateDirection", direction); } catch { /* private mode */ } }, [direction]);

  function toggle(onlySelected: boolean) {
    if (isRunning()) { void stopPropagation(); return; }
    const selected = useProjectStore.getState().selectedObjectId;
    const ids = tracked.filter(id => !onlySelected || id === selected);
    const tracks = useTrackStore.getState().tracks;
    const left = objects.filter(({ objectId }) => objectId > 0 && !tracked.includes(objectId) && (!onlySelected || objectId === selected)
      && countFrames(tracks[objectId]?.masks) + countFrames(tracks[objectId]?.empty) + countFrames(tracks[objectId]?.absent) - countFrames(tracks[objectId]?.stale) <= last).map(({ objectId }) => objectId);
    void startPropagation({ objectIds: ids, untracked: left, start: Math.min(start, end), end: Math.max(start, end), direction, redo });
    setRedo(false);
  }
  const toggleRef = useRef(toggle);
  toggleRef.current = toggle;
  useEffect(() => {
    const onKey = (event: Event) => toggleRef.current(Boolean((event as CustomEvent).detail));
    window.addEventListener("hotkey:propagate", onKey);
    return () => window.removeEventListener("hotkey:propagate", onKey);
  }, []);

  const elsewhere = run && (run.projectId !== project?.projectId || run.videoId !== project?.activeVideoId);
  const number = (value: string) => Math.max(0, Math.min(last, Math.round(Number(value)) || 0));

  return (
    <div className="propagate-bar">
      {run
        ? <button className="command danger" title="Stop (G). Everything done so far is kept." disabled={stopping} onClick={() => void stopPropagation()}><Square size={14} /> {stopping ? "Stopping…" : "Stop"}</button>
        : <button className="primary" title="Track every tracked object through the frames it has no mask on (G). Shift+G: only the selected object." disabled={!sessionId || tracked.length === 0} onClick={() => toggle(false)}><Repeat size={14} /> Propagate{tracked.length ? ` ${tracked.length}` : ""}</button>}
      {run ? <div className="propagate-progress">
        <progress value={total ? done : undefined} max={total || undefined} />
        <span>{total ? `${Math.min(100, Math.floor(100 * done / total))}% · frame ${frame}` : ""}{elsewhere ? ` · ${run.label}` : ""}</span>
        {speed && <span className="propagate-speed" title="Speed over the last seconds, and memory in use now on the GPU and in the pod. The record is in performance.csv in the labels folder.">{(speed.fps_now ?? 0).toFixed(1)} fps ·{memoryText(speed)}</span>}
      </div> : <>
        <select aria-label="Direction" value={direction} onChange={(event) => setDirection(event.target.value as Direction)}>
          <option value="forward">Forward</option>
          <option value="backward">Backward</option>
          <option value="bidirectional">Both ways</option>
        </select>
        <label>From <input type="number" min={0} max={last} value={start} onChange={(event) => setStart(number(event.target.value))} /></label>
        <label>to <input type="number" min={0} max={last} value={end} onChange={(event) => setEnd(number(event.target.value))} /></label>
        <label title="Track again even where masks exist. Frames you clicked on, drew or locked are kept."><input type="checkbox" checked={redo} onChange={(event) => setRedo(event.target.checked)} /> Redo</label>
      </>}
      <HelpTip topic="propagate" title="Propagate" />
      {message && <span className="propagate-message" title={message}>{message}</span>}
    </div>
  );
}
