import { Repeat, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useAnnotationStore } from "../store/annotationStore";
import { isRunning, memoryText, planNext, startPropagation, stopPropagation, useObjectWork, usePropagationStore, type Direction, type PropagationOptions } from "../store/propagationStore";
import type { PropagatePlan } from "../api/sam";
import { useProjectStore } from "../store/projectStore";
import { useTrackStore } from "../store/trackStore";
import HelpTip from "./HelpTip";

export default function PropagateBar() {
  const project = useProjectStore((state) => state.project);
  const sessionId = useAnnotationStore((state) => state.sessionId);
  const linked = useAnnotationStore((state) => state.sessionObjectIds);
  const objects = useProjectStore((state) => state.objects);
  const tracked = linked.filter(id => objects.some(object => object.objectId === id));  // deleting masks can delete an object
  const tracks = useTrackStore((state) => state.tracks);
  const { run, stopping, frame, done, total, message, alert, speed, next } = usePropagationStore();
  const work = Object.values(useObjectWork() ?? {});
  const count = (state: string) => work.filter(item => item.state === state).length;
  const last = Math.max(0, (project?.frameCount ?? 1) - 1);
  const [direction, setDirection] = useState<Direction>(() => { try { return (localStorage.getItem("propagateDirection") as Direction) || "forward"; } catch { return "forward"; } });
  const [start, setStart] = useState(0);
  const [end, setEnd] = useState(last);
  const [redo, setRedo] = useState(false);

  useEffect(() => { setStart(0); setEnd(last); setRedo(false); }, [project?.projectId, project?.activeVideoId, last]);
  useEffect(() => { try { localStorage.setItem("propagateDirection", direction); } catch { /* private mode */ } }, [direction]);

  const options = (include: (id: number) => boolean = () => true): PropagationOptions => ({ objectIds: tracked.filter(include),
    others: objects.map(object => object.objectId).filter(id => id > 0 && !tracked.includes(id) && include(id)),
    start: Math.min(start, end), end: Math.max(start, end), direction, redo });

  // The number on the button is what the run will do, so the server plans it again after every change that matters.
  const settings = JSON.stringify(options());
  useEffect(() => {
    if (run) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => void planNext(JSON.parse(settings), controller.signal), 150);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [Boolean(run), settings, tracks, sessionId, project?.projectId, project?.activeVideoId]);

  function toggle(onlySelected: boolean) {
    if (isRunning()) { void stopPropagation(); return; }
    const selected = useProjectStore.getState().selectedObjectId;
    void startPropagation(options((id) => !onlySelected || id === selected));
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
        : <button className={`propagate-go ${next?.total === 0 ? "command" : "primary"}`} title={`${describe(next, redo)} (G). Shift+G: only the selected object.`} disabled={!sessionId || tracked.length === 0} onClick={() => toggle(false)}><Repeat size={14} /> Propagate{next ? ` ${next.object_ids.length}` : ""}</button>}
      {run ? <div className="propagate-progress">
        <progress value={total ? done : undefined} max={total || undefined} />
        <span>{total ? `${Math.min(100, Math.floor(100 * done / total))}% · frame ${frame}` : ""}{elsewhere ? ` · ${run.label}` : ""}</span>
        {work.length > 0 && <span className="propagate-work" title="Objects in this run. The rows below show which ones: the bright ones are being tracked, a ring is waiting, a check mark is finished.">
          <b>{count("now")} tracking</b>{count("waiting") > 0 && <> · {count("waiting")} waiting</>}{count("done") > 0 && <> · {count("done")} done</>}</span>}
        {speed && <span className="propagate-speed" title="Speed over the last seconds, and memory in use now on the GPU and in the pod. The record is in performance.csv in the labels folder.">{[...(speed.fps_now ? [`${speed.fps_now.toFixed(1)} fps`] : []), memoryText(speed).trim()].filter(Boolean).join(" · ")}</span>}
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
      {run && speed?.warning && <span className="propagate-message alert" title={`${speed.warning} Propagate stops by itself before it is full, and keeps what is done.`}>{speed.warning}</span>}
      {message && <span className={`propagate-message ${alert ? "alert" : ""}`} title={message}>{message}</span>}
    </div>
  );
}

function describe(next: PropagatePlan | undefined, redo: boolean): string {
  if (!next) return "Track every object through the frames where its mask is missing or out of date";
  if (!next.total) return "Nothing is missing with this direction and range. Tick Redo to track again where masks exist";
  const names = next.object_ids.slice(0, 12).map(id => `#${id}`).join(", ") + (next.object_ids.length > 12 ? "…" : "");
  return `${redo ? "Track again" : "Track what is missing or out of date"}: ${names}, ${next.total} frames`;
}
