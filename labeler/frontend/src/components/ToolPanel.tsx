import { isCurrentProject } from "../utils/project";
import { ListPlus, Sparkles, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { getHealth } from "../api/health";
import { getProject } from "../api/project";
import { segmentFrame, startSession } from "../api/sam";
import type { BoxPrompt, PointPrompt } from "../types/annotation";
import { invalidateFrameAnnotations } from "../api/annotation";
import { useAnnotationStore } from "../store/annotationStore";
import HelpTip from "./HelpTip";
import { useProjectStore } from "../store/projectStore";

export default function ToolPanel() {
  const { project, objects, selectedObjectId } = useProjectStore();
  const state = useAnnotationStore();
  const selectedObject = objects.find((obj) => obj.objectId === selectedObjectId);
  const [busy, setBusy] = useState<"segment" | null>(null);
  const [message, setMessage] = useState("");
  const boxRowRef = useRef<HTMLDivElement>(null);
  const pointRowRefs = useRef(new Map<number, HTMLDivElement>());
  const statusMessage = message || state.manualMessage;
  const [perPoint, setPerPoint] = useState(() => { try { return localStorage.getItem("perPointInstances") === "1"; } catch { return false; } });
  const [newClass, setNewClass] = useState(() => { try { return localStorage.getItem("newObjectClass") ?? ""; } catch { return ""; } });
  useEffect(() => { try { localStorage.setItem("perPointInstances", perPoint ? "1" : "0"); localStorage.setItem("newObjectClass", newClass); } catch { /* private mode */ } }, [perPoint, newClass]);
  const queuedHere = state.promptQueue.filter((item) => item.frameIndex === state.frameIndex);
  const pendingCount = queuedHere.length + (state.box || state.points.length > 0 || state.textPrompt ? 1 : 0);
  const current = activePromptPayload(state);
  const concept = (current.points.length === 0 && Boolean(current.box || current.text)) || queuedHere.some((item) => Boolean(item.box) && item.points.length === 0);

  useEffect(() => setMessage(""), [project?.projectId, project?.activeVideoId]);

  useEffect(() => {
    function onFocusPromptRow(event: Event) {
      const detail = (event as CustomEvent<{ type: "box" | "point"; index?: number }>).detail;
      if (!detail) return;
      const row = detail.type === "box" ? boxRowRef.current : pointRowRefs.current.get(detail.index ?? -1);
      row?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    window.addEventListener("focus-prompt-row", onFocusPromptRow);
    return () => window.removeEventListener("focus-prompt-row", onFocusPromptRow);
  }, []);

  const segmentRef = useRef<() => void>(() => undefined);
  segmentRef.current = () => { if (busy === null) void onSegment(); };
  useEffect(() => {
    const run = () => segmentRef.current();
    const queue = () => queueRef.current();
    window.addEventListener("hotkey:segment", run);
    window.addEventListener("hotkey:queue", queue);
    return () => { window.removeEventListener("hotkey:segment", run); window.removeEventListener("hotkey:queue", queue); };
  }, []);
  const queueRef = useRef<() => void>(() => undefined);
  queueRef.current = () => onQueue();

  async function ensureSession(projectId: string, videoId?: string): Promise<string | undefined> {
    const current = useAnnotationStore.getState();
    if (current.sessionId) return current.sessionId;
    setMessage("Starting SAM session…");
    const session = await startSession(projectId, videoId);
    if (!isCurrentProject(projectId, videoId)) throw new Error("The video changed while the session was starting.");
    const store = useAnnotationStore.getState();
    store.setSession(session.session_id, session.backend);
    store.resetSessionObjects();
    store.addSessionObjectIds(session.object_ids);
    store.setSamDevice(session.device);
    window.dispatchEvent(new CustomEvent("hotkey:message", { detail: session.fallback_error ?? `Session ready: ${session.backend} on ${session.device}` }));
    return session.session_id;
  }

  function onQueue() {
    const current = useAnnotationStore.getState();
    if (!current.box && current.points.length === 0 && !current.textPrompt.trim()) {
      setMessage("Mark a point or box first, then add it to the batch (B).");
      return;
    }
    current.enqueueCurrentPrompt(undefined, newClass.trim() || undefined);
    useProjectStore.getState().setSelectedObjectId(undefined);
    setMessage("Added to the batch as a new object. Mark the next one, then Segment (Enter) does them all.");
  }

  async function onSegment() {
    if (!project) return;
    const projectId = project.projectId;
    const videoId = project.activeVideoId;
    const current = useAnnotationStore.getState();
    const frameIndex = current.frameIndex;
    const queued = current.promptQueue.filter((item) => item.frameIndex === frameIndex);
    const hasCurrent = Boolean(current.box || current.points.length > 0 || current.textPrompt.trim());
    if (!hasCurrent && queued.length === 0) {
      setMessage("Add a box, point, or text prompt before segmenting.");
      return;
    }
    const className = newClass.trim() || undefined;
    const items: SegmentItem[] = [];
    for (const item of queued) {
      items.push(...expand({ objectId: undefined, category: item.category ?? className, box: item.box, points: item.points,
        text: item.points.length ? undefined : item.textPrompt.trim() || undefined }, perPoint));
    }
    if (hasCurrent) {
      const objectId = items.length ? undefined : selectedObjectId;  // batches always make new objects
      const prompt = activePromptPayload(current, objectId, objectId !== undefined ? selectedObject?.category : className);
      items.push(...expand({ ...prompt, text: prompt.points.length ? undefined : prompt.text }, perPoint));
    }
    // text / box prompts restart SAM tracking (SAM 3.1), so they go first and only one per pass
    const concept = items.filter((item) => item.points.length === 0);
    if (concept.length > 1) {
      setMessage("Only one text or box prompt per pass: SAM 3.1 restarts tracking for each. Use points for individual objects.");
      return;
    }
    items.sort((left, right) => Number(right.points.length === 0) - Number(left.points.length === 0));

    setBusy("segment");
    try {
      const sessionId = await ensureSession(projectId, videoId);
      let sessionIds = new Set(useAnnotationStore.getState().sessionObjectIds);
      let lastObjectId: number | undefined;
      let created = 0;
      let reset = false;
      const failures: string[] = [];
      for (const [index, item] of items.entries()) {
        setMessage(items.length > 1 ? `Segmenting ${index + 1} / ${items.length}…` : "Segmenting current frame...");
        try {
          const response = await segmentFrame(projectId, {
            session_id: sessionId, frame_index: frameIndex, object_id: item.objectId,
            category: item.text ? undefined : item.category, box: item.box, points: item.points, text: item.text
          }, videoId);
          const ids = Object.keys(response.objects ?? {}).map(Number);
          if (!ids.length) { failures.push(`#${index + 1}: no mask`); continue; }
          if (response.session_reset) { sessionIds = new Set(ids); reset = true; } else ids.forEach((id) => sessionIds.add(id));
          lastObjectId = ids[ids.length - 1];
          created += ids.length;
        } catch (error) {
          failures.push(`#${index + 1}: ${errorMessage(error)}`);
        }
        if (!isCurrentProject(projectId, videoId)) return;
      }
      const fresh = await getProject(projectId, videoId);
      if (!isCurrentProject(projectId, videoId)) return;
      const projectStore = useProjectStore.getState();
      projectStore.setObjects(Object.values(fresh.annotations.objects).map((obj: any) => ({ // eslint-disable-line @typescript-eslint/no-explicit-any
        objectId: obj.object_id, trackId: obj.track_id, category: obj.category, color: obj.color,
        visible: obj.visible, locked: obj.locked, createdFrame: obj.created_frame
      })));
      if (lastObjectId !== undefined) projectStore.setSelectedObjectId(lastObjectId);
      invalidateFrameAnnotations(projectId, frameIndex, videoId);
      const store = useAnnotationStore.getState();
      store.setAnnotatedFrames(fresh.annotations.annotated_frames ?? Object.keys(fresh.annotations.frames ?? {}).map(Number));
      useAnnotationStore.setState({ sessionObjectIds: [...sessionIds] });
      if (failures.length < items.length) { store.clearPrompts(); store.clearPromptQueueForFrame(frameIndex); }
      store.refreshOverlay();
      window.dispatchEvent(new Event("video-stats-changed"));
      getHealth().then((health) => useAnnotationStore.getState().setBackend(health.sam_backend)).catch(() => undefined);
      const parts = [created ? `Saved ${created} object${created === 1 ? "" : "s"}.` : "No masks saved."];
      if (reset) parts.push("Text/box prompts restart SAM tracking: objects added before keep their labels but won't propagate again unless re-added with points.");
      if (failures.length) parts.push(`Failed: ${failures.join("; ")}`);
      setMessage(parts.join(" "));
    } catch (error) {
      if (!isCurrentProject(projectId, videoId)) return;
      const health = await getHealth().catch(() => null);
      if (health) useAnnotationStore.getState().setBackend(health.sam_backend);
      setMessage(errorMessage(error));
    } finally {
      setBusy(null);
    }
  }

  return (
    <section className="panel tool-panel">
      <div className="panel-title">Tools<HelpTip title="How SAM 3.1 prompts work">
        <ul>
          <li><b>Points (W / E)</b> add or fix <i>one</i> object. With an object selected they refine it; with none selected (N) they make a new one. It is tracked together with everything already tracked.</li>
          <li><b>Text (T) or box (Q)</b> means "find every one of these". SAM returns all matches as new objects (a box can match more than the boxed one) and <b>restarts its tracking</b>.</li>
          <li>After a restart, earlier objects keep their masks and labels but <b>won't propagate again</b> unless you re-add them with points.</li>
          <li>So label one class at a time: text "person", Propagate, then text "car", Propagate. Points added after a text prompt are tracked along with it.</li>
          <li><b>Negative points</b> cut areas out of the mask.</li>
          <li><b>Class for new objects</b> is only the label in exports; SAM ignores it. A text prompt names its objects after the text.</li>
          <li><b>Add to batch (B)</b> keeps the current prompt and lets you mark the next object; Segment runs them all. Only one text or box fits in a batch.</li>
          <li><b>Each positive point = new object</b>: one click per instance; negative points apply to all of them.</li>
        </ul>
      </HelpTip></div>
      {concept && state.sessionObjectIds.length > 0 && <div className="inline-note">
        This {current.points.length === 0 && current.box ? "box" : "text"} prompt restarts SAM tracking. {state.sessionObjectIds.length === 1 ? "The object tracked now keeps its masks but stops propagating." : `The ${state.sessionObjectIds.length} objects tracked now keep their masks but stop propagating.`} Use points to add to what is tracked.
      </div>}
      <div className="prompt-list">
        <div className="prompt-list-title">
          <span>Current Frame Prompts</span>
          {(state.box || state.points.length > 0 || state.textPrompt) && (
            <button title="Clear all prompts (Esc)" onClick={() => state.clearPrompts()}><Trash2 size={15} /></button>
          )}
        </div>
        <div className="prompt-scroll-list">
          {state.box && (
            <div
              ref={boxRowRef}
              className={`prompt-row ${state.selectedPrompt?.type === "box" ? "selected" : ""}`}
              onClick={() => {
                state.selectPrompt({ type: "box" });
                focusPrompt((state.box![0] + state.box![2]) / 2, (state.box![1] + state.box![3]) / 2);
              }}
            >
              <span>Box [{state.box.map((value) => Math.round(value)).join(", ")}]</span>
              <button title="Delete box prompt" onClick={(event) => { event.stopPropagation(); state.clearBox(); }}><X size={15} /></button>
            </div>
          )}
          {state.points.map((point, index) => (
            <div
              ref={(node) => {
                if (node) pointRowRefs.current.set(index, node);
                else pointRowRefs.current.delete(index);
              }}
              className={`prompt-row ${state.selectedPrompt?.type === "point" && state.selectedPrompt.index === index ? "selected" : ""}`}
              key={`${point.x}-${point.y}-${index}`}
              onClick={() => {
                state.selectPrompt({ type: "point", index });
                focusPrompt(point.x, point.y);
              }}
            >
              <span>{point.label === 1 ? "Positive" : "Negative"} point [{Math.round(point.x)}, {Math.round(point.y)}]</span>
              <button title="Delete point prompt" onClick={(event) => { event.stopPropagation(); state.removePoint(index); }}><X size={15} /></button>
            </div>
          ))}
          {state.textPrompt && (
            <div className="prompt-row">
              <span>Text "{state.textPrompt}"</span>
              <button title="Delete text prompt" onClick={(event) => { event.stopPropagation(); state.setTextPrompt(""); }}><X size={15} /></button>
            </div>
          )}
          {queuedHere.map((item, index) => (
            <div className="prompt-row" key={item.id} title="Queued: segmented together with the current prompt">
              <span>Batch #{index + 1}: {item.box ? "box" : `${item.points.length} point${item.points.length === 1 ? "" : "s"}`}{item.category ? ` · ${item.category}` : ""}</span>
              <button title="Remove from batch" onClick={(event) => { event.stopPropagation(); state.removeQueuedPrompt(item.id); }}><X size={15} /></button>
            </div>
          ))}
          {!state.box && state.points.length === 0 && !state.textPrompt && queuedHere.length === 0 && <span className="empty-prompts">No pending prompts</span>}
        </div>
      </div>
      <label style={{ display: "grid", gap: 3, fontSize: 12 }} title="Label given to objects created by points or boxes (SAM does not use it; it is the class name in exports)">
        <span>Class for new objects</span>
        <input className="text-input" value={newClass} placeholder="e.g. person (blank = object N)" onChange={(event) => setNewClass(event.target.value)} />
      </label>
      <label style={{ display: "flex", gap: 6, alignItems: "center", fontSize: 12, fontWeight: 400 }} title="With several positive points, each one becomes its own object of this class (negative points apply to all)">
        <input type="checkbox" checked={perPoint} onChange={(event) => setPerPoint(event.target.checked)} /> Each positive point = new object
      </label>
      <button className="command" title="Keep this prompt as a new object and mark the next one; Segment does them all in one go (B)" disabled={!project || busy !== null} onClick={onQueue}><ListPlus size={17} /> Add to batch (B)</button>
      <button className="primary" title="Segment Frame (Enter)" disabled={!project || busy !== null} onClick={onSegment}><Sparkles size={18} /> {busy === "segment" ? "Segmenting..." : pendingCount > 1 ? `Segment ${pendingCount} prompts` : "Segment Frame"}</button>
      {statusMessage && <span className="status-line">{statusMessage}</span>}
    </section>
  );
}

function activePromptPayload(state: ReturnType<typeof useAnnotationStore.getState>, objectId?: number, category?: string) {
  if (state.selectedPrompt?.type === "box" && state.box) {
    return { objectId, category, box: state.box, points: [], text: state.textPrompt.trim() || undefined };
  }
  if (state.selectedPrompt?.type === "point" && state.points.length > 0) {
    return { objectId, category, box: undefined, points: state.points, text: undefined };
  }
  if (state.points.length > 0) {
    return { objectId, category, box: undefined, points: state.points, text: undefined };
  }
  if (state.box) {
    return { objectId, category, box: state.box, points: [], text: state.textPrompt.trim() || undefined };
  }
  return { objectId, category, box: undefined, points: [], text: state.textPrompt.trim() || undefined };
}

function focusPrompt(x: number, y: number) {
  window.dispatchEvent(new CustomEvent("focus-video-prompt", { detail: { x, y } }));
}

function errorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === "string") return detail;
    return error.message;
  }
  if (error instanceof Error) return error.message;
  return "Request failed.";
}

type SegmentItem = { objectId?: number; category?: string; box?: BoxPrompt; points: PointPrompt[]; text?: string };

// "Each positive point = new object": split a multi-point prompt into one request per positive point
function expand(item: SegmentItem, perPoint: boolean): SegmentItem[] {
  if (!perPoint || item.objectId !== undefined || item.points.length < 2) return [item];
  const positives = item.points.filter((point) => point.label === 1);
  const negatives = item.points.filter((point) => point.label !== 1);
  if (positives.length < 2) return [item];
  return positives.map((point) => ({ ...item, points: [point, ...negatives] }));
}
