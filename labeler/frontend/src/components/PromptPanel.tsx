import { isCurrentProject } from "../utils/project";
import { Repeat, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getProject } from "../api/project";
import ExportPanel from "./ExportPanel";
import HelpTip from "./HelpTip";
import { cancelPropagation, propagate } from "../api/sam";
import { invalidateFrameAnnotations, invalidateVideoAnnotations } from "../api/annotation";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";

interface PropagationRun {
  projectId: string;
  videoId?: string;
  sessionId: string;
  label: string;
  controller: AbortController;
}

export default function PromptPanel() {
  const { project } = useProjectStore();
  const state = useAnnotationStore();
  const [direction, setDirection] = useState<"forward" | "backward" | "bidirectional">("forward");
  const [startFrame, setStartFrame] = useState(0);
  const [endFrame, setEndFrame] = useState(0);
  const [propagating, setPropagating] = useState(false);
  const [propagationProgress, setPropagationProgress] = useState<{ frameIndex: number; completed: number; total: number } | null>(null);
  const [message, setMessage] = useState("");
  const activeRunRef = useRef<PropagationRun | null>(null);
  const [activeRun, setActiveRun] = useState<PropagationRun | null>(null);
  const [stopping, setStopping] = useState(false);

  // The end frame is reset only when the video changes; the start follows the current frame until the user edits it.
  const [startTouched, setStartTouched] = useState(false);
  useEffect(() => {
    if (!project) return;
    setStartTouched(false);
    setStartFrame(useAnnotationStore.getState().frameIndex);
    setEndFrame(project.frameCount > 0 ? project.frameCount - 1 : 0);
  }, [project?.projectId, project?.activeVideoId, project?.frameCount]);
  useEffect(() => {
    if (!startTouched) setStartFrame(state.frameIndex);
  }, [state.frameIndex, startTouched]);

  useEffect(() => () => {
    const run = activeRunRef.current;
    if (run) {
      void cancelPropagation(run.projectId, run.sessionId, run.videoId).catch(() => undefined);
      run.controller.abort();
    }
  }, []);

  async function onPropagate() {
    if (!project || !state.sessionId || state.sessionObjectIds.length === 0 || activeRunRef.current) return;
    const start = direction === "backward" ? Math.max(startFrame, endFrame) : Math.min(startFrame, endFrame);
    const end = direction === "backward" ? Math.min(startFrame, endFrame) : Math.max(startFrame, endFrame);
    const video = project.videos.find(item => item.videoId === project.activeVideoId);
    const run: PropagationRun = { projectId: project.projectId, videoId: project.activeVideoId,
      sessionId: state.sessionId, label: video?.name ?? project.name, controller: new AbortController() };
    activeRunRef.current = run;
    setActiveRun(run);
    const totalFrames = Math.abs(end - start) + 1;
    const completedFrames = new Set<number>();
    setPropagating(true);
    setStopping(false);
    setPropagationProgress({ frameIndex: start, completed: 0, total: totalFrames });
    setMessage("Propagating...");
    try {
      const result = await propagate(run.projectId, {
        session_id: run.sessionId, object_ids: [...state.sessionObjectIds],
        start_frame: start, end_frame: end, direction, mode: "auto"
      }, run.videoId, {
        signal: run.controller.signal,
        onProgress: (frameIndex) => {
          if (activeRunRef.current !== run) return;
          completedFrames.add(frameIndex);
          setPropagationProgress({ frameIndex, completed: Math.min(completedFrames.size, totalFrames), total: totalFrames });
        },
        onFrame: (frame) => {
          if (activeRunRef.current !== run) return;
          const frameIndex = Number(frame.frame_index);
          completedFrames.add(frameIndex);
          setPropagationProgress({ frameIndex, completed: Math.min(completedFrames.size, totalFrames), total: totalFrames });
          invalidateFrameAnnotations(run.projectId, frameIndex, run.videoId);
          if (isCurrentProject(run.projectId, run.videoId)) {
            const annotationState = useAnnotationStore.getState();
            annotationState.addAnnotatedFrame(frameIndex);
            if (annotationState.frameIndex === frameIndex) annotationState.refreshOverlay();
          }
        }
      }).finally(() => invalidateVideoAnnotations(run.projectId, run.videoId));
      if (isCurrentProject(run.projectId, run.videoId)) {
        const fresh = await getProject(run.projectId, run.videoId);
        if (isCurrentProject(run.projectId, run.videoId)) {
          state.setAnnotatedFrames(fresh.annotations.annotated_frames ?? Object.keys(fresh.annotations.frames ?? {}).map(Number));
          useProjectStore.getState().setObjects(Object.values(fresh.annotations.objects ?? {}).map((obj: any) => ({ // eslint-disable-line @typescript-eslint/no-explicit-any
            objectId: obj.object_id, trackId: obj.track_id, category: obj.category, color: obj.color,
            visible: obj.visible, locked: obj.locked, createdFrame: obj.created_frame })));
          state.refreshOverlay();
        }
      }
      window.dispatchEvent(new Event("video-stats-changed"));
      setMessage(result.cancelled ? "Propagation stopped." : "Propagation finished.");
    } catch (error) {
      if (isAbortError(error)) {
        if (isCurrentProject(run.projectId, run.videoId)) {
          const fresh = await getProject(run.projectId, run.videoId).catch(() => null);
          if (fresh && isCurrentProject(run.projectId, run.videoId)) {
            state.setAnnotatedFrames(fresh.annotations.annotated_frames ?? Object.keys(fresh.annotations.frames ?? {}).map(Number));
            state.refreshOverlay();
          }
        }
        setMessage("Propagation stopped.");
      } else {
        setMessage(error instanceof Error ? error.message : "Propagation failed.");
      }
    } finally {
      if (activeRunRef.current === run) {
        activeRunRef.current = null;
        setActiveRun(null);
        setPropagating(false);
        setStopping(false);
        setPropagationProgress(null);
      }
    }
  }

  const propagateRef = useRef<() => void>(() => undefined);
  propagateRef.current = () => { if (activeRunRef.current) void onCancelPropagation(); else void onPropagate(); };
  useEffect(() => {
    const run = () => propagateRef.current();
    window.addEventListener("hotkey:propagate", run);
    return () => window.removeEventListener("hotkey:propagate", run);
  }, []);

  async function onCancelPropagation() {
    const run = activeRunRef.current;
    if (!run || stopping) return;
    setStopping(true);
    setMessage("Stopping propagation...");
    try {
      const response = await cancelPropagation(run.projectId, run.sessionId, run.videoId);
      if (!response.cancelled) run.controller.abort();
    } catch {
      // Disconnecting also cancels the server stream when the stop request fails.
      run.controller.abort();
    }
  }


  // SAM 3.1 caches one bool mask (video width x height) per tracked object per propagated frame on the GPU
  const passFrames = Math.abs(endFrame - startFrame) + 1;
  const passGb = project ? passFrames * state.sessionObjectIds.length * project.width * project.height / 1e9 : 0;

  return (
    <section className="panel">
      <div className="panel-title">Actions<HelpTip title="How propagation works">
        <ul>
          <li>Propagate tracks the objects in the current SAM session (the number on the button, marked <i>tracked</i> under Objects) from the start frame to the end frame. The start frame follows the current frame until you edit it.</li>
          <li>After a text prompt SAM keeps looking on every frame, so new matches can appear partway through as new objects.</li>
          <li>Each frame is saved as soon as it arrives; <b>Stop (G)</b> keeps everything done so far. Frames where nothing is found still move the bar.</li>
          <li><b>Fixing drift:</b> go to the bad frame, select the object, add points, Segment, then Propagate again from there.</li>
          <li><b>Long passes cost memory:</b> SAM keeps a full-size mask for every tracked object on every propagated frame in GPU memory (width × height bytes each, about 2 MB at 1080p). It is freed only by a text or box prompt, Reset or Release GPU. 2,700 frames × 5 objects at 1080p is about 27 GB.</li>
          <li>On a smaller GPU, propagate a few hundred frames at a time and check the result before going on.</li>
        </ul>
      </HelpTip></div>
      <div className="field-row">
        <input className="text-input" type="number" min={0} max={project?.frameCount ? project.frameCount - 1 : 0} value={startFrame} title="Start frame (follows the current frame until you edit it)" onChange={(e) => { setStartTouched(true); setStartFrame(Number(e.target.value)); }} />
        <input className="text-input" type="number" min={0} max={project?.frameCount ? project.frameCount - 1 : 0} value={endFrame} title="End frame" onChange={(e) => setEndFrame(Number(e.target.value))} />
      </div>
      <select className="text-input" value={direction} onChange={(e) => setDirection(e.target.value as "forward" | "backward" | "bidirectional")}>
        <option value="forward">forward</option>
        <option value="backward">backward</option>
        <option value="bidirectional">bidirectional</option>
      </select>
      {propagating ? (
        <button className="command danger" title="Stop Propagation (G)" disabled={stopping} onClick={onCancelPropagation}>
          <Square size={18} /> {stopping ? "Stopping..." : "Stop Propagation"}
        </button>
      ) : (
        <button className="command" title="Propagate (G)" disabled={!project || !state.sessionId || state.sessionObjectIds.length === 0} onClick={onPropagate}>
          <Repeat size={18} /> Propagate {state.sessionObjectIds.length > 0 ? `(${state.sessionObjectIds.length})` : ""}
        </button>
      )}
      {!propagating && passGb >= 4 && <div className="inline-note" title="SAM keeps a full-size mask per tracked object per propagated frame on the GPU until a text/box prompt, Reset or Release GPU">
        This pass may hold about {passGb.toFixed(0)} GB of GPU memory for SAM's masks ({passFrames} frames × {state.sessionObjectIds.length} object{state.sessionObjectIds.length === 1 ? "" : "s"}). Consider a shorter range.
      </div>}
      {activeRun && <span className="status-line" title={activeRun.label}>Propagating: {activeRun.label}</span>}
      {propagating && propagationProgress && (
        <div className="propagation-progress">
          <div className="propagation-progress-head">
            <span>Frame {propagationProgress.frameIndex}</span>
            <span>{propagationProgress.completed}/{propagationProgress.total}</span>
          </div>
          <progress value={propagationProgress.completed} max={propagationProgress.total} />
        </div>
      )}
      {message && <span className="status-line">{message}</span>}
      <span className="empty-prompts">
        {state.sessionId
          ? `${state.sessionObjectIds.length} current-session object${state.sessionObjectIds.length === 1 ? "" : "s"} can propagate`
          : "Start a SAM session, then segment objects before propagating"}
      </span>
      <ExportPanel />
    </section>
  );
}

function isAbortError(error: unknown) {
  return error instanceof DOMException && error.name === "AbortError";
}
