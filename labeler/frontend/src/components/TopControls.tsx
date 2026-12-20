import { isCurrentProject } from "../utils/project";
import { BoxSelect, CircleMinus, CirclePlus, MousePointer2, PencilLine, Play, RectangleHorizontal, RotateCcw, Power } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { getHealth } from "../api/health";
import { getVideoSession, resetSession, startSession, closeSession, getGPUResources } from "../api/sam";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import HelpTip from "./HelpTip";

export default function TopControls() {
  const { project } = useProjectStore();
  const state = useAnnotationStore();
  const [busy, setBusy] = useState<"session" | "reset" | "release" | null>(null);
  const [message, setMessage] = useState("");
  const [autoStart, setAutoStart] = useState(() => { try { return localStorage.getItem("autoStartSession") !== "0"; } catch { return true; } });
  const autoStartRef = useRef(autoStart);
  autoStartRef.current = autoStart;
  useEffect(() => { try { localStorage.setItem("autoStartSession", autoStart ? "1" : "0"); } catch { /* private mode */ } }, [autoStart]);
  useEffect(() => {
    const show = (event: Event) => setMessage(String((event as CustomEvent).detail ?? ""));
    window.addEventListener("hotkey:message", show);
    return () => window.removeEventListener("hotkey:message", show);
  }, []);
  const [resources, setResources] = useState<{ pool: boolean; free: number } | null>(null);

  useEffect(() => {
    let active = true;
    const refresh = () => getGPUResources().then(value => { if (active) setResources(value); }).catch(() => {});
    refresh();
    const timer = window.setInterval(refresh, 15000);
    window.addEventListener("sam-resources-changed", refresh);
    return () => { active = false; window.clearInterval(timer); window.removeEventListener("sam-resources-changed", refresh); };
  }, []);

  useEffect(() => {
    let active = true;
    const refresh = () => getHealth().then(health => {
      if (!active) return;
      const store = useAnnotationStore.getState();
      if (!store.sessionId) {
        store.setBackend(health.sam_backend);
        store.setSamDevice(health.sam_device);
      }
      if (health.sam_fallback_error) setMessage(health.sam_fallback_error);
    }).catch(() => { if (active && !useAnnotationStore.getState().sessionId) useAnnotationStore.getState().setBackend("unreachable"); });
    void refresh();
    window.addEventListener("sam-resources-changed", refresh);
    return () => { active = false; window.removeEventListener("sam-resources-changed", refresh); };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const annotation = useAnnotationStore.getState();
    annotation.clearSession();
    setMessage("");
    if (!project) return;
    const current = project;
    let autoTimer: number | undefined;
    getVideoSession(current.projectId, current.activeVideoId, controller.signal).then(result => {
      if (controller.signal.aborted || !isCurrentProject(current.projectId, current.activeVideoId)) return;
      if (result.session) {
        const store = useAnnotationStore.getState();
        if (store.sessionId && store.sessionId !== result.session.session_id) return;
        store.setSession(result.session.session_id, result.backend);
        store.addSessionObjectIds(result.session.object_ids);
        store.setSamDevice(result.device);
        setMessage("Restored this video’s session");
      } else if (autoStartRef.current && current.frameCount > 0) {
        // auto-start (debounced so flipping through videos does not load SAM for each one)
        autoTimer = window.setTimeout(() => {
          if (!controller.signal.aborted && isCurrentProject(current.projectId, current.activeVideoId) && !useAnnotationStore.getState().sessionId) void onSession();
        }, 1500);
      }
    }).catch(error => {
      if (!controller.signal.aborted && isCurrentProject(current.projectId, current.activeVideoId)) setMessage(errorMessage(error));
    });
    return () => { controller.abort(); window.clearTimeout(autoTimer); };
  }, [project?.projectId, project?.activeVideoId]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!project) return;
    let active = true;
    const timer = window.setInterval(async () => {
      const expected = useAnnotationStore.getState().sessionId;
      if (!expected) return;
      try {
        const result = await getVideoSession(project.projectId, project.activeVideoId);
        if (!active || !isCurrentProject(project.projectId, project.activeVideoId) || useAnnotationStore.getState().sessionId !== expected) return;
        if (result.session?.session_id !== expected) {
          useAnnotationStore.getState().clearSession();
          setMessage("Session released; click Start Session to get a GPU again.");
        }
      } catch { /* Keep the session display during temporary network failures. */ }
    }, 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, [project?.projectId, project?.activeVideoId]);

  async function onSession() {
    if (!project) return;
    setBusy("session");
    setMessage("Loading SAM session...");
    try {
      const session = await startSession(project.projectId, project.activeVideoId);
      if (!isCurrentProject(project.projectId, project.activeVideoId)) return;
      state.setSession(session.session_id, session.backend);
      state.resetSessionObjects();
      state.addSessionObjectIds(session.object_ids);
      state.setSamDevice(session.device);
      setMessage(session.fallback_error ?? `Session ready: ${session.backend} on ${session.device}`);
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy(null);
    }
  }

  async function onResetSession() {
    if (!project || !state.sessionId) return;
    const confirmed = window.confirm("Reset the current SAM session? Project objects and annotations will be kept, but tracked objects and session prompts will be cleared.");
    if (!confirmed) return;
    setBusy("reset");
    setMessage("Resetting SAM session...");
    try {
      await resetSession(project.projectId, state.sessionId, project.activeVideoId);
      if (!isCurrentProject(project.projectId, project.activeVideoId)) return;
      state.resetSessionObjects();
      setMessage("Session reset. Existing annotations are kept; add prompts again to track objects.");
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy(null);
    }
  }

  async function onRelease() {
    if (!project || !state.sessionId) return;
    setBusy("release");
    try {
      await closeSession(project.projectId, state.sessionId);
      if (isCurrentProject(project.projectId, project.activeVideoId)) {
        state.clearSession();
        setMessage("Session closed, GPU released; saved annotations are kept.");
      }
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy(null);
    }
  }

  return (
    <header className="top-controls">
      <div className="segmented top-prompt-tools">
        <button className={state.tool === "view" ? "active" : ""} onClick={() => state.setTool("view")} title="Edit annotations (V)"><MousePointer2 size={18} /></button>
        <button className={state.tool === "box" ? "active" : ""} onClick={() => state.setTool("box")} title="Box prompt (Q)"><BoxSelect size={18} /></button>
        <button className={state.tool === "point-positive" ? "active" : ""} onClick={() => state.setTool("point-positive")} title="Positive point (W)"><CirclePlus size={18} /></button>
        <button className={state.tool === "point-negative" ? "active" : ""} onClick={() => state.setTool("point-negative")} title="Negative point (E)"><CircleMinus size={18} /></button>
        <button className={state.tool === "manual-bbox" ? "active" : ""} onClick={() => state.setTool("manual-bbox")} title="Manual bbox mask (R)"><RectangleHorizontal size={18} /></button>
        <button className={state.tool === "manual-polygon" ? "active" : ""} onClick={() => state.setTool("manual-polygon")} title="Manual polygon mask (P)"><PencilLine size={18} /></button>
      </div>
      <input className="text-input top-text-prompt" value={state.textPrompt} onChange={(e) => state.setTextPrompt(e.target.value)} placeholder="text prompt (T)"
        onKeyDown={(e) => {
          if (e.key === "Enter") { e.preventDefault(); window.dispatchEvent(new CustomEvent("hotkey:segment")); }
          else if (e.key === "Escape") { e.preventDefault(); e.currentTarget.blur(); }
        }} />
      <div className="top-session-actions">
        <button className="command top-session" disabled={!project || busy !== null} onClick={onSession}>
          <Play size={18} /> {busy === "session" ? "Starting..." : "Start Session"}
        </button>
        <label className="top-session" title="Start a SAM session automatically when a video opens (Segment also starts one when needed)" style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 12, whiteSpace: "nowrap" }}>
          <input type="checkbox" checked={autoStart} onChange={(event) => setAutoStart(event.target.checked)} /> Auto
        <HelpTip title="SAM sessions">
          <ul>
            <li>A session is SAM's working memory for one video. It holds the GPU while open.</li>
            <li><b>Auto</b> starts one about 1.5 s after a video opens; Segment also starts one if none is running.</li>
            <li>A session left idle (10 min by default) is released automatically; you'll see a message, and the next Segment starts a fresh one.</li>
            <li><b>Reset</b> forgets all tracking: masks stay saved, but objects must be re-added (points or text) before they propagate again.</li>
            <li><b>Release GPU</b> closes the session; all annotations are kept.</li>
            <li>A text or box prompt also restarts tracking inside the session (see the ? next to Tools).</li>
          </ul>
        </HelpTip>
        </label>
        <button className="command top-session reset" disabled={!project || !state.sessionId || busy !== null} onClick={onResetSession} title="Reset current SAM session">
          <RotateCcw size={18} /> {busy === "reset" ? "Resetting..." : "Reset"}
        </button>
        <button className="command top-session" disabled={!project || !state.sessionId || busy !== null} onClick={onRelease} title="Close the session and release the GPU; saved annotations are kept">
          <Power size={18} /> {busy === "release" ? "Releasing..." : "Release GPU"}
        </button>
        <button className="command top-session" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts" onClick={() => window.dispatchEvent(new CustomEvent("hotkey:help"))} style={{ fontWeight: 800 }}>? Keys</button>
      </div>
      <div className="top-status" title={message}>
        <span>{formatBackendName(state.backend)} · {state.samDevice}{resources?.pool ? ` · Idle GPU ${resources.free}` : ""}</span>
        <span>Session: {state.sessionId ? state.sessionId.slice(0, 8) : "Not started"}</span>
        {message && <span>{message}</span>}
      </div>
    </header>
  );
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

function formatBackendName(backend: string): string {
  if (backend === "mock") return "Mock mode";
  if (backend === "sam3_multiplex_video") return "SAM3.1 multi-object video";
  if (backend === "sam3_video") return "SAM3 Video";
  if (backend === "unreachable") return "Backend not connected";
  return backend;
}
