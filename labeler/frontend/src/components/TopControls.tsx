import { isCurrentProject } from "../utils/project";
import { BoxSelect, CircleMinus, CirclePlus, Keyboard, MousePointer2, PanelLeft, PanelRight, PencilLine, Play, RectangleHorizontal, RotateCcw, Power, Search } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { getHealth } from "../api/health";
import { getVideoSession, resetSession, startSession, closeSession, getGPUResources } from "../api/sam";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import { setNewClass, useClickStore } from "../store/clickStore";
import { setClasses } from "../store/classStore";
import { findAll } from "../utils/samSession";
import ClassSelect from "./ClassSelect";
import HelpTip from "./HelpTip";

interface Sides { left: boolean; right: boolean; toggle: (side: "left" | "right") => void }

export default function TopControls({ left, right, toggle }: Sides) {
  const { project } = useProjectStore();
  const state = useAnnotationStore();
  const [busy, setBusy] = useState<"session" | "reset" | "release" | null>(null);
  const [message, setMessage] = useState("");
  const newClass = useClickStore((store) => store.newClass);
  const menu = useRef<HTMLDetailsElement>(null);
  const [autoStart, setAutoStart] = useState(() => { try { return localStorage.getItem("autoStartSession") !== "0"; } catch { return true; } });
  const autoStartRef = useRef(autoStart);
  autoStartRef.current = autoStart;
  useEffect(() => { try { localStorage.setItem("autoStartSession", autoStart ? "1" : "0"); } catch { /* private mode */ } }, [autoStart]);
  useEffect(() => {
    const show = (event: Event) => setMessage(String((event as CustomEvent).detail ?? ""));
    window.addEventListener("hotkey:message", show);
    return () => window.removeEventListener("hotkey:message", show);
  }, []);
  useEffect(() => {
    const find = () => void findAll(useClickStore.getState().newClass);
    const close = (event: MouseEvent) => { if (menu.current?.open && !menu.current.contains(event.target as Node)) menu.current.open = false; };
    window.addEventListener("hotkey:segment", find);
    window.addEventListener("mousedown", close);
    return () => { window.removeEventListener("hotkey:segment", find); window.removeEventListener("mousedown", close); };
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
      setClasses(health.classes);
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
          setMessage("Session released after being idle; the next click on the video starts one again.");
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
      setMessage("Session reset. Existing annotations are kept; click on objects again to track them.");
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

  const tools = [
    ["point", "Click objects (W): left click adds to the selected object, right click makes a new one, Shift+click cuts away", CirclePlus],
    ["negative", "Cut away (E): left click removes that area from the selected object", CircleMinus],
    ["box", "Find by example (Q): draw a box around one, Enter finds every match", BoxSelect],
    ["view", "Edit mask outlines (V)", MousePointer2],
    ["manual-bbox", "Draw a box mask by hand, without SAM (R)", RectangleHorizontal],
    ["manual-polygon", "Draw a polygon mask by hand, without SAM (P)", PencilLine]
  ] as const;

  return (
    <header className="top-controls">
      <button className={`icon-button ${left ? "active" : ""}`} aria-pressed={left} title="Projects and videos (F2)" onClick={() => toggle("left")}><PanelLeft size={16} /></button>
      <div className="tool-group">
        {tools.map(([tool, title, Icon]) => <button key={tool} className={state.tool === tool ? "active" : ""} aria-pressed={state.tool === tool} title={title} aria-label={title} onClick={() => state.setTool(tool)}><Icon size={16} /></button>)}
      </div>
      <label className="top-field" title="Class given to the next objects you click on. SAM ignores it.">New objects
        <ClassSelect value={newClass} label="Class of new objects" onPick={setNewClass} />
      </label>
      <div className="top-field find" title="Finds every match on this frame and restarts SAM's tracking with them">
        <input className="top-text-prompt" aria-label="Text prompt" value={state.textPrompt} onChange={(e) => state.setTextPrompt(e.target.value)} placeholder="Find all by text (T)"
          onKeyDown={(e) => {
            if (e.key === "Enter") { e.preventDefault(); e.currentTarget.blur(); void findAll(newClass); }
            else if (e.key === "Escape") { e.preventDefault(); e.currentTarget.blur(); }
          }} />
        <button className="icon-button" title="Find all matches (Enter)" disabled={!project || (!state.textPrompt.trim() && !state.box)} onClick={() => void findAll(newClass)}><Search size={15} /></button>
      </div>
      <HelpTip title="How SAM 3.1 prompts work">
        <ul>
          <li><b>Clicks</b> are for one object at a time, and every click runs at once. Left click adds to the selected object, right click makes a new one, Shift+click cuts away. Click a point again to remove it, Ctrl+Z undoes the last one.</li>
          <li>Scroll over the video to switch between objects; Shift+scroll steps frames, Ctrl+scroll zooms, middle-drag moves the picture.</li>
          <li><b>Text or a box</b> means "find every one of these" on this frame, and <b>restarts SAM's tracking</b>: earlier objects keep their masks but stop propagating until you click on them again.</li>
          <li>Objects found by text get the class picked under <b>New objects</b>, unless the text is itself one of the classes.</li>
          <li>So start with text or a box if you want one, propagate, then add single objects by clicking.</li>
        </ul>
      </HelpTip>
      <span className="top-message" role="status" title={message}>{message}</span>
      <details className="session-menu" ref={menu}>
        <summary title={`${formatBackendName(state.backend)} · ${state.samDevice}`}><span className={`dock-dot ${state.sessionId ? "on" : ""}`} /> {busy === "session" ? "Starting SAM…" : state.sessionId ? "SAM ready" : "SAM off"}{state.backend === "mock" ? " (mock)" : ""}</summary>
        <div className="session-menu-box">
          <span className="session-menu-info">{formatBackendName(state.backend)} · {state.samDevice}{resources?.pool ? ` · ${resources.free} idle GPU` : ""}</span>
          {!state.sessionId && <button className="command" disabled={!project || busy !== null} onClick={onSession}><Play size={15} /> {busy === "session" ? "Starting…" : "Start session"}</button>}
          <button className="command" disabled={!project || !state.sessionId || busy !== null} onClick={onResetSession}><RotateCcw size={15} /> {busy === "reset" ? "Resetting…" : "Reset tracking"}</button>
          <button className="command" disabled={!project || !state.sessionId || busy !== null} onClick={onRelease}><Power size={15} /> {busy === "release" ? "Releasing…" : "Release GPU"}</button>
          <label><input type="checkbox" checked={autoStart} onChange={(event) => setAutoStart(event.target.checked)} /> Start when a video opens</label>
          <p>A session is SAM's working memory for one video and holds the GPU while open. It starts by itself on your first click and is released after 10 idle minutes. <b>Reset</b> and <b>Release</b> keep all masks, but objects need a click before they propagate again.</p>
        </div>
      </details>
      <button className="icon-button" title="Keyboard and mouse (?)" aria-label="Keyboard and mouse" onClick={() => window.dispatchEvent(new CustomEvent("hotkey:help"))}><Keyboard size={16} /></button>
      <button className={`icon-button ${right ? "active" : ""}`} aria-pressed={right} title="This frame and export (F3)" onClick={() => toggle("right")}><PanelRight size={16} /></button>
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
