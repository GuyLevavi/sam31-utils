import { isCurrentProject } from "../utils/project";
import { BoxSelect, CircleHelp, CirclePlus, MousePointer2, PanelLeft, PanelRight, PencilLine, Play, RectangleHorizontal, RotateCcw, Power, Search } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { getHealth } from "../api/health";
import { getVideoSession, resetSession, startSession, releaseMemory, getGPUResources } from "../api/sam";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import { useClickStore } from "../store/clickStore";
import { usePropagationStore } from "../store/propagationStore";
import { loadMemory, rangesText, useMemoryStore } from "../store/memoryStore";
import { setClasses } from "../store/classStore";
import { findAll } from "../utils/samSession";
import ClassBar from "./ClassBar";
import HelpTip, { openHelp } from "./HelpTip";

interface Sides { left: boolean; right: boolean; toggle: (side: "left" | "right") => void }

export default function TopControls({ left, right, toggle }: Sides) {
  const { project } = useProjectStore();
  const state = useAnnotationStore();
  const [memoryWarning, setMemoryWarning] = useState("");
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
  const memory = useMemoryStore((store) => store.memory);
  const { run, held } = usePropagationStore();
  const [menuOpen, setMenuOpen] = useState(false);
  const isOpen = (item: { project_id: string; video_id?: string }) => item.project_id === project?.projectId && (item.video_id ?? undefined) === project?.activeVideoId;
  const clip = memory?.clips.find(isOpen) ?? memory?.clips[0];
  const loadedHere = Boolean(state.sessionId) || Boolean(clip && isOpen(clip));
  useEffect(() => {
    void loadMemory();
    const timer = window.setInterval(loadMemory, menuOpen ? 3000 : 15000);
    window.addEventListener("sam-resources-changed", loadMemory);
    return () => { window.clearInterval(timer); window.removeEventListener("sam-resources-changed", loadMemory); };
  }, [menuOpen, state.sessionId, run, busy]);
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
      usePropagationStore.setState({ live: Boolean(health.marks_while_tracking) });
      setMemoryWarning(health.memory_warning ?? "");
      const store = useAnnotationStore.getState();
      if (!store.sessionId) {
        store.setBackend(health.sam_backend);
        store.setSamDevice(health.sam_device);
      }
      if (health.sam_fallback_error) setMessage(health.sam_fallback_error);
    }).catch(() => { if (active && !useAnnotationStore.getState().sessionId) useAnnotationStore.getState().setBackend("unreachable"); });
    void refresh();
    const timer = window.setInterval(refresh, 30000);
    window.addEventListener("sam-resources-changed", refresh);
    return () => { active = false; window.clearInterval(timer); window.removeEventListener("sam-resources-changed", refresh); };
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
    const confirmed = window.confirm("Clear what SAM remembers of this clip? All objects and masks are kept, and unlinked objects are linked again.");
    if (!confirmed) return;
    setBusy("reset");
    setMessage("Resetting SAM session...");
    try {
      await resetSession(project.projectId, state.sessionId, project.activeVideoId);
      if (!isCurrentProject(project.projectId, project.activeVideoId)) return;
      state.resetSessionObjects();
      const { session } = await getVideoSession(project.projectId, project.activeVideoId);
      if (session && isCurrentProject(project.projectId, project.activeVideoId)) state.addSessionObjectIds(session.object_ids);
      setMessage(session?.object_ids.length ? "Tracking reset. Objects carry on from their saved masks." : "Tracking reset. Existing masks are kept; click on objects again to track them.");
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy(null);
    }
  }

  async function onRelease() {
    setBusy("release");
    try {
      await releaseMemory();
      state.clearSession();
      setMessage("SAM is out of memory; all labels are saved. The next click or run loads it again.");
    } catch (error) {
      setMessage(errorMessage(error));
    } finally {
      setBusy(null);
    }
  }

  const tools = [
    ["point", "Click objects (W)", CirclePlus],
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
      <ClassBar />
      <div className="top-field find" title="Finds every match on this frame">
        <input className="top-text-prompt" aria-label="Text prompt" value={state.textPrompt} onChange={(e) => state.setTextPrompt(e.target.value)} placeholder="Find all by text (T)"
          onKeyDown={(e) => {
            if (e.key === "Enter") { e.preventDefault(); e.currentTarget.blur(); void findAll(newClass); }
            else if (e.key === "Escape") { e.preventDefault(); e.currentTarget.blur(); }
          }} />
        <button className="icon-button" title="Find all matches (Enter)" disabled={!project || (!state.textPrompt.trim() && !state.box)} onClick={() => void findAll(newClass)}><Search size={15} /></button>
      </div>
      <HelpTip topic="find" title="find by text or box" />
      <span className="top-message" role="status" title={message}>{message}</span>
      {memoryWarning && <span className="memory-warning" role="alert" title="Close other programs in the pod, or restart the labeler. Labels are saved as you go.">{memoryWarning}</span>}
      <details className="session-menu" ref={menu} onToggle={(event) => setMenuOpen(event.currentTarget.open)}>
        <summary title={loadedHere ? "SAM has the open clip in memory" : clip ? `SAM has ${clip.name} in memory, not the clip you have open` : "SAM has no clip in memory"}>
          <span className={`dock-dot ${loadedHere ? "on" : clip ? "other" : ""}`} /> {busy === "session" ? "Starting SAM…" : loadedHere ? "SAM: this clip" : clip ? <>SAM: <span className="sam-clip">{clip.name}</span></> : memory?.others ? "SAM: other account" : memory?.loaded ? "SAM: no clip" : "SAM off"}{state.backend === "mock" ? " (mock)" : ""}</summary>
        <div className="session-menu-box">
          <h4>In memory now</h4>
          <dl>
            <dt>SAM model</dt><dd>{memory?.loaded ? <>loaded{memory.gpu_sam_gb ? `, ${memory.gpu_sam_gb.toFixed(1)} GB on the GPU with its clip` : ""}</> : "not loaded"}</dd>
            <dt>Clip in SAM</dt><dd>{memory?.clips.length ? memory.clips.map(item => <div key={item.session_id}><b>{item.name}</b>{item.project_id !== project?.projectId ? ` in ${item.project}` : item.video_id === project?.activeVideoId ? " (open)" : ""}</div>) : memory?.others ? "one of another account" : "none"}</dd>
            <dt>Frames in SAM</dt><dd>{held.length ? `${rangesText(held)}: what tracking looks back on` : clip?.busy ? "the last 16 it tracked" : clip ? "none kept; read when needed" : "none"}</dd>
            <dt>Pictures</dt><dd>{memory?.pictures.frames ? `${memory.pictures.frames} frames of ${memory.pictures.clips} clip${memory.pictures.clips === 1 ? "" : "s"} for viewing, ${Math.round(memory.pictures.mb)} MB RAM` : "none"}</dd>
            <dt>Masks</dt><dd>all saved on disk</dd>
            {memory?.gpu_used_gb !== undefined && <><dt>GPU, all programs</dt><dd>{memory.gpu_used_gb.toFixed(1)}{memory.gpu_total_gb ? ` of ${Math.round(memory.gpu_total_gb)}` : ""} GB</dd></>}
            {memory?.ram_used_gb !== undefined && <><dt>RAM of the pod</dt><dd>{memory.ram_used_gb.toFixed(1)}{memory.ram_limit_gb ? ` of ${Math.round(memory.ram_limit_gb)}` : ""} GB{memory.ram_labeler_gb ? `, labeler ${memory.ram_labeler_gb.toFixed(1)}` : ""}</dd></>}
          </dl>
          <button className="command" disabled={!memory?.loaded || (!memory.clips.length && memory.others > 0) || busy !== null || Boolean(run)} title={run ? "Stop Propagate first (G)" : "Takes SAM and its clip out of memory. Labels are saved; the next click or run loads SAM again, which takes a while."} onClick={onRelease}><Power size={15} /> {busy === "release" ? "Releasing…" : "Release SAM"}</button>
          {!state.sessionId && <button className="command" disabled={!project || busy !== null || Boolean(run)} onClick={onSession}><Play size={15} /> {busy === "session" ? "Loading…" : "Load the open clip"}</button>}
          <button className="command" disabled={!project || !state.sessionId || busy !== null || Boolean(run)} onClick={onResetSession}><RotateCcw size={15} /> {busy === "reset" ? "Resetting…" : "Reset tracking"}</button>
          <label><input type="checkbox" checked={autoStart} onChange={(event) => setAutoStart(event.target.checked)} /> Load SAM when a video opens</label>
          <p>SAM holds one clip at a time. Looking at another clip leaves it loaded; clicking or propagating there swaps it. {resources?.pool ? "It is released after a while without use." : "It stays loaded until you release it."}</p>
          <span className="session-menu-info">{formatBackendName(state.backend)} · {state.samDevice}{resources?.pool ? ` · ${resources.free} idle GPU` : ""}</span>
        </div>
      </details>
      <button className="command help-button" title="Instructions and all keys (?)" onClick={() => openHelp("start")}><CircleHelp size={15} /> Help</button>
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
