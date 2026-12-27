import AccountGate from "./components/AccountGate";
import AnnotationPanel from "./components/AnnotationPanel";
import { useEffect, useState } from "react";
import Dock from "./components/Dock";
import ExportPanel from "./components/ExportPanel";
import ProjectPanel from "./components/ProjectPanel";
import TopControls from "./components/TopControls";
import VideoCanvas, { cycleObject } from "./components/VideoCanvas";
import { useAnnotationStore } from "./store/annotationStore";
import { pickClass } from "./store/classStore";
import { undoClick } from "./store/clickStore";
import { cancelSkip, toggleSkip } from "./store/skipStore";
import { useProjectStore } from "./store/projectStore";
import { useTrackStore } from "./store/trackStore";
import { updateObject } from "./api/project";
import { say } from "./utils/say";

export default function App() {
  return <AccountGate><Workspace /></AccountGate>;
}

const fire = (name: string, detail?: unknown) => window.dispatchEvent(new CustomEvent(name, { detail }));

const HOTKEYS: Array<[string, string]> = [
  ["Left click", "add a point to the selected object (makes one if none is selected)"],
  ["Right click", "new object"],
  ["Shift+click", "cut away from the selected object"],
  ["Click a point", "remove it"],
  ["Ctrl+Z", "undo the last click (or the last outline edit in V, polygon point in P)"],
  ["Wheel press", "select the object under the mouse (again: the next one where masks overlap)"],
  ["Scroll", "previous / next object (also Tab, Shift+Tab)"],
  ["Number", "select the object with that number; for 12 type 1 and 2 quickly"],
  ["Shift+scroll", "previous / next frame"],
  ["Ctrl+scroll · 0", "zoom at the cursor · fit to window"],
  ["Middle-drag", "move the picture (also Alt+drag)"],
  ["G · Shift+G", "propagate everything tracked · only the selected object (again: stop)"],
  ["A / ←  ·  D / →", "previous / next frame (with Shift: 10 frames)"],
  ["Space", "play / pause"],
  ["[  /  ]", "previous / next frame you clicked on, for the selected object"],
  ["Home / End", "first / last frame"],
  ["N", "deselect, so the next left click makes a new object"],
  ["Shift+1 … Shift+6", "class of the selected object, and of new ones"],
  ["X", "skip frames in the YOLO export: first bad frame, then last one (inside a skipped range: undo)"],
  ["H", "hide / show the selected object"],
  ["W · E", "click tool · cut-away tool"],
  ["T · Q", "find all by text · by an example box (Enter runs it, Esc clears it)"],
  ["V · R · P", "edit outlines · draw a box mask · draw a polygon mask"],
  ["PageUp / PageDown", "previous / next video in the project"],
  ["F2 · F3", "show / hide the left · right panel"],
  ["?", "show / hide this list"],
];

function HotkeyHelp({ onClose }: { onClose: () => void }) {
  return <div className="account-screen account-modal hotkey-help" role="dialog" aria-modal="true" aria-labelledby="hotkey-title" onClick={e => { if (e.target === e.currentTarget) onClose(); }}>
    <div className="account-card" style={{ width: "min(560px, 94vw)", boxSizing: "border-box", padding: 20 }}>
      <h2 id="hotkey-title" style={{ marginTop: 0 }}>Mouse and keyboard</h2>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}><tbody>
        {HOTKEYS.map(([keys, what]) => <tr key={keys} style={{ borderTop: "1px solid #eef1f3" }}>
          <td style={{ padding: "4px 12px 4px 0", whiteSpace: "nowrap", fontFamily: "monospace", fontWeight: 700 }}>{keys}</td><td style={{ padding: "4px 0" }}>{what}</td></tr>)}
      </tbody></table>
      <button className="command" style={{ marginTop: 12 }} onClick={onClose}>Close (Esc)</button>
    </div>
  </div>;
}

function Workspace() {
  const project = useProjectStore((state) => state.project);
  const [help, setHelp] = useState(false);
  const [sides, setSides] = useState(() => { try { return { left: localStorage.getItem("leftPanel") !== "0", right: localStorage.getItem("rightPanel") === "1" }; } catch { return { left: true, right: false }; } });
  const toggleSide = (side: "left" | "right") => setSides((current) => {
    const next = { ...current, [side]: !current[side] };
    try { localStorage.setItem(`${side}Panel`, next[side] ? "1" : "0"); } catch { /* private mode */ }
    return next;
  });

  useEffect(() => {
    const toggle = () => setHelp(value => !value);
    window.addEventListener("hotkey:help", toggle);
    return () => window.removeEventListener("hotkey:help", toggle);
  }, []);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (document.querySelector(".hotkey-help")) {
        if (event.key === "Escape" || event.key === "?") { event.preventDefault(); setHelp(false); }
        return;
      }
      if (isEditableTarget(event.target) || document.querySelector("[data-project-management], .account-modal")) return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
        const tool = useAnnotationStore.getState().tool;  // the outline and polygon tools undo their own steps
        if (tool !== "view" && tool !== "manual-polygon" && !event.defaultPrevented && undoClick()) event.preventDefault();
        return;
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const key = event.key.toLowerCase();
      const state = useAnnotationStore.getState();
      const last = Math.max(0, (project?.frameCount ?? 1) - 1);
      const step = event.shiftKey ? 10 : 1;
      if (key === "a" || event.key === "ArrowLeft") {
        event.preventDefault();
        state.setFrameIndex(Math.max(0, state.frameIndex - step));
      } else if (key === "d" || event.key === "ArrowRight") {
        event.preventDefault();
        state.setFrameIndex(Math.min(last, state.frameIndex + step));
      } else if (event.key === "Home") {
        event.preventDefault();
        state.setFrameIndex(0);
      } else if (event.key === "End") {
        event.preventDefault();
        state.setFrameIndex(last);
      } else if (event.key === "[" || event.key === "]") {
        event.preventDefault();
        const selected = useProjectStore.getState().selectedObjectId;
        const frames = selected === undefined ? state.annotatedFrames : useTrackStore.getState().tracks[selected]?.keys ?? [];
        const target = event.key === "["
          ? [...frames].reverse().find(frame => frame < state.frameIndex)
          : frames.find(frame => frame > state.frameIndex);
        if (target !== undefined) state.setFrameIndex(Math.min(last, target));
      } else if (event.key === "Enter") {
        if (event.target instanceof HTMLButtonElement) return;
        event.preventDefault();
        fire("hotkey:segment");
      } else if (event.key === "Tab") {
        event.preventDefault();
        cycleObject(event.shiftKey ? -1 : 1);
      } else if (/^[0-9]$/.test(event.key) && !event.shiftKey && typeObjectNumber(event)) {
        event.preventDefault();
      } else if (event.key === "0") {
        event.preventDefault();
        state.setFit();
      } else if (event.key === "F2" || event.key === "F3") {
        event.preventDefault();
        toggleSide(event.key === "F2" ? "left" : "right");
      } else if (key === "g") {
        event.preventDefault();
        if (!event.repeat) fire("hotkey:propagate", event.shiftKey);
      } else if (key === "n") {
        event.preventDefault();
        useProjectStore.getState().setSelectedObjectId(undefined);
      } else if (event.shiftKey && /^Digit[1-9]$/.test(event.code)) {  // the character depends on the keyboard layout
        event.preventDefault();
        pickClass(Number(event.code.slice(5)) - 1);
      } else if (key === "x") {
        event.preventDefault();
        if (!event.repeat) toggleSkip();
      } else if (key === "h") {
        event.preventDefault();
        void toggleVisible();
      } else if (key === "t") {
        event.preventDefault();
        document.querySelector<HTMLInputElement>(".top-text-prompt")?.focus();
      } else if (event.key === "Escape") {
        if (state.tool === "manual-polygon" || state.tool === "manual-bbox") return;  // canvas clears the draft
        event.preventDefault();
        if (!cancelSkip()) state.clearPrompts();
      } else if (event.key === "PageUp" || event.key === "PageDown") {
        event.preventDefault();
        fire("hotkey:video", event.key === "PageDown" ? 1 : -1);
      } else if (event.key === "?") {
        event.preventDefault();
        setHelp(true);
      } else if (event.code === "Space") {
        event.preventDefault();
        state.togglePlaying();
      } else if (key === "q") {
        event.preventDefault();
        state.setTool("box");
      } else if (key === "w") {
        event.preventDefault();
        state.setTool("point");
      } else if (key === "e") {
        event.preventDefault();
        state.setTool("negative");
      } else if (key === "v") {
        event.preventDefault();
        state.setTool("view");
      } else if (key === "r") {
        event.preventDefault();
        state.setTool("manual-bbox");
      } else if (key === "p") {
        event.preventDefault();
        state.setTool("manual-polygon");
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [project?.frameCount]);

  return (
    <div className="app-shell">
      <TopControls left={sides.left} right={sides.right} toggle={toggleSide} />
      <div className="workspace">
        {/* kept mounted while hidden: it follows imports and the PageUp/PageDown keys */}
        <aside className="sidebar left" hidden={!sides.left}><ProjectPanel /></aside>
        <VideoCanvas />
        <aside className="sidebar right" hidden={!sides.right}>
          <AnnotationPanel />
          <section className="panel"><div className="panel-title">Export</div><ExportPanel /></section>
        </aside>
      </div>
      <Dock />
      {help && <HotkeyHelp onClose={() => setHelp(false)} />}
    </div>
  );
}

const DIGIT_GAP = 800;  // ms between digits of one object number
let typed = { digits: "", at: 0 };

/** Select objects by number: 1 selects #1, a 2 soon after it #12. False if the key means nothing here (0 then fits the picture). */
function typeObjectNumber(event: KeyboardEvent): boolean {
  if (event.repeat) return true;
  const { objects, setSelectedObjectId } = useProjectStore.getState();
  const known = (digits: string) => objects.some(object => String(object.objectId).startsWith(digits));
  const longer = event.timeStamp - typed.at < DIGIT_GAP ? typed.digits + event.key : event.key;
  const digits = known(longer) ? longer : event.key;
  if (!known(digits)) { typed = { digits: "", at: 0 }; return false; }
  typed = { digits, at: event.timeStamp };
  if (objects.some(object => object.objectId === Number(digits))) setSelectedObjectId(Number(digits));
  return true;
}

async function toggleVisible() {
  const { project, objects, selectedObjectId } = useProjectStore.getState();
  const object = objects.find((item) => item.objectId === selectedObjectId);
  if (!project || !object || object.objectId < 0) return;
  try {
    await updateObject(project.projectId, object.objectId, { visible: !object.visible }, project.activeVideoId);
    useProjectStore.setState((state) => ({ objects: state.objects.map((item) => item.objectId === object.objectId ? { ...item, visible: !object.visible } : item) }));
  } catch { say("Could not change the visibility."); }
}

function isEditableTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  const tagName = target.tagName.toLowerCase();
  // sliders, checkboxes and buttons keep focus after a click; they must not swallow the hotkeys
  if (target instanceof HTMLInputElement && ["range", "checkbox", "radio", "button", "submit"].includes(target.type)) return false;
  return tagName === "input" || tagName === "textarea" || tagName === "select" || target.isContentEditable;
}
