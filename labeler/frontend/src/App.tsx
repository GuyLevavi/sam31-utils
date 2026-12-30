import AccountGate from "./components/AccountGate";
import AnnotationPanel from "./components/AnnotationPanel";
import { useEffect, useState } from "react";
import ConnectionBanner from "./components/ConnectionBanner";
import DatasetWindow from "./components/DatasetWindow";
import Dock from "./components/Dock";
import ExportPanel from "./components/ExportPanel";
import { openHelp } from "./components/HelpTip";
import HelpWindow, { type HelpTopic } from "./components/HelpWindow";
import { changeSpeed } from "./components/Playback";
import ProjectPanel from "./components/ProjectPanel";
import TopControls from "./components/TopControls";
import VideoCanvas, { cycleObject } from "./components/VideoCanvas";
import { useAnnotationStore } from "./store/annotationStore";
import { pickClass } from "./store/classStore";
import { keyFrames, useClickStore } from "./store/clickStore";
import { redo, undo } from "./store/historyStore";
import { acceptMasks, toggleFinished } from "./store/reviewStore";
import { toggleAbsent, toggleEnd, toggleStart } from "./store/absentStore";
import { acceptSkip, jumpToSwitch } from "./store/modalityStore";
import { cancelSkip, toggleSkip } from "./store/skipStore";
import { useProjectStore } from "./store/projectStore";
import { usePropagationStore } from "./store/propagationStore";
import { useTrackStore } from "./store/trackStore";
import { updateObject } from "./api/project";
import { say } from "./utils/say";

export default function App() {
  return <AccountGate><Workspace /></AccountGate>;
}

const fire = (name: string, detail?: unknown) => window.dispatchEvent(new CustomEvent(name, { detail }));

function Workspace() {
  const project = useProjectStore((state) => state.project);
  const [help, setHelp] = useState<HelpTopic>();
  const [dataset, setDataset] = useState(false);
  const [sides, setSides] = useState(() => { try { return { left: localStorage.getItem("leftPanel") !== "0", right: localStorage.getItem("rightPanel") === "1" }; } catch { return { left: true, right: false }; } });
  const toggleSide = (side: "left" | "right") => setSides((current) => {
    const next = { ...current, [side]: !current[side] };
    try { localStorage.setItem(`${side}Panel`, next[side] ? "1" : "0"); } catch { /* private mode */ }
    return next;
  });

  useEffect(() => {
    const open = (event: Event) => setHelp((event as CustomEvent<HelpTopic>).detail);
    window.addEventListener("help:open", open);
    return () => window.removeEventListener("help:open", open);
  }, []);

  useEffect(() => {
    const open = () => setDataset(Boolean(useProjectStore.getState().project));
    const exporting = () => setSides(value => value.right ? value : { ...value, right: true });  // its progress is shown there
    window.addEventListener("dataset:open", open);
    window.addEventListener("dataset:export", exporting);
    return () => { window.removeEventListener("dataset:open", open); window.removeEventListener("dataset:export", exporting); };
  }, []);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (document.querySelector(".help-window")) {
        if (event.key === "Escape" || event.key === "?") { event.preventDefault(); setHelp(undefined); }
        return;
      }
      if (usePropagationStore.getState().renumbering) { event.preventDefault(); return; }
      if (event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
        event.preventDefault();  // also with a field in focus: the browser would leave the page
        if (!document.querySelector("[data-project-management], .account-modal")) jumpToKeyframe(event.key === "ArrowLeft" ? -1 : 1);
        return;
      }
      if (isEditableTarget(event.target) || document.querySelector("[data-project-management], .account-modal")) return;
      if ((event.ctrlKey || event.metaKey) && !event.altKey && /^[zy]$/i.test(event.key)) {
        event.preventDefault();
        (event.key.toLowerCase() === "y" || event.shiftKey ? redo : undo)();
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
        jumpToKeyframe(event.key === "[" ? -1 : 1);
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
        if (!event.repeat) (event.shiftKey ? acceptSkip : toggleSkip)();
      } else if (key === "s") {
        event.preventDefault();
        jumpToSwitch(event.shiftKey ? -1 : 1);
      } else if (key === "i" || key === "o") {
        event.preventDefault();
        if (!event.repeat) (key === "i" ? toggleStart : toggleEnd)();
      } else if (event.key === "Delete" || event.key === "Backspace") {
        event.preventDefault();
        if (!event.repeat) toggleAbsent();
      } else if (key === "f") {
        event.preventDefault();
        if (!event.repeat) void toggleFinished();
      } else if (key === "c") {
        event.preventDefault();
        if (!event.repeat) void acceptMasks(event.shiftKey);
      } else if (event.key === "," || event.key === "<" || event.key === "." || event.key === ">") {
        event.preventDefault();
        changeSpeed(event.key === "," || event.key === "<" ? -1 : 1);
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
        openHelp("keys");
      } else if (event.code === "Space") {
        event.preventDefault();
        state.togglePlaying();
      } else if (key === "q") {
        event.preventDefault();
        state.setTool("box");
      } else if (key === "w") {
        event.preventDefault();
        state.setTool("point");
      } else if (key === "l") {
        event.preventDefault();
        state.toggleTags();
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
      <ConnectionBanner />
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
      {dataset && <DatasetWindow onClose={() => setDataset(false)} />}
      {help && <HelpWindow topic={help} onTopic={setHelp} onClose={() => setHelp(undefined)} />}
    </div>
  );
}

/** Go to the next or previous frame where the selected object was clicked on, drawn or found; with none selected, to any frame with masks. */
function jumpToKeyframe(direction: -1 | 1) {
  const { frameIndex, annotatedFrames, setFrameIndex } = useAnnotationStore.getState();
  const selected = useProjectStore.getState().selectedObjectId;
  const frames = selected === undefined ? annotatedFrames : keyFrames(useTrackStore.getState().tracks[selected], useClickStore.getState().points[selected]);
  const target = direction < 0 ? [...frames].reverse().find(frame => frame < frameIndex) : frames.find(frame => frame > frameIndex);
  if (target !== undefined) setFrameIndex(target);
  else if (selected !== undefined) say(`#${selected} has no clicked frame ${direction < 0 ? "before" : "after"} this one.`);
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
