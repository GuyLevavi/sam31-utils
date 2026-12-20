import AccountGate from "./components/AccountGate";
import AnnotationPanel from "./components/AnnotationPanel";
import { useEffect, useState } from "react";
import ObjectPanel from "./components/ObjectPanel";
import ProjectPanel from "./components/ProjectPanel";
import PromptPanel from "./components/PromptPanel";
import Timeline from "./components/Timeline";
import ToolPanel from "./components/ToolPanel";
import TopControls from "./components/TopControls";
import VideoCanvas from "./components/VideoCanvas";
import { useAnnotationStore } from "./store/annotationStore";
import { useProjectStore } from "./store/projectStore";

export default function App() {
  return <AccountGate><Workspace /></AccountGate>;
}

const fire = (name: string, detail?: unknown) => window.dispatchEvent(new CustomEvent(name, { detail }));

export const HOTKEYS: Array<[string, string]> = [
  ["A / ←  ·  D / →", "previous / next frame (hold Shift: 10 frames)"],
  ["Home / End", "first / last frame"],
  ["[  /  ]", "previous / next labelled frame"],
  ["Space", "play / pause"],
  ["Q · W · E", "box · positive point · negative point"],
  ["V · R · P", "edit masks · manual box · manual polygon"],
  ["T", "type a text prompt (Enter segments, Esc leaves the box)"],
  ["Enter", "Segment Frame"],
  ["G", "Propagate (G again stops it)"],
  ["B", "add the current prompt to the batch as a new object (Enter segments the whole batch)"],
  ["N", "next prompt makes a NEW object (deselect)"],
  ["Shift+N", "Add Object with a category"],
  ["1 … 9", "select object 1 … 9"],
  ["H", "hide / show the selected object"],
  ["Esc", "clear this frame's prompts"],
  ["PageUp / PageDown", "previous / next video in the project"],
  ["Ctrl+Z", "undo the last mask edit / polygon point"],
  ["?", "show / hide this list"],
];

function HotkeyHelp({ onClose }: { onClose: () => void }) {
  return <div className="account-screen account-modal hotkey-help" role="dialog" aria-modal="true" aria-labelledby="hotkey-title" onClick={e => { if (e.target === e.currentTarget) onClose(); }}>
    <div className="account-card" style={{ width: "min(560px, 94vw)", boxSizing: "border-box", padding: 20 }}>
      <h2 id="hotkey-title" style={{ marginTop: 0 }}>Keyboard shortcuts</h2>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}><tbody>
        {HOTKEYS.map(([keys, what]) => <tr key={keys} style={{ borderTop: "1px solid #eef1f3" }}>
          <td style={{ padding: "5px 12px 5px 0", whiteSpace: "nowrap", fontFamily: "monospace", fontWeight: 700 }}>{keys}</td><td style={{ padding: "5px 0" }}>{what}</td></tr>)}
      </tbody></table>
      <button className="command" style={{ marginTop: 12 }} onClick={onClose}>Close (Esc)</button>
    </div>
  </div>;
}

function Workspace() {
  const project = useProjectStore((state) => state.project);
  const [help, setHelp] = useState(false);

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
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      // a focused timeline slider moves itself with arrows/Home/End (and updates the frame)
      if (event.target instanceof HTMLInputElement && event.target.type === "range" && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"].includes(event.key)) return;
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
        const frames = state.annotatedFrames;
        const target = event.key === "["
          ? [...frames].reverse().find(frame => frame < state.frameIndex)
          : frames.find(frame => frame > state.frameIndex);
        if (target !== undefined) state.setFrameIndex(Math.min(last, target));
      } else if (event.key === "Enter") {
        if (event.target instanceof HTMLButtonElement) return;
        event.preventDefault();
        fire("hotkey:segment");
      } else if (key === "b") {
        event.preventDefault();
        fire("hotkey:queue");
      } else if (key === "g") {
        event.preventDefault();
        fire("hotkey:propagate");
      } else if (key === "n") {
        event.preventDefault();
        if (event.shiftKey) fire("hotkey:add-object");
        else { useProjectStore.getState().setSelectedObjectId(undefined); fire("hotkey:message", "Next prompt creates a new object"); }
      } else if (/^[1-9]$/.test(event.key)) {
        const object = useProjectStore.getState().objects[Number(event.key) - 1];
        if (object) { event.preventDefault(); useProjectStore.getState().setSelectedObjectId(object.objectId); }
      } else if (key === "h") {
        event.preventDefault();
        fire("hotkey:toggle-visible");
      } else if (key === "t") {
        event.preventDefault();
        document.querySelector<HTMLInputElement>(".top-text-prompt")?.focus();
      } else if (event.key === "Escape") {
        if (state.tool === "manual-polygon" || state.tool === "manual-bbox") return;  // canvas clears the draft
        event.preventDefault();
        state.clearPrompts();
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
        state.setTool("point-positive");
      } else if (key === "e") {
        event.preventDefault();
        state.setTool("point-negative");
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
      <TopControls />
      <aside className="sidebar left">
        <ProjectPanel />
        <ObjectPanel />
      </aside>
      <VideoCanvas />
      <aside className="sidebar right">
        <AnnotationPanel />
        <ToolPanel />
        <PromptPanel />
      </aside>
      <Timeline />
      {help && <HotkeyHelp onClose={() => setHelp(false)} />}
    </div>
  );
}

function isEditableTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  const tagName = target.tagName.toLowerCase();
  // sliders, checkboxes and buttons keep focus after a click; they must not swallow the hotkeys
  if (target instanceof HTMLInputElement && ["range", "checkbox", "radio", "button", "submit"].includes(target.type)) return false;
  return tagName === "input" || tagName === "textarea" || tagName === "select" || target.isContentEditable;
}
