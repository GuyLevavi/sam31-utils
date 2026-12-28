// label_ui_kit: the RGB/IR strip under the frame numbers. Click a stretch to correct it.
import { ChevronLeft, ChevronRight, Scissors } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useProjectStore } from "../store/projectStore";
import { acceptSkip, jumpToSwitch, loadModality, MODALITY_NAMES, setModality, suggestedSkip, useModalityStore, type Modality } from "../store/modalityStore";
import { inRanges, useTrackStore } from "../store/trackStore";
import type { TimeView } from "./Dock";
import HelpTip from "./HelpTip";

export default function ModalityRow({ view, width, frameIndex, last }: { view: TimeView; width: number; frameIndex: number; last: number }) {
  const project = useProjectStore((state) => state.project);
  const { state, origin, runs, fixed, switches, messy } = useModalityStore();
  const skip = useTrackStore((store) => store.skip);
  const [edit, setEdit] = useState<{ start: number; end: number; x: number; y: number }>();

  useEffect(() => { setEdit(undefined); void loadModality(); }, [project?.projectId, project?.activeVideoId, project?.frameCount]);

  const at = (frame: number) => Math.max(0, Math.min(width, ((frame - view.start) / (view.end - view.start + 1)) * width));
  const now = runs.find(([from, to]) => from <= frameIndex && frameIndex <= to)?.[2];
  const suggested = suggestedSkip(messy, skip, frameIndex);
  const seen = runs.filter(([from, to]) => to >= view.start && from <= view.end);

  return (
    <div className="modality-row">
      <div className="modality-label">
        RGB / IR
        {state === "looking" ? <span className="modality-note">looking at the frames…</span>
          : state === "failed" ? <span className="modality-note">could not be read</span>
          : now && <b className={`modality-now ${now}`} title={origin === "gray" ? "Judged by color only: gray is IR. Click the strip to correct it." : "From the clip's .json, made by prepare.py. Click the strip to correct it."}>{MODALITY_NAMES[now]}{origin === "gray" && !inRanges(fixed, frameIndex) ? " by color" : ""}</b>}
        {suggested
          ? <button className="modality-skip" title="The picture switches back and forth here. Leave these frames out of the YOLO export (Shift+X)." onClick={acceptSkip}><Scissors size={11} /> Skip {suggested[0]}–{suggested[1]}</button>
          : switches.length > 0 && <span className="modality-note">{switches.length} switch{switches.length > 1 ? "es" : ""}</span>}
        <span className="modality-jump">
          <button title="Previous RGB/IR switch (Shift+S)" disabled={!switches.some(frame => frame < frameIndex)} onClick={() => jumpToSwitch(-1)}><ChevronLeft size={13} /></button>
          <button title="Next RGB/IR switch (S)" disabled={!switches.some(frame => frame > frameIndex)} onClick={() => jumpToSwitch(1)}><ChevronRight size={13} /></button>
        </span>
        <HelpTip topic="modality" title="RGB and IR" />
      </div>
      <div className="modality-strip">
        {seen.map(([from, to, tag]) => {
          const left = at(from);
          const wide = Math.max(1, at(to + 1) - left);
          return <button key={from} className={tag} style={{ left, width: wide }} title={`${MODALITY_NAMES[tag]}, frames ${from}–${to}. Click to correct.`}
            onClick={(event) => { event.currentTarget.blur(); setEdit({ start: from, end: to, x: event.clientX, y: event.currentTarget.getBoundingClientRect().top }); }}>{wide > 34 && MODALITY_NAMES[tag]}</button>;
        })}
        {messy.filter(([from, to]) => to >= view.start && from <= view.end && !skip.some(([a, b]) => a <= from && to <= b)).map(([from, to]) =>
          <i key={from} style={{ left: at(from), width: Math.max(3, at(to + 1) - at(from)) }} />)}
      </div>
      {edit && <Correct {...edit} last={last} onClose={() => setEdit(undefined)} />}
    </div>
  );
}

function Correct({ start, end, x, y, last, onClose }: { start: number; end: number; x: number; y: number; last: number; onClose: () => void }) {
  const [from, setFrom] = useState(String(start));
  const [to, setTo] = useState(String(end));
  const box = useRef<HTMLDivElement>(null);
  const low = Number(from), high = Number(to);
  const valid = from !== "" && to !== "" && Number.isInteger(low) && Number.isInteger(high) && low >= 0 && low <= high && high <= last;

  useEffect(() => { setFrom(String(start)); setTo(String(end)); }, [start, end]);
  useEffect(() => {
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); onClose(); } };
    const press = (event: PointerEvent) => { if (!box.current?.contains(event.target as Node)) onClose(); };
    window.addEventListener("keydown", key, true);
    window.addEventListener("pointerdown", press, true);
    return () => { window.removeEventListener("keydown", key, true); window.removeEventListener("pointerdown", press, true); };
  }, [onClose]);

  const set = (tag: Modality | null) => { void setModality(low, high, tag); onClose(); };
  return (
    <div ref={box} className="modality-edit" role="dialog" aria-label="Correct RGB/IR" style={{ left: Math.max(8, Math.min(window.innerWidth - 330, x - 160)), bottom: window.innerHeight - y + 6 }}>
      <label>Frames <input type="number" min={0} max={last} value={from} onChange={event => setFrom(event.target.value)} /> to <input type="number" min={0} max={last} value={to} onChange={event => setTo(event.target.value)} /> are</label>
      <div>
        {(["rgb", "ir", "unsure"] as const).map(tag => <button key={tag} className={`command ${tag}`} disabled={!valid} onClick={() => set(tag)}>{MODALITY_NAMES[tag]}</button>)}
        <button className="command" disabled={!valid} title="Forget corrections made by hand here" onClick={() => set(null)}>Automatic</button>
      </div>
    </div>
  );
}
