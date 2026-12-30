// label_ui_kit: what the YOLO export will hold: the classes, and which clips are train and which val, with how alike both sides are.
import { AlertTriangle, Download, Loader2, Shuffle, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getDataset, saveDataset, suggestSplit, type DatasetClip, type DatasetSettings } from "../api/dataset";
import type { Split } from "../api/project";
import { useProjectStore } from "../store/projectStore";
import { requestError } from "../utils/say";
import HelpTip from "./HelpTip";

export const openDataset = () => window.dispatchEvent(new Event("dataset:open"));

const words = (name: string) => name.replace(/_/g, " ");
const sum = (clips: DatasetClip[], value: (clip: DatasetClip) => number) => clips.reduce((total, clip) => total + value(clip), 0);
const count = (n: number, word: string, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;

export default function DatasetWindow({ onClose }: { onClose: () => void }) {
  const [projectId] = useState(() => useProjectStore.getState().project?.projectId ?? "");
  const [settings, setSettings] = useState<DatasetSettings>();
  const [classes, setClasses] = useState<string[]>([]);
  const [saved, setSaved] = useState<DatasetClip[]>();
  const [split, setSplit] = useState<Record<string, Split>>({});
  const [flight, setFlight] = useState<Record<string, string>>({});
  const [share, setShare] = useState(33);
  const [keepVal, setKeepVal] = useState<boolean>();
  const [all, setAll] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [touched, setTouched] = useState(false);
  const [round, setRound] = useState(0);
  const card = useRef<HTMLDivElement>(null);
  const key = settings && JSON.stringify(settings);

  useEffect(() => { card.current?.focus(); }, []);
  useEffect(() => {  // the numbers follow the classes and the step between frames
    const controller = new AbortController();
    let timer: number | undefined;
    getDataset(projectId, settings, controller.signal).then(found => {
      if (controller.signal.aborted) return;
      setError("");
      setClasses(found.classes);
      setSaved(found.clips);
      setKeepVal(value => value ?? found.clips.some(clip => clip.done && clip.split === "val"));
      if (!settings) setSettings({ stride: found.stride, leave_out: found.leave_out });
      if (found.clips.some(clip => !clip.modality)) timer = window.setTimeout(() => setRound(value => value + 1), 2000);
    }).catch(failure => { if (!controller.signal.aborted) setError(requestError(failure)); });
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [projectId, key, round]); // eslint-disable-line react-hooks/exhaustive-deps

  const clips = useMemo(() => (saved ?? []).map(clip => ({ ...clip, split: split[clip.video_id] ?? clip.split, flight: flight[clip.video_id]?.trim() || clip.flight })), [saved, split, flight]);
  const shown = useMemo(() => clips.filter(clip => all || clip.done), [clips, all]);
  const done = clips.filter(clip => clip.done);
  const looking = shown.some(clip => !clip.modality);
  const used = classes.filter(name => !settings?.leave_out.includes(name));

  const sides = { train: shown.filter(clip => clip.split === "train"), val: shown.filter(clip => clip.split === "val") };
  const rows: Array<{ label: string; value: (clip: DatasetClip) => number; more?: (clip: DatasetClip) => number; wanted: boolean }> = [
    { label: "Clips", value: () => 1, wanted: true },
    { label: "Images", value: clip => clip.images, wanted: true },
    { label: "RGB images", value: clip => clip.modality?.rgb ?? 0, wanted: true },
    { label: "IR images", value: clip => clip.modality?.ir ?? 0, wanted: true },
    { label: "Images without objects", value: clip => clip.done ? clip.without_objects : 0, wanted: false },
    ...used.map(name => ({ label: words(name), value: (clip: DatasetClip) => clip.objects[name] ?? 0, more: (clip: DatasetClip) => clip.boxes[name] ?? 0, wanted: true })),
  ];
  const parted = [...new Set(sides.train.map(clip => clip.flight))].filter(name => sides.val.some(clip => clip.flight === name));
  const unclassed = done.filter(clip => clip.unclassed.length);
  const missing = shown.length > 1 ? rows.filter(row => row.wanted && sum(shown, row.value) > 0).flatMap(row => (["train", "val"] as const).filter(side => !sum(sides[side], row.value)).map(side => ({ side, label: row.label }))) : [];
  const missingIn = (side: Split) => missing.filter(item => item.side === side).map(item => item.label);

  const change = (value: DatasetSettings) => { setSettings(value); setTouched(true); };
  function toggleClass(name: string) {
    if (!settings) return;
    const leave_out = settings.leave_out.includes(name) ? settings.leave_out.filter(item => item !== name) : [...settings.leave_out, name];
    if (leave_out.length < classes.length) change({ ...settings, leave_out });
  }
  async function run(what: string, action: () => Promise<void>) {
    if (busy) return;
    setBusy(what);
    setError("");
    try { await action(); } catch (failure) { setError(requestError(failure)); } finally { setBusy(""); }
  }
  const suggest = () => run("suggest", async () => {
    const found = await suggestSplit(projectId, { ...settings!, share: share / 100, keep_val: Boolean(keepVal), all_clips: all, split, flight });
    setSplit(value => ({ ...value, ...found }));
    setTouched(true);
  });
  const save = async () => {
    await saveDataset(projectId, { ...settings!, split, flight });
    window.dispatchEvent(new Event("video-stats-changed"));
  };
  const saveOnly = () => run("save", async () => { await save(); onClose(); });
  const exportNow = () => run("export", async () => {
    await save();
    window.dispatchEvent(new CustomEvent("dataset:export", { detail: settings }));
    onClose();
  });
  const close = () => { if (!touched || window.confirm("Close without saving the changes?")) onClose(); };

  return <div className="account-screen account-modal" role="dialog" aria-modal="true" aria-labelledby="dataset-title"
    onClick={event => { if (event.target === event.currentTarget) close(); }} onKeyDown={event => { if (event.key === "Escape") { event.stopPropagation(); close(); } }}>
    <div className="account-card dataset-window" ref={card} tabIndex={-1}>
      <header><h2 id="dataset-title">YOLO dataset</h2><HelpTip topic="export" title="videos and export" /><button className="dataset-close" aria-label="Close" title="Close (Esc)" onClick={close}><X size={18} /></button></header>
      {!saved || !settings ? <p className="dataset-wait">{error || <><Loader2 size={15} className="spin" /> Counting labels…</>}</p> : <>
        <section>
          <h3>Classes</h3>
          <div className="dataset-classes">
            {classes.map(name => {
              const out = settings.leave_out.includes(name);
              return <button key={name} className={out ? "out" : ""} aria-pressed={!out} title={out ? "Left out. Click to include it." : "Included. Click to leave it out of the export."} onClick={() => toggleClass(name)}>{words(name)}</button>;
            })}
            <label>every <input type="number" aria-label="Every Nth frame" min={1} max={1000} value={settings.stride} onChange={event => change({ ...settings, stride: Math.min(1000, Math.max(1, Math.round(Number(event.target.value)) || 1)) })} /> frames</label>
          </div>
          {settings.leave_out.length > 0 && <p className="dataset-hint">{settings.leave_out.map(words).join(", ")}: not in the export. The labels stay in the project; in the images they count as background.</p>}
        </section>
        <section>
          <h3>Train and val</h3>
          <div className="dataset-suggest">
            <button className="command" disabled={Boolean(busy) || !shown.length || looking} title={looking ? "The frames are still being checked for RGB and IR" : undefined} onClick={() => void suggest()}>{busy === "suggest" ? <Loader2 size={15} className="spin" /> : <Shuffle size={15} />} Suggest a split</button>
            <label><input type="number" aria-label="Val share in percent" min={5} max={50} value={share} onChange={event => setShare(Number(event.target.value))} onBlur={() => setShare(value => Math.min(50, Math.max(5, Math.round(value) || 33)))} /> % val</label>
            <label title="Scores stay comparable with those of earlier exports"><input type="checkbox" checked={Boolean(keepVal)} onChange={event => setKeepVal(event.target.checked)} /> keep the present val clips</label>
            <label title="To plan the split before the labels are finished"><input type="checkbox" checked={all} onChange={event => setAll(event.target.checked)} /> also clips not Done ({clips.length - done.length})</label>
          </div>
          {!shown.length ? <p className="dataset-hint">No clip is marked Done yet. Set finished clips to Done in the Videos list, or tick "also clips not Done" to plan the split now.</p> : <div className="dataset-columns">
            <table className="dataset-balance">
              <thead><tr><th /><th>train</th><th>val</th><th>share in val</th></tr></thead>
              <tbody>{rows.map(row => {
                const [train, val] = [sum(sides.train, row.value), sum(sides.val, row.value)];
                const part = train + val ? val / (train + val) : 0;
                const more = (side: Split) => row.more ? ` · ${count(sum(sides[side], row.more), "box", "boxes")}` : "";
                return <tr key={row.label} className={train + val ? "" : "none"}>
                  <th scope="row">{row.label}</th><td title={row.more && `${count(train, "object")}${more("train")}`}>{train}</td><td title={row.more && `${count(val, "object")}${more("val")}`}>{val}</td>
                  <td>{train + val > 0 && <span className="dataset-share"><i style={{ width: `${part * 100}%` }} /><b style={{ left: `${share}%` }} /><em>{Math.round(part * 100)}%</em></span>}</td></tr>;
              })}</tbody>
            </table>
            <div className="dataset-notes">
              {looking && <p><Loader2 size={14} className="spin" /> Checking which frames are RGB and which IR…</p>}
              {unclassed.length > 0 && <p className="bad"><AlertTriangle size={14} /> Give these objects a class before you export: {unclassed.map(clip => `${clip.name} ${clip.unclassed.map(item => item.split(" ")[0]).join(", ")}`).join("; ")}.</p>}
              {parted.length > 0 && <p className="bad"><AlertTriangle size={14} /> On both sides, so val scores will look too good: flight {parted.join(", ")}.</p>}
              {(["val", "train"] as const).map(side => missingIn(side).length > 0 && <p key={side} className="bad"><AlertTriangle size={14} /> {!sides[side].length ? `No clip is in ${side}.` : `${side === "val" ? "Not in val, so there is no score for it" : "Not in train, so it is not learned"}: ${missingIn(side).join(", ")}.`}</p>)}
              {!looking && !unclassed.length && !parted.length && !missing.length && <p className="good">Every class and both picture types you have are on both sides.</p>}
              <p className="dataset-hint">Classes count objects; point at a number for the boxes. The dark line is the share you asked for.</p>
            </div>
          </div>}
        </section>
        {shown.length > 0 && <section className="dataset-clips"><table>
          <thead><tr><th>Clip</th><th title="Clips with the same name here stay on the same side">Flight</th><th>RGB / IR</th><th>Images</th><th>Objects</th><th>Side</th></tr></thead>
          <tbody>{shown.map(clip => <tr key={clip.video_id}>
            <td title={clip.name}>{clip.name}{!clip.done && <small> not Done</small>}</td>
            <td><input aria-label={`Flight of ${clip.name}`} maxLength={100} value={flight[clip.video_id] ?? clip.flight} onChange={event => { setFlight(value => ({ ...value, [clip.video_id]: event.target.value })); setTouched(true); }} /></td>
            <td>{clip.modality ? kinds(clip.modality) : "…"}</td>
            <td title={Object.entries(clip.left_out).map(([why, n]) => `${n} ${words(why)}`).join(", ") || undefined}>{clip.images}</td>
            <td title={Object.entries(clip.objects).map(([name, n]) => `${n} ${words(name)}`).join(", ")}>{sum([clip], item => Object.values(item.objects).reduce((a, b) => a + b, 0))}</td>
            <td><button className={`dataset-side ${clip.split}`} aria-label={`${clip.name}: ${clip.split}`} title="Click to change sides" onClick={() => { setSplit(value => ({ ...value, [clip.video_id]: clip.split === "val" ? "train" : "val" })); setTouched(true); }}>{clip.split}</button></td>
          </tr>)}</tbody></table></section>}
        <footer>
          {error && <span className="bad" role="alert">{error}</span>}
          <button className="command" disabled={Boolean(busy)} onClick={() => void saveOnly()}>Save</button>
          <button className="primary" disabled={Boolean(busy) || !done.length || unclassed.length > 0} title={done.length ? "Saves this and makes a new folder on the pod" : "No clip is marked Done yet"} onClick={() => void exportNow()}><Download size={15} /> Export {count(done.length, "clip")}</button>
        </footer>
      </>}
    </div>
  </div>;
}

function kinds(found: NonNullable<DatasetClip["modality"]>): string {
  const total = (found.rgb ?? 0) + (found.ir ?? 0) + (found.unsure ?? 0);
  return ([["rgb", "RGB"], ["ir", "IR"], ["unsure", "unsure"]] as const).filter(([tag]) => found[tag]).map(([tag, name]) => found[tag] === total ? name : `${name} ${Math.round(100 * found[tag]! / total)}%`).join(", ") || "–";
}
