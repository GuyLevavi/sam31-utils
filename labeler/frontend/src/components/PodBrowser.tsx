// label_ui_kit: pick videos / frame folders that already live on the pod. Nothing is uploaded.
import axios from "axios";
import { ArrowUp, Film, Folder, FolderOpen, Images, RefreshCw } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { listPodDir, type PodListing } from "../api/project";

function errorText(error: unknown) {
  if (axios.isAxiosError(error) && typeof error.response?.data?.detail === "string") return error.response.data.detail;
  return error instanceof Error ? error.message : "Request failed";
}

function size(bytes?: number) {
  if (!bytes) return "";
  return bytes > 1 << 30 ? `${(bytes / (1 << 30)).toFixed(1)} GB` : `${(bytes / (1 << 20)).toFixed(1)} MB`;
}

interface PodBrowserProps {
  onClose: () => void;
  onImport: (paths: string[]) => Promise<void>;
  title?: string;           // defaults: the "Add videos" dialog
  hint?: string;
  actionLabel?: string;     // button text; the count of ticked items is appended
  single?: boolean;         // allow one ticked item only
  children?: ReactNode;     // extra options shown above the buttons
}

export default function PodBrowser({ onClose, onImport, title = "Add videos from the pod",
  hint = "Files stay on the pod; only the frames you look at are sent to your browser. Tick video files, or a folder of frames.",
  actionLabel = "Add", single = false, children }: PodBrowserProps) {
  const [listing, setListing] = useState<PodListing | null>(null);
  const [path, setPath] = useState<string>(() => localStorage.getItem("podBrowserPath") ?? "");
  const [typed, setTyped] = useState(path);
  const [selected, setSelected] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function load(target: string) {
    setError("");
    try {
      const data = await listPodDir(target || undefined);
      setListing(data);
      setPath(data.path ?? "");
      setTyped(data.path ?? "");
      if (data.path) localStorage.setItem("podBrowserPath", data.path);
    } catch (failure) {
      setError(errorText(failure));
      if (target && !listing) void load("");
    }
  }

  useEffect(() => { void load(path); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (item: string) => setSelected(value => value.includes(item) ? value.filter(v => v !== item) : (single ? [item] : [...value, item]));

  async function submit() {
    if (!selected.length || busy) return;
    setBusy(true);
    setError("");
    try {
      await onImport(selected);
      onClose();
    } catch (failure) {
      setError(errorText(failure));
    } finally {
      setBusy(false);
    }
  }

  const videos = listing?.entries.filter(e => e.kind === "video") ?? [];
  return <div className="account-screen account-modal" role="dialog" aria-modal="true" aria-labelledby="pod-browser-title" onClick={e => { if (e.target === e.currentTarget) onClose(); }}>
    <div className="account-card" style={{ width: "min(760px, 94vw)", boxSizing: "border-box", padding: 20, display: "grid", gap: 12 }}>
      <h2 id="pod-browser-title">{title}</h2>
      <p style={{ margin: 0 }}>{hint}</p>
      {!single && listing?.decoder?.mode === "video" && <div className="inline-note info">Videos are read directly from the file (torchcodec {listing.decoder.version}); no frames are copied. Keep the source file in place while you label it.</div>}
      {!single && listing?.decoder?.mode === "jpeg" && <div className="inline-note">Videos will be converted to JPEG frames on the pod's disk (about 0.2–0.4 MB per 1080p frame): {listing.decoder.reason}.</div>}
      <form style={{ display: "flex", gap: 8 }} onSubmit={e => { e.preventDefault(); void load(typed.trim()); }}>
        <button type="button" className="command" title="Up" disabled={!listing?.parent} onClick={() => listing?.parent && void load(listing.parent)}><ArrowUp size={16} /></button>
        <input className="text-input" style={{ flex: 1, fontFamily: "monospace" }} value={typed} placeholder="/path/on/pod" onChange={e => setTyped(e.target.value)} aria-label="Pod path" />
        <button type="submit" className="command">Go</button>
        <button type="button" className="command" title="Refresh" onClick={() => void load(path)}><RefreshCw size={16} /></button>
      </form>
      {listing && listing.path && listing.image_count > 0 && <label style={{ display: "flex", gap: 8, alignItems: "center", padding: "8px 10px", border: "1px solid #b7d8cf", borderRadius: 8, background: "#eef8f5" }}>
        <input type="checkbox" checked={selected.includes(listing.path)} onChange={() => toggle(listing.path!)} />
        <Images size={16} /> This folder as one clip ({listing.image_count} images)
      </label>}
      <div style={{ maxHeight: "48vh", overflow: "auto", border: "1px solid #d6dde0", borderRadius: 8 }}>
        {!listing && !error && <div style={{ padding: 12 }}>Loading…</div>}
        {listing?.entries.length === 0 && <div style={{ padding: 12, color: "#64748b" }}>No folders or videos here.</div>}
        {listing?.entries.map(entry => <div key={entry.path} style={{ display: "flex", alignItems: "center", gap: 8, padding: "6px 10px", borderBottom: "1px solid #eef1f3" }}>
          {entry.kind === "dir"
            ? <><input type="checkbox" title="Add this folder as a frame-folder clip" checked={selected.includes(entry.path)} onChange={() => toggle(entry.path)} />
                <button type="button" onClick={() => void load(entry.path)} style={{ all: "unset", cursor: "pointer", display: "flex", gap: 8, alignItems: "center", flex: 1 }}>
                  {listing.path ? <Folder size={16} /> : <FolderOpen size={16} />}<span>{entry.name}</span></button></>
            : <label style={{ display: "flex", gap: 8, alignItems: "center", flex: 1, cursor: "pointer", fontWeight: 400 }}>
                <input type="checkbox" checked={selected.includes(entry.path)} onChange={() => toggle(entry.path)} />
                <Film size={16} /><span style={{ flex: 1 }}>{entry.name}</span><span style={{ color: "#64748b" }}>{size(entry.size)}</span></label>}
        </div>)}
      </div>
      {children}
      {error && <span className="status-line" role="alert" style={{ color: "#b42318" }}>{error}</span>}
      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <button className="primary" disabled={!selected.length || busy} onClick={() => void submit()}>{busy ? "Working…" : single ? actionLabel : `${actionLabel} ${selected.length || ""} to project`}</button>
        {!single && videos.length > 1 && <button className="command" onClick={() => setSelected(value => Array.from(new Set([...value, ...videos.map(v => v.path)])))}>Select all videos here</button>}
        <button className="command" onClick={onClose}>Cancel</button>
        {selected.length > 0 && <span style={{ color: "#64748b", fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }} title={selected.join("\n")}>{selected.map(s => s.split("/").pop()).join(", ")}</span>}
      </div>
    </div>
  </div>;
}
