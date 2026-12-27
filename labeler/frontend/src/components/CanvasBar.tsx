// label_ui_kit: the strip above the picture: what is selected, what the mouse does now, and zoom. It is not laid over
// the picture, so it hides no targets.
import { Maximize2, Tag, ZoomIn, ZoomOut } from "lucide-react";
import type { ReactNode } from "react";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import { inRanges, useTrackStore } from "../store/trackStore";
import { lookVars } from "../utils/look";
import HelpTip from "./HelpTip";
import ObjectMark from "./ObjectMark";

export default function CanvasBar() {
  const object = useProjectStore((store) => store.objects.find(item => item.objectId === store.selectedObjectId));
  const { frameIndex, sessionId, sessionObjectIds, tool, zoom, fit, tags, setZoom, setFit, toggleTags } = useAnnotationStore();
  const track = useTrackStore((store) => object && store.tracks[object.objectId]);
  const skipped = useTrackStore((store) => inRanges(store.skip, frameIndex));

  const status = !object ? undefined : object.objectId < 0 ? "asking SAM…"
    : !object.visible ? "hidden (H shows it)"
    : inRanges(track?.stale, frameIndex) ? "out of date here: propagate"
    : inRanges(track?.masks, frameIndex) ? undefined
    : inRanges(track?.empty, frameIndex) ? "not found here: click it to track it again" : "no mask here yet";
  const untracked = object && object.objectId > 0 && sessionId && !sessionObjectIds.includes(object.objectId);

  return (
    <div className="canvas-bar">
      {object
        ? <span className="selected-object" style={lookVars(object.objectId)}>
            <span className="selected-chip">{object.objectId > 0 ? `#${object.objectId}` : "new"}</span>
            <ObjectMark id={object.objectId} />
            <strong>{object.category.replace(/_/g, " ")}</strong>
            {status && <span className="canvas-state">{status}</span>}
            {untracked && <span className="canvas-state">left out of Propagate</span>}
          </span>
        : <strong className="selected-none">No object selected</strong>}
      {skipped && <span className="canvas-skip">skipped in the export</span>}
      <span className="canvas-hints">{hints(tool, Boolean(object))}</span>
      <HelpTip topic="mouse" title="mouse" />
      <div className="zoom-controls">
        <button className={tags ? "active" : ""} aria-pressed={tags} title="Object numbers on the picture (L)" onClick={toggleTags}><Tag size={14} /></button>
        <button title="Zoom out (Ctrl+scroll)" onClick={() => setZoom(zoom / 1.25)}><ZoomOut size={15} /></button>
        <span>{Math.round(zoom * 100)}%</span>
        <button title="Zoom in (Ctrl+scroll)" onClick={() => setZoom(zoom * 1.25)}><ZoomIn size={15} /></button>
        <button className={fit ? "active" : ""} title="Fit to window (0)" onClick={setFit}><Maximize2 size={14} /></button>
      </div>
    </div>
  );
}

function hints(tool: string, selected: boolean): ReactNode {
  const list: Array<[string, string]> = tool === "point"
    ? selected
      ? [["Left", "add"], ["Right", "cut"], ["Shift+Left", "new object"], ["Wheel press", "pick"], ["Scroll", "next object"]]
      : [["Left", "new object"], ["Wheel press", "pick"], ["Scroll", "next object"]]
    : tool === "box" ? [["Drag", "box around one example"], ["Enter", "find every match"], ["Esc", "clear"]]
    : tool === "view" ? [["Drag a point", "move it"], ["Click an edge", "add a point"], ["Ctrl+Z", "undo"], ["W", "back to clicking"]]
    : tool === "manual-bbox" ? [["Drag", selected ? "box mask for this object" : "box mask, new object"], ["W", "back to clicking"]]
    : [["Click", "add corners"], ["First corner", "close"], ["Ctrl+Z", "undo"], ["W", "back to clicking"]];
  return list.map(([keys, what]) => <span key={keys}><kbd>{keys}</kbd> {what}</span>);
}
