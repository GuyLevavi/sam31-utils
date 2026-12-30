// label_ui_kit: the strip above the picture: what is selected, what the mouse does now, and zoom. It is not laid over
// the picture, so it hides no targets.
import { ArrowLeftToLine, ArrowRightToLine, Check, CheckCheck, Eraser, Maximize2, Redo2, Tag, Undo2, ZoomIn, ZoomOut } from "lucide-react";
import type { ReactNode } from "react";
import { spanOf, toggleAbsent, toggleEnd, toggleStart } from "../store/absentStore";
import { useAnnotationStore } from "../store/annotationStore";
import { redo, undo, useHistory, useHistoryStore } from "../store/historyStore";
import { useProjectStore } from "../store/projectStore";
import { acceptMasks, toggleFinished } from "../store/reviewStore";
import { inRanges, useTrackStore } from "../store/trackStore";
import { lookVars } from "../utils/look";
import HelpTip from "./HelpTip";
import ObjectMark from "./ObjectMark";

export default function CanvasBar() {
  const object = useProjectStore((store) => store.objects.find(item => item.objectId === store.selectedObjectId));
  const { frameIndex, sessionId, sessionObjectIds, tool, zoom, fit, tags, setZoom, setFit, toggleTags } = useAnnotationStore();
  const { past, future } = useHistory();
  const busy = useHistoryStore((store) => store.busy);
  const [undoable, redoable] = [past[past.length - 1], future[future.length - 1]];
  const track = useTrackStore((store) => object && store.tracks[object.objectId]);
  const skipped = useTrackStore((store) => inRanges(store.skip, frameIndex));

  const last = useProjectStore((store) => Math.max(0, (store.project?.frameCount ?? 1) - 1));
  const absent = inRanges(track?.absent, frameIndex);
  const { start, end } = spanOf(track?.absent, last);
  const outside = (start !== undefined && frameIndex < start) || (end !== undefined && frameIndex > end);

  const status = !object ? undefined : object.objectId < 0 ? "asking SAM…"
    : !object.visible ? "hidden (H shows it)"
    : absent ? (start !== undefined && frameIndex < start ? "before its start" : end !== undefined && frameIndex > end ? "after its end" : "not on this frame, set by you")
    : object.finished ? undefined
    : inRanges(track?.stale, frameIndex) ? "out of date here"
    : inRanges(track?.masks, frameIndex) ? undefined
    : inRanges(track?.empty, frameIndex) ? "not found here: click it to track it again" : "no mask here yet";
  const untracked = object && object.objectId > 0 && sessionId && !sessionObjectIds.includes(object.objectId);

  return (
    <div className="canvas-bar">
      <span className="span-buttons history-buttons">
        <button aria-label="Undo" disabled={!undoable || busy} title={undoable ? `Undo: ${undoable.text()} (Ctrl+Z)` : "Nothing to undo on this clip"} onClick={undo}><Undo2 size={15} /></button>
        <button aria-label="Redo" disabled={!redoable || busy} title={redoable ? `Redo: ${redoable.text()} (Ctrl+Y)` : "Nothing to redo"} onClick={redo}><Redo2 size={15} /></button>
      </span>
      {object
        ? <span className="selected-object" style={lookVars(object.objectId)}>
            <span className="selected-chip">{object.objectId > 0 ? `#${object.objectId}` : "new"}</span>
            <ObjectMark id={object.objectId} />
            <strong>{object.category.replace(/_/g, " ")}</strong>
            {status && <span className="canvas-state">{status}</span>}
            {untracked && !object.finished && <span className="canvas-state">left out of Propagate</span>}
          </span>
        : <strong className="selected-none">No object selected</strong>}
      {object && object.objectId > 0 && <span className="span-buttons">
        <button className={start !== undefined ? "active" : ""} title="First frame with this object (I). Propagate never goes before it. On its start frame: remove the start." onClick={toggleStart}><ArrowLeftToLine size={14} /> {start !== undefined ? `Start ${start}` : "Start here"}</button>
        <button className={end !== undefined ? "active" : ""} title="Last frame with this object (O). Propagate never goes past it. On its end frame: remove the end." onClick={toggleEnd}><ArrowRightToLine size={14} /> {end !== undefined ? `End ${end}` : "End here"}</button>
        <button className={absent && !outside ? "active" : ""} disabled={outside} title="Remove this object from this frame for good (Delete). Again: put it back." onClick={() => toggleAbsent()}><Eraser size={14} /> Not here</button>
        {inRanges(track?.stale, frameIndex) && <button title="The out-of-date masks around this frame are good as they are (C). Shift+C: all of this object's." onClick={() => void acceptMasks(false)}><Check size={14} /> Mask is good</button>}
        <button className={object.finished ? "active" : ""} aria-pressed={Boolean(object.finished)} title={object.finished ? "Open this object again (F)" : "Done with this object (F): its out-of-date masks count as good, and Propagate and clicks leave it alone until you press F again."} onClick={() => void toggleFinished()}><CheckCheck size={14} /> {object.finished ? "Finished" : "Finish"}</button>
      </span>}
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
