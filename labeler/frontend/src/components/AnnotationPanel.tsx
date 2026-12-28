import { Lock, Trash2, Unlock } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { batchDeleteAnnotations, getFrameAnnotations, updateFrameAnnotation } from "../api/annotation";
import { toggleAbsent } from "../store/absentStore";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";
import ObjectMark from "./ObjectMark";
import type { FrameAnnotation } from "../types/annotation";

interface StoredAnnotation {
  frameIndex: number;
  objectId: number;
  category: string;
  bbox: [number, number, number, number];
  locked: boolean;
}

export default function AnnotationPanel() {
  const { project, objects, selectedObjectId, setObjects, setSelectedObjectId } = useProjectStore();
  const { frameIndex, overlayVersion, scrubbing, setFrameIndex, refreshOverlay } = useAnnotationStore();
  const [frame, setFrame] = useState<FrameAnnotation>();
  const [busyKey, setBusyKey] = useState("");
  const [message, setMessage] = useState("");
  const [batchStartFrame, setBatchStartFrame] = useState(frameIndex);
  const [batchEndFrame, setBatchEndFrame] = useState(frameIndex);
  const [batchScope, setBatchScope] = useState<"all" | "selected">("all");
  const currentFrameAnnotations = useMemo<StoredAnnotation[]>(() => Object.values(frame?.frameIndex === frameIndex ? frame.objects : {}).map((ann) => {
    const object = objects.find((item) => item.objectId === ann.objectId);
    return { frameIndex, objectId: ann.objectId, category: object?.category ?? `object ${ann.objectId}`, bbox: ann.bbox, locked: ann.locked };
  }).sort((left, right) => left.objectId - right.objectId), [frame, frameIndex, objects]);

  useEffect(() => {
    if (!project || !project.frameCount || scrubbing) return;
    let active = true;
    // MaskLayer has just asked for the same frame; this shares its request
    getFrameAnnotations(project.projectId, frameIndex, project.activeVideoId).then((data) => { if (active) setFrame({ ...data, frameIndex }); }).catch(() => undefined);
    return () => { active = false; };
  }, [project?.projectId, project?.activeVideoId, project?.frameCount, frameIndex, overlayVersion, scrubbing]);

  useEffect(() => {
    setBatchStartFrame(frameIndex);
    setBatchEndFrame(frameIndex);
  }, [project?.projectId, project?.activeVideoId, frameIndex]);

  async function jumpTo(row: StoredAnnotation) {
    setFrameIndex(row.frameIndex);
    setSelectedObjectId(row.objectId);
  }

  async function toggleLock(row: StoredAnnotation) {
    if (!project) return;
    const key = `${row.frameIndex}:${row.objectId}`;
    setBusyKey(key);
    try {
      await updateFrameAnnotation(project.projectId, row.frameIndex, row.objectId, { locked: !row.locked }, project.activeVideoId);
      refreshOverlay();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Failed to update annotation lock.");
    } finally {
      setBusyKey("");
    }
  }

  async function removeBatch(deleteAnnotations: boolean, deletePrompts: boolean) {
    if (!project) return;
    const maxFrame = Math.max(0, project.frameCount - 1);
    const start = clampFrame(batchStartFrame, maxFrame);
    const end = clampFrame(batchEndFrame, maxFrame);
    const lower = Math.min(start, end);
    const upper = Math.max(start, end);
    const objectIds = batchScope === "selected" && selectedObjectId !== undefined ? [selectedObjectId] : undefined;
    if (batchScope === "selected" && selectedObjectId === undefined) {
      setMessage("Select an object before deleting selected-object data.");
      return;
    }
    const target = objectIds ? `object #${objectIds[0]}` : "all objects";
    const content = deleteAnnotations && deletePrompts ? "annotations and prompts" : (deleteAnnotations ? "annotations" : "prompts");
    const confirmed = window.confirm(`Delete ${content} for ${target} from frame ${lower} to ${upper}?`);
    if (!confirmed) return;
    setBusyKey("batch");
    setMessage("Deleting batch...");
    try {
      const result = await batchDeleteAnnotations(project.projectId, {
        startFrame: lower,
        endFrame: upper,
        objectIds,
        deleteAnnotations,
        deletePrompts
      }, project.activeVideoId);
      if (result.deleted_object_ids.length > 0) {
        const deleted = new Set(result.deleted_object_ids);
        const nextObjects = useProjectStore.getState().objects.filter((object) => !deleted.has(object.objectId));
        setObjects(nextObjects);
        if (selectedObjectId !== undefined && deleted.has(selectedObjectId)) {
          setSelectedObjectId(nextObjects[0]?.objectId);
        }
      }
      if (deleteAnnotations) refreshOverlay();
      setMessage(`Deleted ${result.deleted_annotations} annotations and ${result.deleted_prompts} prompts.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Failed to delete batch.");
    } finally {
      setBusyKey("");
    }
  }

  return (
    <section className="panel annotation-panel">
      <div className="panel-title annotation-title">
        <span>On this frame</span>
        <span className="annotation-title-actions">
          {project && <span className="annotation-count-inline">{currentFrameAnnotations.length}</span>}
        </span>
      </div>
      {!project && <span className="empty-prompts">No project open</span>}
      {project && currentFrameAnnotations.length === 0 && <span className="empty-prompts">No annotations on frame {frameIndex}</span>}
      {message && <span className="annotation-message">{message}</span>}
      {project && (
        <details className="annotation-batch-panel">
          <summary className="annotation-batch-head">
            <span title="Clears masks so that Propagate can fill these frames again">Batch Delete</span>
            <span>{Math.min(clampFrame(batchStartFrame, Math.max(0, project.frameCount - 1)), clampFrame(batchEndFrame, Math.max(0, project.frameCount - 1)))}-{Math.max(clampFrame(batchStartFrame, Math.max(0, project.frameCount - 1)), clampFrame(batchEndFrame, Math.max(0, project.frameCount - 1)))}</span>
          </summary>
          <div className="annotation-range-row">
            <label>
              <span>From</span>
              <input
                className="text-input"
                type="number"
                min={0}
                max={project.frameCount ? project.frameCount - 1 : 0}
                value={batchStartFrame}
                onChange={(event) => setBatchStartFrame(Number(event.target.value))}
                aria-label="Batch delete start frame"
              />
            </label>
            <label>
              <span>To</span>
              <input
                className="text-input"
                type="number"
                min={0}
                max={project.frameCount ? project.frameCount - 1 : 0}
                value={batchEndFrame}
                onChange={(event) => setBatchEndFrame(Number(event.target.value))}
                aria-label="Batch delete end frame"
              />
            </label>
          </div>
          <select className="text-input" value={batchScope} onChange={(event) => setBatchScope(event.target.value as "all" | "selected")}>
            <option value="all">All objects</option>
            <option value="selected">Selected object</option>
          </select>
          <div className="annotation-batch-actions">
            <button className="command danger" disabled={busyKey !== ""} onClick={() => removeBatch(true, false)}>Annotations</button>
            <button className="command danger" disabled={busyKey !== ""} onClick={() => removeBatch(false, true)}>Prompts</button>
            <button className="command danger" disabled={busyKey !== ""} onClick={() => removeBatch(true, true)}>Both</button>
          </div>
        </details>
      )}
      <div className="annotation-list">
        {currentFrameAnnotations.map((row) => {
          const key = `${row.frameIndex}:${row.objectId}`;
          const active = row.objectId === selectedObjectId;
          return (
            <div className={`annotation-row ${active ? "selected" : ""}`} key={key}>
              <button className="annotation-main" title="Select annotation" onClick={() => jumpTo(row)}>
                <ObjectMark id={row.objectId} />
                <span className="annotation-label">
                  <strong>#{row.objectId}</strong>
                  <span>{row.category}</span>
                </span>
              </button>
              <button className="annotation-icon" disabled={busyKey === key} title={row.locked ? "Unlock annotation editing" : "Lock annotation editing"} onClick={() => toggleLock(row)}>
                {row.locked ? <Lock size={15} /> : <Unlock size={15} />}
              </button>
              <button className="annotation-icon danger" disabled={busyKey === key} title="Remove it from this frame for good. Delete, with the object selected, puts it back." onClick={() => toggleAbsent(row.objectId)}>
                <Trash2 size={15} />
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function clampFrame(frameIndex: number, maxFrame: number) {
  if (!Number.isFinite(frameIndex)) return 0;
  return Math.max(0, Math.min(maxFrame, Math.round(frameIndex)));
}
