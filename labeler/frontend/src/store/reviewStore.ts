// label_ui_kit: what the user has looked at. Out-of-date masks can be called good as they are, and a whole object can be
// finished: Propagate and stray clicks leave it alone until it is opened again.
import { invalidateVideoAnnotations, reviewObject, type AcceptedMask } from "../api/annotation";
import { isCurrentProject, normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { useClickStore } from "./clickStore";
import { nameOf, record, refOf, type Ref } from "./historyStore";
import { useProjectStore } from "./projectStore";
import { changeBlocked } from "./propagationStore";
import { countFrames, loadTracks, useTrackStore, type FrameRange, type Track } from "./trackStore";

const objectOf = (id: number) => useProjectStore.getState().objects.find(item => item.objectId === id);

/** Why this object cannot be edited, if it is finished. */
export const finishedText = (id: number | undefined): string | undefined =>
  id !== undefined && objectOf(id)?.finished ? `#${id} is finished. Press F to open it again.` : undefined;

/** Frames without an answer yet, from its first mask on. */
export function framesLeft(track: Track | undefined, last: number): number {
  if (!track?.masks.length) return 0;
  const first = track.masks[0][0];
  const from = (ranges: FrameRange[]) => countFrames(ranges.filter(([, to]) => to >= first).map(([low, high]) => [Math.max(low, first), high]));
  return Math.max(0, last - first + 1 - from(track.masks) - from(track.empty) - from(track.absent));
}

function target() {
  const { project, selectedObjectId: id } = useProjectStore.getState();
  if (!project?.frameCount) return undefined;
  if (id === undefined) { say("Select an object first."); return undefined; }
  const blocked = changeBlocked();
  if (blocked) { say(blocked); return undefined; }
  if (id < 0 || useClickStore.getState().busy.some(job => job.objectId === id)) { say("SAM is still working on your click. Try again in a moment."); return undefined; }
  return { ref: refOf(id), track: useTrackStore.getState().tracks[id], last: project.frameCount - 1, frame: useAnnotationStore.getState().frameIndex, finished: Boolean(objectOf(id)?.finished) };
}

async function put(ref: Ref, change: Parameters<typeof reviewObject>[2]): Promise<AcceptedMask[]> {
  const { project } = useProjectStore.getState();
  if (!project) return [];
  const { projectId, activeVideoId } = project;
  const { object, accepted } = await reviewObject(projectId, ref.id, change, activeVideoId);
  if (change.accept || change.restore) invalidateVideoAnnotations(projectId, activeVideoId);
  if (!isCurrentProject(projectId, activeVideoId)) return accepted;
  const saved = normalizeObject(object);
  useProjectStore.setState((state) => ({ objects: state.objects.map(item => item.objectId === saved.objectId ? { ...item, finished: saved.finished } : item) }));
  if (change.accept || change.restore) await loadTracks();
  window.dispatchEvent(new Event("video-stats-changed"));
  return accepted;
}

/** F: the selected object is finished, its out-of-date masks included. Again: open it. */
export async function toggleFinished() {
  const found = target();
  if (!found) return;
  const { ref, track, last, finished } = found;
  try {
    if (finished) {
      await put(ref, { finished: false });
      record({ text: () => `opening ${nameOf(ref)} again`, ref, undo: () => put(ref, { finished: true }), redo: () => put(ref, { finished: false }) });
      say(`#${ref.id} is open again.`);
      return;
    }
    let rows = await put(ref, { finished: true, accept: [0, last] });
    record({ text: () => `${nameOf(ref)} marked as finished`, ref, undo: () => put(ref, { finished: false, restore: rows }), redo: async () => { rows = await put(ref, { finished: true, accept: [0, last] }); } });
    const left = framesLeft(track, last);
    say(`#${ref.id} is finished; Propagate leaves it alone.${rows.length ? ` ${rows.length} out-of-date masks are kept as they are.` : ""}${left ? ` ${left} frames after its first mask were never tracked.` : ""} F opens it again.`);
  } catch (error) { say(requestError(error)); }
}

/** C: the out-of-date masks around this frame are good. all: every one of this object. */
export async function acceptMasks(all: boolean) {
  const found = target();
  if (!found) return;
  const { ref, track, last, frame } = found;
  const stale = track?.stale ?? [];
  const range: FrameRange | undefined = all ? (stale.length ? [0, last] : undefined) : stale.find(([from, to]) => from <= frame && frame <= to);
  if (!range) { say(stale.length ? `The mask on this frame is not out of date. Shift+C accepts all ${countFrames(stale)} of #${ref.id}.` : `#${ref.id} has no out-of-date masks.`); return; }
  try {
    let rows = await put(ref, { accept: range });
    record({ text: () => `accepted masks of ${nameOf(ref)}`, ref, frame, undo: () => put(ref, { restore: rows }), redo: async () => { rows = await put(ref, { accept: range }); } });
    say(`${rows.length} masks of #${ref.id} are up to date now${all ? "" : ` (frames ${range[0]}–${range[1]})`}. Ctrl+Z undoes it.`);
  } catch (error) { say(requestError(error)); }
}
