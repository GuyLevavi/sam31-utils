// label_ui_kit: frames where an object is not in the picture: before its start, after its end, or single frames.
// Propagate never tracks it there. Masks on those frames are put aside by the server and return if this is taken back.
import { invalidateVideoAnnotations } from "../api/annotation";
import { api } from "../api/client";
import { isCurrentProject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { useClickStore } from "./clickStore";
import { useProjectStore } from "./projectStore";
import { record, refOf, nameOf, type Ref } from "./historyStore";
import { changeBlocked } from "./propagationStore";
import { finishedText } from "./reviewStore";
import { clicksDone, isRefused, swapToken } from "./tokenEdits";
import { inRanges, loadTracks, useTrackStore, type FrameRange } from "./trackStore";

export interface Span { start?: number; end?: number }  // first and last frame, where set

export function spanOf(absent: FrameRange[] | undefined, last: number): Span {
  const before = absent?.find(([from]) => from === 0);
  const after = absent?.find(([, to]) => to >= last);
  return { start: before && before[1] + 1, end: after && after[0] - 1 };
}

/** The object is first in the picture on this frame. On the frame that is already its start: no start. */
export function toggleStart() {
  const target = selected();
  if (!target) return;
  const { id, frame, absent, span } = target;
  const others = absent.filter(([from]) => from !== 0);
  if (span.start === frame || frame === 0) void save(id, others, `#${id} has no start frame now.`);
  else void save(id, [[0, frame - 1], ...clip(others, frame + 1, Infinity)], `#${id} starts on frame ${frame}. Propagate leaves the frames before it alone. I again undoes it.`);
}

/** The object is last in the picture on this frame. On the frame that is already its end: no end. */
export function toggleEnd() {
  const target = selected();
  if (!target) return;
  const { id, frame, last, absent, span } = target;
  const others = absent.filter(([, to]) => to < last);
  if (span.end === frame || frame === last) void save(id, others, `#${id} has no end frame now.`);
  else void save(id, [...clip(others, 0, frame - 1), [frame + 1, last]], `#${id} ends on frame ${frame}. Propagate stops there. O again undoes it.`);
}

/** Take the object off the current frame for good, or put it back. */
export function toggleAbsent(objectId?: number) {
  const target = selected(objectId);
  if (!target) return;
  const { id, frame, absent, span } = target;
  if (span.start !== undefined && frame < span.start) say(`#${id} starts on frame ${span.start}. Press I here to start it earlier.`);
  else if (span.end !== undefined && frame > span.end) say(`#${id} ends on frame ${span.end}. Press O here to end it later, or left click it if it is back.`);
  else if (inRanges(absent, frame)) void save(id, absent.flatMap(([from, to]): FrameRange[] => frame < from || frame > to ? [[from, to]] : pieces([[from, frame - 1], [frame + 1, to]])), `#${id} may be on frame ${frame} again.`);
  else void save(id, [...absent, [frame, frame]], `#${id} is not on frame ${frame}. Propagate leaves it that way. Delete again undoes it.`);
}

const pieces = (ranges: FrameRange[]) => ranges.filter(([from, to]) => from <= to);
const clip = (ranges: FrameRange[], low: number, high: number) => pieces(ranges.map(([from, to]) => [Math.max(from, low), Math.min(to, high)]));

function selected(objectId = useProjectStore.getState().selectedObjectId) {
  const { project } = useProjectStore.getState();
  if (!project?.frameCount) return undefined;
  if (objectId === undefined) { say("Select an object first."); return undefined; }
  const blocked = changeBlocked();
  if (blocked) { say(blocked); return undefined; }
  if (objectId < 0 || useClickStore.getState().busy.length) { say("SAM is still working on your click. Try again in a moment."); return undefined; }
  const finished = finishedText(objectId);
  if (finished) { say(finished); return undefined; }
  const last = project.frameCount - 1;
  const absent = useTrackStore.getState().tracks[objectId]?.absent ?? [];
  return { id: objectId, last, absent, span: spanOf(absent, last), frame: useAnnotationStore.getState().frameIndex };
}

async function save(objectId: number, ranges: FrameRange[], message: string) {
  const ref = refOf(objectId);
  const before = useTrackStore.getState().tracks[objectId]?.absent ?? [];
  try {
    let token = await put(ref, ranges);
    if (!token) return;
    const swap = async (otherwise: FrameRange[]) => { token = (token && await swapToken(token, [ref]).catch(error => { if (!isRefused(error)) throw error; return undefined; })) ?? await put(ref, otherwise); };
    record({ text: () => `start, end or "not here" of ${nameOf(ref)}`, ref, frame: useAnnotationStore.getState().frameIndex, ready: () => clicksDone(ref), undo: () => swap(before), redo: () => swap(ranges) });
    say(message);
  } catch (error) { say(requestError(error)); }
}

async function put(ref: Ref, ranges: FrameRange[]): Promise<string | undefined> {
  const { project } = useProjectStore.getState();
  if (!project) return undefined;
  const { projectId, activeVideoId } = project;
  const { data } = await api.put<{ undo: string }>(`/projects/${projectId}/annotations/absent/${ref.id}`, { ranges }, { params: activeVideoId ? { video_id: activeVideoId } : undefined });
  invalidateVideoAnnotations(projectId, activeVideoId);
  if (!isCurrentProject(projectId, activeVideoId)) return undefined;
  useAnnotationStore.getState().refreshOverlay();
  await loadTracks();
  window.dispatchEvent(new Event("video-stats-changed"));
  return data.undo;
}
