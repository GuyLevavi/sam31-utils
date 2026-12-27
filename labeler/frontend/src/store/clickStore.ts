// label_ui_kit: click-to-segment. Every click is sent to SAM at once; clicks made while SAM is busy are
// shown straight away and sent together. SAM needs all points of an object on a frame each time, so the
// full set is kept per object and frame. An object made by a click has a negative id until SAM returns.
import { create } from "zustand";
import { invalidateFrameAnnotations, invalidateVideoAnnotations } from "../api/annotation";
import { deleteObject, forgetClicks } from "../api/project";
import { getVideoSession, segmentFrame } from "../api/sam";
import type { PointPrompt, TrackedObject } from "../types/annotation";
import type { ProjectInfo } from "../types/project";
import { isCurrentProject, normalizeObject } from "../utils/project";
import { ensureSession } from "../utils/samSession";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { setObjectClass } from "./classStore";
import { useProjectStore } from "./projectStore";
import { changeBlocked, joinRun, unqueueObject, usePropagationStore } from "./propagationStore";
import { countFrames, inRanges, loadTracks, useTrackStore } from "./trackStore";

type PointSets = Record<number, Record<number, PointPrompt[]>>;  // object -> frame -> points
interface Job { objectId: number; frameIndex: number; scope?: string }
interface ClickState { points: PointSets; busy: Job[]; newClass: string }

export const useClickStore = create<ClickState>(() => ({ points: {}, busy: [], newClass: read("newObjectClass") }));

let owner = "";
let confirmed: PointSets = {};
let history: Job[] = [];
let queue: Job[] = [];
let pumping = false;
let nextTemporary = -1;

export function setNewClass(newClass: string) {
  useClickStore.setState({ newClass });
  try { localStorage.setItem("newObjectClass", newClass); } catch { /* private mode */ }
}

/** Take over the clicks saved on the server whenever nothing is waiting to be sent. */
useTrackStore.subscribe((state) => {
  if (state.owner !== owner) { owner = state.owner; history = []; queue = []; }
  if (pumping || queue.length) return;
  confirmed = {};
  for (const [objectId, track] of Object.entries(state.tracks)) {
    confirmed[Number(objectId)] = Object.fromEntries(Object.entries(track.points ?? {}).map(([frame, points]) => [Number(frame), points]));
  }
  useClickStore.setState({ points: confirmed });
});

export function addClick(target: "current" | "new", point: PointPrompt) {
  const project = useProjectStore.getState().project;
  if (!project) return;
  const blocked = changeBlocked(true);
  if (blocked) { say(blocked); return; }
  const frameIndex = useAnnotationStore.getState().frameIndex;
  let objectId = target === "current" ? useProjectStore.getState().selectedObjectId : undefined;
  if (objectId === undefined) {
    if (point.label !== 1) { say("Select an object first: right click cuts away from its mask."); return; }
    objectId = addTemporaryObject(frameIndex);
  }
  const existing = useClickStore.getState().points[objectId]?.[frameIndex] ?? [];
  if (point.label !== 1 && !existing.length && !inRanges(useTrackStore.getState().tracks[objectId]?.masks, frameIndex)) {
    say("This object has no mask on this frame to cut from. Left click on it first.");
    return;
  }
  if (!usePropagationStore.getState().run) usePropagationStore.setState({ message: "" });
  if (inRanges(useTrackStore.getState().tracks[objectId]?.absent, frameIndex)) say(`#${objectId} is back in the picture from frame ${frameIndex}. Ctrl+Z undoes it.`);
  setPoints(objectId, frameIndex, [...existing, point]);
  history.push({ objectId, frameIndex });
  enqueue({ objectId, frameIndex });
}

/** A click on a point removes it; if the object is not tracked now, it means "track this again" instead. */
export function clickPoint(objectId: number, frameIndex: number, index: number) {
  if (objectId > 0 && !useAnnotationStore.getState().sessionObjectIds.includes(objectId)) {
    const blocked = changeBlocked(true);
    if (blocked) { say(blocked); return; }
    enqueue({ objectId, frameIndex });
  } else removeClick(objectId, frameIndex, index);
}

function removeClick(objectId: number, frameIndex: number, index: number) {
  const blocked = changeBlocked(true);
  if (blocked) { say(blocked); return; }
  const points = useClickStore.getState().points[objectId]?.[frameIndex];
  if (!points?.[index]) return;
  setPoints(objectId, frameIndex, points.filter((_, item) => item !== index));
  const last = history.map(item => item.objectId === objectId && item.frameIndex === frameIndex).lastIndexOf(true);
  if (last >= 0) history.splice(last, 1);
  enqueue({ objectId, frameIndex });
}

/** Undo the last click. Returns false when there is none, so other undo handlers can have the key. */
export function undoClick(): boolean {
  const last = history[history.length - 1];
  if (!last) return false;
  const points = useClickStore.getState().points[last.objectId]?.[last.frameIndex] ?? [];
  if (!points.length) { history.pop(); return undoClick(); }
  if (useAnnotationStore.getState().frameIndex !== last.frameIndex) useAnnotationStore.getState().setFrameIndex(last.frameIndex);
  removeClick(last.objectId, last.frameIndex, points.length - 1);
  return true;
}

function addTemporaryObject(frameIndex: number): number {
  const id = nextTemporary;
  nextTemporary -= 1;
  const store = useProjectStore.getState();
  const object: TrackedObject = { objectId: id, trackId: id, category: useClickStore.getState().newClass || NEW_OBJECT, color: [255, 190, 11], visible: true, locked: false, createdFrame: frameIndex };
  useProjectStore.setState({ objects: [...store.objects, object], selectedObjectId: id });
  return id;
}

function setPoints(objectId: number, frameIndex: number, points: PointPrompt[]) {
  useClickStore.setState((state) => ({ points: withPoints(state.points, objectId, frameIndex, points) }));
}

function withPoints(sets: PointSets, objectId: number, frameIndex: number, points: PointPrompt[]): PointSets {
  return { ...sets, [objectId]: { ...sets[objectId], [frameIndex]: points } };
}

function enqueue(job: Job) {
  job.scope = scopeOf(useProjectStore.getState().project);
  if (!queue.some(item => item.objectId === job.objectId && item.frameIndex === job.frameIndex)) queue.push(job);
  void pump();
}

const scopeOf = (project?: ProjectInfo) => project ? `${project.projectId}:${project.activeVideoId ?? ""}` : "";

async function pump() {
  if (pumping) return;
  pumping = true;
  try {
    while (queue.length) {
      const project = useProjectStore.getState().project;
      const job = queue.shift()!;
      if (!project || job.scope !== scopeOf(project)) continue;  // the user moved on to another video
      useClickStore.setState({ busy: [job, ...queue] });
      try {
        const points = useClickStore.getState().points[job.objectId]?.[job.frameIndex] ?? [];
        if (points.length) await segment(project.projectId, project.activeVideoId, job, points);
        else await clearFrame(project.projectId, project.activeVideoId, job);
      } catch (error) {
        if (!isCurrentProject(project.projectId, project.activeVideoId)) continue;
        revert(job);
        say(requestError(error));
        await syncSessionObjects(project.projectId, project.activeVideoId);
      }
    }
  } finally {
    pumping = false;
    useClickStore.setState({ busy: [] });
  }
  await loadTracks();
  window.dispatchEvent(new Event("video-stats-changed"));
}

/** A failed click can leave the object out of the SAM session (it was being restarted): show what is really tracked. */
async function syncSessionObjects(projectId: string, videoId?: string) {
  try {
    const { session } = await getVideoSession(projectId, videoId);
    const store = useAnnotationStore.getState();
    if (!session || session.session_id !== store.sessionId || !isCurrentProject(projectId, videoId)) return;
    store.resetSessionObjects();
    store.addSessionObjectIds(session.object_ids);
  } catch { /* the session poll catches up */ }
}

async function segment(projectId: string, videoId: string | undefined, job: Job, points: PointPrompt[]) {
  const sessionId = await ensureSession(projectId, videoId);
  const isNew = job.objectId < 0;
  const sentClass = isNew ? chosenClass(job.objectId) : undefined;
  const response = await segmentFrame(projectId, { session_id: sessionId, frame_index: job.frameIndex, points,
    object_id: isNew ? undefined : job.objectId, category: sentClass }, videoId);
  if (!isCurrentProject(projectId, videoId)) return;
  const [key, result] = Object.entries<any>(response.objects)[0]; // eslint-disable-line @typescript-eslint/no-explicit-any
  const objectId = Number(key);
  const lateClass = isNew ? chosenClass(job.objectId) : undefined;  // picked while SAM was working
  if (isNew) adopt(job.objectId, objectId);
  upsertObject(normalizeObject(result.object), isNew ? job.objectId : objectId);
  if (lateClass && lateClass !== sentClass) await setObjectClass(objectId, lateClass);
  confirmed = withPoints(confirmed, objectId, job.frameIndex, points);
  const store = useAnnotationStore.getState();
  store.addSessionObjectIds([objectId]);
  joinRun(objectId);
  invalidateFrameAnnotations(projectId, job.frameIndex, videoId);
  store.refreshOverlay();
}

/** The last click on a frame was removed. A mask tracked there before the clicks comes back.
 *  When SAM's session does the tracking it cannot forget one frame, so the object is prompted again from its other clicks. */
async function clearFrame(projectId: string, videoId: string | undefined, job: Job) {
  if (job.objectId < 0) { dropObject(job.objectId); return; }
  const { sessionId, sessionObjectIds } = useAnnotationStore.getState();
  const others = Object.entries(useClickStore.getState().points[job.objectId] ?? {}).filter(([frame, points]) => Number(frame) !== job.frameIndex && points.length > 0);
  const track = useTrackStore.getState().tracks[job.objectId];
  if (!others.length && countFrames(track?.masks) <= 1) {
    await deleteObject(projectId, job.objectId, videoId, sessionId);
    dropObject(job.objectId);
    say("Click undone; its object was removed.");
  } else {
    const tracked = sessionId !== undefined && sessionObjectIds.includes(job.objectId);
    const left = await forgetClicks(projectId, job.objectId, job.frameIndex, videoId, tracked ? sessionId : undefined);
    if (!left.tracked) useAnnotationStore.getState().removeSessionObjectId(job.objectId);
    if (tracked && !left.from_masks) for (const [frame, points] of others) {
      await segmentFrame(projectId, { session_id: sessionId, frame_index: Number(frame), object_id: job.objectId, points, retrack: true }, videoId);
      useAnnotationStore.getState().addSessionObjectIds([job.objectId]);
    }
    say(others.length || left.tracked ? usePropagationStore.getState().run ? "Click removed. Propagate fills the frame again." : "Click removed. Propagate (G) if this frame needs filling again." : `Click removed. Object #${job.objectId} is no longer tracked; click on it to track it again.`);
  }
  if (isCurrentProject(projectId, videoId)) {
    invalidateVideoAnnotations(projectId, videoId);
    useAnnotationStore.getState().refreshOverlay();
  }
}

const NEW_OBJECT = "new object";

/** Class picked for an object SAM has not returned yet. */
function chosenClass(objectId: number): string | undefined {
  const category = useProjectStore.getState().objects.find(item => item.objectId === objectId)?.category;
  return category === NEW_OBJECT ? undefined : category;
}

function adopt(temporary: number, objectId: number) {
  const move = (job: Job) => { if (job.objectId === temporary) job.objectId = objectId; };
  queue.forEach(move);
  history.forEach(move);
  useClickStore.setState((state) => {
    const { [temporary]: moved, ...rest } = state.points;
    return { points: { ...rest, [objectId]: moved ?? {} } };
  });
}

/** The objects got other numbers. */
export function moveClicks(now: (objectId: number) => number) {
  const move = (sets: PointSets): PointSets => Object.fromEntries(Object.entries(sets).map(([id, frames]) => [now(Number(id)), frames]));
  confirmed = move(confirmed);
  history = history.map(job => ({ ...job, objectId: now(job.objectId) }));
  useClickStore.setState((state) => ({ points: move(state.points) }));
}

function upsertObject(object: TrackedObject, replaces: number) {
  useProjectStore.setState((state) => ({
    objects: state.objects.some(item => item.objectId === replaces) ? state.objects.map(item => item.objectId === replaces ? object : item)
      : state.objects.some(item => item.objectId === object.objectId) ? state.objects : [...state.objects, object],
    selectedObjectId: state.selectedObjectId === replaces ? object.objectId : state.selectedObjectId
  }));
}

function dropObject(objectId: number) {
  const project = useProjectStore.getState().project;
  if (project) unqueueObject(project.projectId, project.activeVideoId, objectId);
  useProjectStore.setState((state) => {
    const objects = state.objects.filter(item => item.objectId !== objectId);
    return { objects, selectedObjectId: state.selectedObjectId === objectId ? objects[objects.length - 1]?.objectId : state.selectedObjectId };
  });
  useClickStore.setState((state) => { const { [objectId]: _gone, ...points } = state.points; return { points }; });
  history = history.filter(item => item.objectId !== objectId);
  queue = queue.filter(item => item.objectId !== objectId);
  if (objectId > 0) useAnnotationStore.getState().removeSessionObjectId(objectId);
}

function revert(job: Job) {
  if (job.objectId < 0) { dropObject(job.objectId); return; }
  setPoints(job.objectId, job.frameIndex, confirmed[job.objectId]?.[job.frameIndex] ?? []);
}

function read(key: string): string {
  try { return localStorage.getItem(key) ?? ""; } catch { return ""; }
}
