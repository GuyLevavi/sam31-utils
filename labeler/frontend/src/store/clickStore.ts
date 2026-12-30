// label_ui_kit: click-to-segment. Every click is sent to SAM at once; clicks made while SAM is busy are
// shown straight away and sent together. SAM needs all points of an object on a frame each time, so the
// full set is kept per object and frame. An object made by a click has a negative id until SAM returns.
import { create } from "zustand";
import { api } from "../api/client";
import { invalidateFrameAnnotations, invalidateVideoAnnotations } from "../api/annotation";
import { deleteObject, forgetClicks, getProject } from "../api/project";
import { segmentFrame } from "../api/sam";
import type { PointPrompt, TrackedObject } from "../types/annotation";
import type { ProjectInfo } from "../types/project";
import { isCurrentProject, normalizeObject } from "../utils/project";
import { ensureSession } from "../utils/samSession";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { setObjectClass } from "./classStore";
import { connected, isOffline } from "./connectionStore";
import { clipKey, forgetRef, moveRef, nameOf, record, refOf, unrecord, type Edit } from "./historyStore";
import { useProjectStore } from "./projectStore";
import { changeBlocked, joinRun, unqueueObject, usePropagationStore } from "./propagationStore";
import { finishedText } from "./reviewStore";
import { clicksDone, isRefused, swapToken, syncSessionObjects } from "./tokenEdits";
import { countFrames, inRanges, loadTracks, useTrackStore, type Track } from "./trackStore";
import { pictureIsCurrent } from "./viewStore";

type PointSets = Record<number, Record<number, PointPrompt[]>>;  // object -> frame -> points
interface Job { objectId: number; frameIndex: number; scope?: string; tries?: number; below?: string; edits: ClickEdit[] }  // below: what the first click on the frame replaced
interface ClickEdit extends Edit { token?: string; fresh?: boolean }  // fresh: SAM has not answered yet; token: brings back what it changed
interface ClickState { points: PointSets; busy: Job[]; newClass: string }

export const useClickStore = create<ClickState>(() => ({ points: {}, busy: [], newClass: read("newObjectClass") }));

let owner = "";
let confirmed: PointSets = {};
let queue: Job[] = [];
let pumping = false;
let nextTemporary = -1;

export function setNewClass(newClass: string) {
  useClickStore.setState({ newClass });
  try { localStorage.setItem("newObjectClass", newClass); } catch { /* private mode */ }
}

/** Take over the clicks saved on the server whenever nothing is waiting to be sent. */
useTrackStore.subscribe((state) => {
  if (state.owner !== owner) { owner = state.owner; queue = []; }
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
  const blocked = changeBlocked(true) ?? (target === "current" ? finishedText(useProjectStore.getState().selectedObjectId) : undefined);
  if (blocked) { say(blocked); return; }
  const frameIndex = useAnnotationStore.getState().frameIndex;
  if (!pictureIsCurrent()) { say(`Frame ${frameIndex} is still loading. Click again when it is shown.`); return; }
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
  change(objectId, frameIndex, existing, [...existing, point], "click on");
}

/** Show the new points, send them, and make it an edit that can be undone. */
function change(objectId: number, frameIndex: number, before: PointPrompt[], after: PointPrompt[], what: string) {
  const ref = refOf(objectId);
  let category = objectOf(objectId)?.category;
  const created = objectId < 0 && !before.length;
  const set = async (points: PointPrompt[]) => {
    const token = edit.token;
    edit.token = undefined;
    if (token) {
      try {
        edit.token = await swapToken(token, [ref]);
      } catch (error) {
        if (!isRefused(error) || !objectOf(ref.id)) { edit.token = token; throw error; }
      }
      if (edit.token) return;
    }
    if (!objectOf(ref.id)) {  // it went with its last click
      if (!points.length) return;
      moveRef(ref, addTemporaryObject(frameIndex, category));
    } else category = objectOf(ref.id)!.category;
    // Propagate has been there since, or clicks were sent together: SAM gets the points as they were, newer masks stay
    setPoints(ref.id, frameIndex, points);
    enqueue({ objectId: ref.id, frameIndex, edits: [edit], below: points.length || created ? undefined : token });
  };
  const edit: ClickEdit = { fresh: true, text: () => `${what} ${nameOf(ref)}`, ref, frame: frameIndex, sam: true, ready: () => clicksDone(ref), undo: () => set(before), redo: () => set(after) };
  setPoints(objectId, frameIndex, after);
  record(edit);
  enqueue({ objectId, frameIndex, edits: [edit] });
}

/** A click on a point removes it; if the object is not tracked now, it means "track this again" instead. */
export function clickPoint(objectId: number, frameIndex: number, index: number) {
  if (objectId > 0 && !useAnnotationStore.getState().sessionObjectIds.includes(objectId)) {
    const blocked = changeBlocked(true) ?? finishedText(objectId);
    if (blocked) { say(blocked); return; }
    enqueue({ objectId, frameIndex, edits: [] });
  } else removeClick(objectId, frameIndex, index);
}

function removeClick(objectId: number, frameIndex: number, index: number) {
  const blocked = changeBlocked(true) ?? finishedText(objectId);
  if (blocked) { say(blocked); return; }
  const points = useClickStore.getState().points[objectId]?.[frameIndex];
  if (!points?.[index] || !pictureIsCurrent()) return;
  change(objectId, frameIndex, points, points.filter((_, item) => item !== index), "removed click on");
}

const objectOf = (id: number) => useProjectStore.getState().objects.find(item => item.objectId === id);

function addTemporaryObject(frameIndex: number, category = useClickStore.getState().newClass || NEW_OBJECT): number {
  const id = nextTemporary;
  nextTemporary -= 1;
  const store = useProjectStore.getState();
  const object: TrackedObject = { objectId: id, trackId: id, category, color: [255, 190, 11], visible: true, locked: false, createdFrame: frameIndex };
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
  const same = queue.find(item => item.objectId === job.objectId && item.frameIndex === job.frameIndex);
  if (same) { same.edits.push(...job.edits); same.below = job.below; }
  else queue.push(job);
  if (pumping) useClickStore.setState((state) => ({ busy: [...state.busy.filter(item => !queue.includes(item)), ...queue] }));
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
        job.edits.forEach(edit => { edit.fresh = false; });
      } catch (error) {
        if (!isCurrentProject(project.projectId, project.activeVideoId)) continue;
        if (isOffline(error) && (job.tries ?? 0) < TRIES) {  // the click stays on screen and is sent when the labeler is back
          job.tries = (job.tries ?? 0) + 1;
          await connected();
          if (job.scope === scopeOf(useProjectStore.getState().project) && !await arrived(project.projectId, project.activeVideoId, job)) queue.unshift(job);
          continue;
        }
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

const TRIES = 5;

/** Did the labeler make the new object although its answer was lost? */
async function arrived(projectId: string, videoId: string | undefined, job: Job): Promise<boolean> {
  if (job.objectId >= 0) return false;  // sending the same points again changes nothing
  try {
    const { annotations } = await getProject(projectId, videoId);
    const known = new Set(useProjectStore.getState().objects.map(item => item.objectId));
    const fresh = Object.values<any>(annotations.objects).map(normalizeObject).filter(item => !known.has(item.objectId)); // eslint-disable-line @typescript-eslint/no-explicit-any
    if (!fresh.length) return false;
    const params = videoId ? { video_id: videoId } : undefined;
    const { data } = await api.get<{ objects: Record<number, Track> }>(`/projects/${projectId}/annotations/tracks`, { params });
    const [first] = useClickStore.getState().points[job.objectId]?.[job.frameIndex] ?? [];
    const made = fresh.find(({ objectId }) => { const saved = data.objects[objectId]?.points?.[job.frameIndex]?.[0]; return first && saved && saved.x === first.x && saved.y === first.y; });
    if (!made) return false;
    const temporary = job.objectId;
    adopt(temporary, made.objectId);
    upsertObject(made, temporary);
    enqueue({ ...job, objectId: made.objectId });  // points added while it was away, and SAM's session if that is new
    return true;
  } catch { return false; }
}

/** One token covers one edit. Several clicks sent together are taken back one by one, by their points. */
function keepToken(job: Job, token?: string | null) {
  if (job.edits.length === 1) job.edits[0].token = token ?? undefined;
}

async function segment(projectId: string, videoId: string | undefined, job: Job, points: PointPrompt[]) {
  const sessionId = await ensureSession(projectId, videoId);
  const temporary = job.objectId;
  const isNew = temporary < 0;
  const sentClass = isNew ? chosenClass(job.objectId) : undefined;
  const response = await segmentFrame(projectId, { session_id: sessionId, frame_index: job.frameIndex, points,
    object_id: isNew ? undefined : job.objectId, category: sentClass }, videoId);
  if (!isCurrentProject(projectId, videoId)) return;
  const [key, result] = Object.entries<any>(response.objects)[0]; // eslint-disable-line @typescript-eslint/no-explicit-any
  const objectId = Number(key);
  const lateClass = isNew ? chosenClass(job.objectId) : undefined;  // picked while SAM was working
  if (isNew) adopt(temporary, objectId);
  upsertObject(normalizeObject(result.object), isNew ? temporary : objectId);
  if (lateClass && lateClass !== sentClass) await setObjectClass(objectId, lateClass, false);
  keepToken(job, response.undo);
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
  if (job.objectId < 0) { job.edits.forEach(edit => unrecord(edit)); dropObject(job.objectId); return; }
  const { sessionId, sessionObjectIds } = useAnnotationStore.getState();
  const others = Object.entries(useClickStore.getState().points[job.objectId] ?? {}).filter(([frame, points]) => Number(frame) !== job.frameIndex && points.length > 0);
  await loadTracks();  // it may have masks that were drawn a moment ago
  const track = useTrackStore.getState().tracks[job.objectId];
  if (!others.length && !job.below && countFrames(track?.masks) <= 1) {
    const { undo } = await deleteObject(projectId, job.objectId, videoId, sessionId);
    keepToken(job, undo);
    if (!isCurrentProject(projectId, videoId)) return;
    dropObject(job.objectId);
    say("Click undone; its object is removed with it. Ctrl+Y brings both back.");
  } else {
    const tracked = sessionId !== undefined && sessionObjectIds.includes(job.objectId);
    const left = await forgetClicks(projectId, job.objectId, job.frameIndex, videoId, tracked ? sessionId : undefined, job.below);
    keepToken(job, left.undo);
    if (!left.tracked) useAnnotationStore.getState().removeSessionObjectId(job.objectId);
    if (tracked && !left.from_masks) for (const [frame, points] of others) {
      await segmentFrame(projectId, { session_id: sessionId, frame_index: Number(frame), object_id: job.objectId, points, retrack: true }, videoId);
      useAnnotationStore.getState().addSessionObjectIds([job.objectId]);
    }
    say(others.length || left.tracked ? usePropagationStore.getState().run ? "Click removed. Propagate fills the frame again." : "Click removed. Propagate (G) if this frame needs filling again." : `Click removed. Object #${job.objectId} is no longer tracked; click on it to track it again.`);
  }
  if (isCurrentProject(projectId, videoId)) {
    confirmed = withPoints(confirmed, job.objectId, job.frameIndex, []);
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
  useClickStore.getState().busy.forEach(move);
  moveRef(refOf(temporary), objectId);
  useClickStore.setState((state) => {
    const { [temporary]: moved, ...rest } = state.points;
    return { points: { ...rest, [objectId]: moved ?? {} } };
  });
}

/** Frames that were clicked on, drawn or found, with the clicks SAM has not answered yet. */
export function keyFrames(track: Track | undefined, points: Record<number, PointPrompt[]> | undefined): number[] {
  const gone = new Set(Object.entries(points ?? {}).filter(([, list]) => !list.length).map(([frame]) => Number(frame)));
  const clicked = Object.entries(points ?? {}).filter(([, list]) => list.length).map(([frame]) => Number(frame));
  return [...new Set([...(track?.keys ?? []).filter(frame => !gone.has(frame)), ...clicked])].sort((a, b) => a - b);
}

/** The objects got other numbers. */
export function moveClicks(now: (objectId: number) => number) {
  const move = (sets: PointSets): PointSets => Object.fromEntries(Object.entries(sets).map(([id, frames]) => [now(Number(id)), frames]));
  confirmed = move(confirmed);
  useClickStore.setState((state) => ({ points: move(state.points) }));
}

function upsertObject(object: TrackedObject, replaces: number) {
  useProjectStore.setState((state) => ({
    objects: state.objects.some(item => item.objectId === replaces) ? state.objects.map(item => item.objectId === replaces ? object : item)
      : state.objects.some(item => item.objectId === object.objectId) ? state.objects : [...state.objects, object],
    selectedObjectId: state.selectedObjectId === replaces ? object.objectId : state.selectedObjectId
  }));
}

/** The object is gone from the clip. */
export function dropObject(objectId: number) {
  const project = useProjectStore.getState().project;
  if (project) unqueueObject(project.projectId, project.activeVideoId, objectId);
  useProjectStore.setState((state) => {
    const objects = state.objects.filter(item => item.objectId !== objectId);
    return { objects, selectedObjectId: state.selectedObjectId === objectId ? objects[objects.length - 1]?.objectId : state.selectedObjectId };
  });
  useClickStore.setState((state) => { const { [objectId]: _gone, ...points } = state.points; return { points }; });
  forgetRef(objectId);
  queue = queue.filter(item => item.objectId !== objectId);
  if (objectId > 0) useAnnotationStore.getState().removeSessionObjectId(objectId);
}

/** Back to what SAM was last sent. What came to nothing is no edit. */
function revert(job: Job) {
  const lost = [job, ...queue.filter(item => item.objectId === job.objectId && (job.objectId < 0 || item.frameIndex === job.frameIndex))];
  lost.flatMap(item => item.edits).filter(edit => edit.fresh).forEach(edit => unrecord(edit, clipKey()));
  queue = queue.filter(item => !lost.includes(item));
  if (job.objectId < 0) { dropObject(job.objectId); return; }
  setPoints(job.objectId, job.frameIndex, confirmed[job.objectId]?.[job.frameIndex] ?? []);
}

function read(key: string): string {
  try { return localStorage.getItem(key) ?? ""; } catch { return ""; }
}
