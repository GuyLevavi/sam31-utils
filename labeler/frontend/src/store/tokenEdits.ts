// label_ui_kit: edits that remove or replace masks. The server keeps what was there under a token; swapping the token
// brings it back and returns another one that does the edit again.
import { undoEdit } from "../api/annotation";
import { deleteObject } from "../api/project";
import { getVideoSession } from "../api/sam";
import { isCurrentProject, normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { dropObject, useClickStore } from "./clickStore";
import { clipKey, moveRef, nameOf, record, refOf, type Edit, type Ref } from "./historyStore";
import { useProjectStore } from "./projectStore";
import { changeBlocked } from "./propagationStore";
import { finishedText } from "./reviewStore";
import { loadTracks } from "./trackStore";

/** Resolves once no click of this object, or of any, is on its way to SAM. */
export async function clicksDone(ref?: Ref): Promise<void> {
  const free = () => !useClickStore.getState().busy.some(job => !ref || job.objectId === ref.id);
  if (free()) return;
  await new Promise<void>(resolve => { const stop = useClickStore.subscribe(() => { if (free()) { stop(); resolve(); } }); });
}

/** The server no longer has what the edit replaced: it was restarted since. */
export const isRefused = (error: unknown) => (error as { response?: { status?: number } }).response?.status === 409;

/** Undefined: the objects were changed since, so nothing was done. */
export async function swapToken(token: string, refs: Ref[]): Promise<string | undefined> {
  const { project } = useProjectStore.getState();
  if (!project) throw new Error("No clip is open.");
  const { projectId, activeVideoId } = project;
  const key = clipKey();
  const { changed, undo, moved, gone, objects } = await undoEdit(projectId, token, activeVideoId, useAnnotationStore.getState().sessionId);
  if (changed) return undefined;
  for (const ref of refs) if (!gone.includes(ref.id)) moveRef(ref, moved[ref.id] ?? ref.id, key);
  if (!isCurrentProject(projectId, activeVideoId)) return undo;
  gone.forEach(dropObject);
  useProjectStore.setState((state) => ({ objects: [...objects.map(normalizeObject), ...state.objects.filter(item => item.objectId < 0)] }));
  await syncSessionObjects(projectId, activeVideoId);
  await showChange();
  return undo;
}

/** Masks changed on the server: show them. */
export async function showChange() {
  useAnnotationStore.getState().refreshOverlay();
  await loadTracks();
  window.dispatchEvent(new Event("video-stats-changed"));
}

/** What SAM's session really tracks now. */
export async function syncSessionObjects(projectId: string, videoId?: string) {
  try {
    const { session } = await getVideoSession(projectId, videoId);
    const store = useAnnotationStore.getState();
    if (!session || session.session_id !== store.sessionId || !isCurrentProject(projectId, videoId)) return;
    store.resetSessionObjects();
    store.addSessionObjectIds(session.object_ids);
  } catch { /* the session poll catches up */ }
}

/** Put an edit that is done already into the history. */
export function recordToken(token: string, refs: Ref[], text: () => string, frame?: number, key?: string) {
  let now = token;
  const swap = async () => { now = await swapToken(now, refs) ?? now; };
  const edit: Edit = { text, ref: refs.length === 1 ? refs[0] : undefined, frame, ready: () => clicksDone(), undo: swap, redo: swap };
  record(edit, key);
}

export async function removeObject(objectId: number) {
  const { project, objects } = useProjectStore.getState();
  if (!project || objectId < 0) return;
  const blocked = changeBlocked() ?? finishedText(objectId);
  if (blocked) { say(blocked); return; }
  const { projectId, activeVideoId } = project;
  const ref = refOf(objectId);
  const key = clipKey();
  const at = objects.findIndex(item => item.objectId === objectId);
  try {
    const { undo } = await deleteObject(projectId, objectId, activeVideoId, useAnnotationStore.getState().sessionId);
    recordToken(undo, [ref], () => `deletion of ${nameOf(ref)}`, undefined, key);
    if (!isCurrentProject(projectId, activeVideoId)) return;
    const selected = useProjectStore.getState().selectedObjectId === objectId;
    dropObject(objectId);
    if (selected) useProjectStore.setState((state) => ({ selectedObjectId: state.objects[Math.min(at, state.objects.length - 1)]?.objectId }));
    say(`#${objectId} is deleted. Ctrl+Z brings it back.`);
    await showChange();
  } catch (error) { say(requestError(error)); }
}
