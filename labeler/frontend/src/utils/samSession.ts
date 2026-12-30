import { getProject } from "../api/project";
import { invalidateFrameAnnotations } from "../api/annotation";
import { segmentFrame, startSession } from "../api/sam";
import { useAnnotationStore } from "../store/annotationStore";
import { useClassStore } from "../store/classStore";
import { refOf } from "../store/historyStore";
import { useProjectStore } from "../store/projectStore";
import { recordToken } from "../store/tokenEdits";
import { isRunning } from "../store/propagationStore";
import { normalizeObject, isCurrentProject } from "./project";
import { requestError, say } from "./say";

let starting: Promise<string> | undefined;

/** The open video's SAM session, started if there is none. */
export function ensureSession(projectId: string, videoId?: string): Promise<string> {
  const current = useAnnotationStore.getState().sessionId;
  if (current) return Promise.resolve(current);
  starting ??= (async () => {
    say("Starting the SAM session…");
    const session = await startSession(projectId, videoId);
    if (!isCurrentProject(projectId, videoId)) throw new Error("The video changed while the session was starting.");
    const store = useAnnotationStore.getState();
    store.setSession(session.session_id, session.backend);
    store.resetSessionObjects();
    store.addSessionObjectIds(session.object_ids);
    store.setSamDevice(session.device);
    say(session.fallback_error ?? `Session ready: ${session.backend} on ${session.device}`);
    return session.session_id;
  })().finally(() => { starting = undefined; });
  return starting;
}

let searching = false;

/** Text or box prompt: SAM finds every match on this frame. */
export async function findAll(newClass: string) {
  const project = useProjectStore.getState().project;
  const { frameIndex, box, textPrompt } = useAnnotationStore.getState();
  const text = textPrompt.trim();
  if (!project || searching) return;
  if (!box && !text) { say("Type a text prompt (T) or draw a box (Q) first. For single objects just click on the video."); return; }
  if (isRunning()) { say("Propagation is running. Stop it first (G)."); return; }
  const { projectId, activeVideoId: videoId } = project;
  searching = true;
  try {
    const sessionId = await ensureSession(projectId, videoId);
    say("Looking for matches…");
    const response = await segmentFrame(projectId, { session_id: sessionId, frame_index: frameIndex, box, points: [], text: text || undefined,
      category: useClassStore.getState().classes.includes(text) ? text : newClass || undefined }, videoId);
    const ids = Object.keys(response.objects ?? {}).map(Number);
    const fresh = await getProject(projectId, videoId);
    if (!isCurrentProject(projectId, videoId)) return;
    const store = useProjectStore.getState();
    store.setObjects(Object.values(fresh.annotations.objects).map(normalizeObject));
    store.setSelectedObjectId(ids[0]);
    recordToken(response.undo, ids.map(id => refOf(id)), () => `search for ${text ? `"${text}"` : "a box"}`, frameIndex);
    const annotation = useAnnotationStore.getState();
    if (response.session_reset) annotation.resetSessionObjects();
    annotation.addSessionObjectIds(ids);
    invalidateFrameAnnotations(projectId, frameIndex, videoId);
    annotation.clearPrompts();
    annotation.refreshOverlay();
    window.dispatchEvent(new Event("video-stats-changed"));
    say(`Found ${ids.length} object${ids.length === 1 ? "" : "s"}.${response.session_reset ? " Tracking restarted with them; earlier objects keep their masks. Click on one to track it again." : ""}`);
  } catch (error) {
    say(requestError(error));
  } finally {
    searching = false;
  }
}
