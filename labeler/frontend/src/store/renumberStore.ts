// label_ui_kit: close the gaps that deleted objects leave in the numbers. Masks, classes, clicks and undo stay with their object.
import { invalidateVideoAnnotations } from "../api/annotation";
import { renumberObjects } from "../api/sam";
import { isCurrentProject, normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { moveClicks, useClickStore } from "./clickStore";
import { moveRefs } from "./historyStore";
import { useProjectStore } from "./projectStore";
import { isRunning, usePropagationStore } from "./propagationStore";
import { loadTracks } from "./trackStore";

export async function closeNumberGaps() {
  const { project, objects } = useProjectStore.getState();
  if (!project) return;
  if (isRunning()) { say("Propagation is running. Stop it first (G); nothing done so far is lost."); return; }
  if (useClickStore.getState().busy.length) { say("SAM is still working on your click. Try again in a moment."); return; }
  const moves = objects.map(item => item.objectId).sort((a, b) => a - b).flatMap((id, index) => id === index + 1 ? [] : [`#${id} → #${index + 1}`]);
  const shown = moves.length > 12 ? [...moves.slice(0, 11), `and ${moves.length - 11} more`] : moves;
  if (!window.confirm(`Close the gaps in the object numbers?\n\n${shown.join("\n")}\n\nMasks, classes and clicks stay with their object. Its color and line style follow the new number. This cannot be undone.`)) return;

  const { projectId, activeVideoId } = project;
  // nothing may use an old number while the server hands out new ones
  usePropagationStore.setState({ renumbering: true });
  document.body.inert = true;
  try {
    const { moved, objects: renumbered } = await renumberObjects(projectId, useAnnotationStore.getState().sessionId, activeVideoId);
    invalidateVideoAnnotations(projectId, activeVideoId);
    if (!isCurrentProject(projectId, activeVideoId)) return;
    const now = (id: number) => moved[id] ?? id;
    moveClicks(now);
    moveRefs(now);
    useProjectStore.setState((state) => ({ objects: renumbered.map(normalizeObject), selectedObjectId: state.selectedObjectId === undefined ? undefined : now(state.selectedObjectId) }));
    useAnnotationStore.setState((state) => ({ sessionObjectIds: state.sessionObjectIds.map(now) }));
    await loadTracks();
    useAnnotationStore.getState().refreshOverlay();
    say(`Objects are numbered 1 to ${renumbered.length}.`);
  } catch (error) {
    say(requestError(error));
  } finally {
    document.body.inert = false;
    usePropagationStore.setState({ renumbering: false });
  }
}
