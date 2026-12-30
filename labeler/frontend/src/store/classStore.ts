// label_ui_kit: the fixed class list (from the server) and the class of the selected or next object.
import { create } from "zustand";
import { updateObject } from "../api/project";
import { isCurrentProject, normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { setNewClass, useClickStore } from "./clickStore";
import { nameOf, record, refOf } from "./historyStore";
import { useProjectStore } from "./projectStore";

export const useClassStore = create<{ classes: string[] }>(() => ({ classes: [] }));

export function setClasses(classes: string[]) {
  useClassStore.setState({ classes });
  if (!classes.includes(useClickStore.getState().newClass)) setNewClass("");  // a name typed before the list was fixed
}

/** keep: it can be undone. */
export async function setObjectClass(objectId: number, category: string, keep = true) {
  const { project } = useProjectStore.getState();
  if (!project) return;
  const show = (change: { category: string }) => useProjectStore.setState((state) => ({ objects: state.objects.map(item => item.objectId === objectId ? { ...item, ...change } : item) }));
  if (objectId < 0) { show({ category }); return; }  // SAM is still making it; the click store sends the class along
  const before = useProjectStore.getState().objects.find(item => item.objectId === objectId)?.category;
  if (before === category) return;
  const ref = refOf(objectId);
  const put = async (to: string) => {
    const saved = normalizeObject(await updateObject(project.projectId, ref.id, { category: to }, project.activeVideoId));
    if (isCurrentProject(project.projectId, project.activeVideoId)) useProjectStore.setState((state) => ({ objects: state.objects.map(item => item.objectId === saved.objectId ? { ...item, category: saved.category } : item) }));
  };
  try {
    await put(category);
    if (before !== undefined && keep) record({ text: () => `class of ${nameOf(ref)}`, ref, undo: () => put(before), redo: () => put(category) }, `${project.projectId}:${project.activeVideoId ?? ""}`);
  } catch (error) { say(requestError(error)); }
}

/** Shift+number: class of the selected object, and of the objects clicked after it. */
export function pickClass(index: number) {
  const category = useClassStore.getState().classes[index];
  if (!category) return;
  setNewClass(category);
  const { selectedObjectId } = useProjectStore.getState();
  if (selectedObjectId !== undefined) void setObjectClass(selectedObjectId, category);
  say(selectedObjectId === undefined ? `New objects are now: ${category}` : `${selectedObjectId > 0 ? `#${selectedObjectId}` : "This object"} is ${category}. New objects too.`);
}
