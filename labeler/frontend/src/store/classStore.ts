// label_ui_kit: the fixed class list (from the server) and the class of the selected or next object.
import { create } from "zustand";
import { updateObject } from "../api/project";
import { normalizeObject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { setNewClass, useClickStore } from "./clickStore";
import { useProjectStore } from "./projectStore";

export const useClassStore = create<{ classes: string[] }>(() => ({ classes: [] }));

export function setClasses(classes: string[]) {
  useClassStore.setState({ classes });
  if (!classes.includes(useClickStore.getState().newClass)) setNewClass("");  // a name typed before the list was fixed
}

export async function setObjectClass(objectId: number, category: string) {
  const { project } = useProjectStore.getState();
  if (!project) return;
  const show = (change: { category: string }) => useProjectStore.setState((state) => ({ objects: state.objects.map(item => item.objectId === objectId ? { ...item, ...change } : item) }));
  if (objectId < 0) { show({ category }); return; }  // SAM is still making it; the click store sends the class along
  try {
    show(normalizeObject(await updateObject(project.projectId, objectId, { category }, project.activeVideoId)));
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
