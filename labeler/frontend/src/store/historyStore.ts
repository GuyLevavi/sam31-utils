// label_ui_kit: undo and redo for everything that changes labels, one list per clip. What Propagate tracked is not in it.
import { create } from "zustand";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { useProjectStore } from "./projectStore";
import { changeBlocked } from "./propagationStore";

/** An object in the history. Its number changes when it is made again after an undo, or renumbered. */
export interface Ref { id: number }
export interface Edit {
  text: () => string;              // "class of #3", after "Undo: " and "Undone: "; the number may change
  sam?: boolean;                   // needs SAM
  ref?: Ref;                       // the object it is about
  frame?: number;                  // where to look when it is undone or redone
  ready?: () => Promise<void>;     // resolves when nothing is on its way that this would get mixed up with
  undo: () => Promise<unknown> | void;
  redo: () => Promise<unknown> | void;
}
interface History { past: Edit[]; future: Edit[] }

const KEPT = 300;
const NONE: History = { past: [], future: [] };
export const useHistoryStore = create<{ clips: Record<string, History>; busy: boolean }>(() => ({ clips: {}, busy: false }));

export const clipKey = () => { const { project } = useProjectStore.getState(); return project ? `${project.projectId}:${project.activeVideoId ?? ""}` : ""; };
const historyOf = (key: string) => useHistoryStore.getState().clips[key] ?? NONE;
const put = (key: string, history: History) => useHistoryStore.setState((state) => ({ clips: { ...state.clips, [key]: history } }));

export function useHistory(): History {
  const project = useProjectStore((state) => state.project);
  return useHistoryStore((state) => state.clips[project ? `${project.projectId}:${project.activeVideoId ?? ""}` : ""]) ?? NONE;
}

const refs = new Map<string, Ref>();
/** The same Ref for as long as the object lives. */
export function refOf(id: number, key = clipKey()): Ref {
  const name = `${key}/${id}`;
  let ref = refs.get(name);
  if (!ref) refs.set(name, ref = { id });
  return ref;
}

/** An object got another number: SAM returned it, or an undo made it again. */
export function moveRef(ref: Ref, id: number, key = clipKey()) {
  if (refs.get(`${key}/${ref.id}`) === ref) refs.delete(`${key}/${ref.id}`);
  ref.id = id;
  refs.set(`${key}/${id}`, ref);
}

/** The object is gone. Its number may go to another one, which must not get its history. */
export const forgetRef = (id: number, key = clipKey()) => { refs.delete(`${key}/${id}`); };

export function moveRefs(now: (id: number) => number, key = clipKey()) {
  const mine = [...refs].filter(([name]) => name.startsWith(`${key}/`));
  mine.forEach(([name]) => refs.delete(name));
  mine.forEach(([, ref]) => { ref.id = now(ref.id); refs.set(`${key}/${ref.id}`, ref); });
}

export function record(edit: Edit, key = clipKey()) {
  const { past } = historyOf(key);
  put(key, { past: [...past, edit].slice(-KEPT), future: [] });
}

/** Take an edit out again that came to nothing. */
export function unrecord(edit: Edit, key = clipKey()) {
  const { past, future } = historyOf(key);
  put(key, { past: past.filter(item => item !== edit), future: future.filter(item => item !== edit) });
}

let line: Promise<void> = Promise.resolve();
let waiting = 0;
/** One after the other, however fast the keys come. */
function inLine(work: () => Promise<void>) {
  waiting += 1;
  line = line.then(work).catch((error) => say(requestError(error))).finally(() => { waiting -= 1; if (!waiting) useHistoryStore.setState({ busy: false }); });
}

export const undo = () => inLine(() => go("undo"));
export const redo = () => inLine(() => go("redo"));

async function go(which: "undo" | "redo") {
  const key = clipKey();
  const [from, to] = which === "undo" ? ["past", "future"] as const : ["future", "past"] as const;
  const latest = (): Edit | undefined => historyOf(key)[from].slice(-1)[0];
  const edit = latest();
  if (!edit) { say(which === "undo" ? "Nothing to undo on this clip." : "Nothing to redo."); return; }
  useHistoryStore.setState({ busy: true });
  const blocked = changeBlocked(edit.sam);
  if (blocked) { say(blocked); return; }
  await edit.ready?.();
  if (clipKey() !== key || latest() !== edit) return;
  if (edit.frame !== undefined) useAnnotationStore.getState().setFrameIndex(edit.frame);
  try {
    await edit[which]();
  } catch (error) {
    const never = [404, 409].includes((error as { response?: { status?: number } }).response?.status ?? 0);
    if (never) unrecord(edit, key);  // or it would stand in the way of everything before it
    say(`Could not ${which} ${edit.text()}: ${requestError(error)}${never ? " It is left out of the history." : ""}`);
    return;
  }
  const now = historyOf(key);
  put(key, { ...now, [from]: now[from].filter(item => item !== edit), [to]: [...now[to], edit] } as History);
  if (clipKey() !== key) return;
  const { objects, setSelectedObjectId } = useProjectStore.getState();
  if (edit.ref && objects.some(object => object.objectId === edit.ref!.id)) setSelectedObjectId(edit.ref.id);
  say(`${which === "undo" ? "Undone" : "Done again"}: ${edit.text()}.`);
}

export const nameOf = (ref: Ref): string => ref.id > 0 ? `#${ref.id}` : "the new object";
