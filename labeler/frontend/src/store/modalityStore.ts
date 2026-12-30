// label_ui_kit: which stretches of the clip are RGB and which infrared, and the switches between them.
import { create } from "zustand";
import { api } from "../api/client";
import { isCurrentProject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { record } from "./historyStore";
import { useProjectStore } from "./projectStore";
import { addSkip } from "./skipStore";
import { useTrackStore, type FrameRange } from "./trackStore";

export type Modality = "rgb" | "ir" | "unsure";
export const MODALITY_NAMES: Record<Modality, string> = { rgb: "RGB", ir: "IR", unsure: "unsure" };

interface ModalityData {
  state: "looking" | "ready" | "failed";
  origin: "clip.json" | "gray" | null;  // gray: judged by color only
  runs: [number, number, Modality][];
  fixed: FrameRange[];  // corrected by hand
  fixes: [number, number, Modality][];  // the same with their tags
  switches: number[];   // the first frame after each settled stretch
  messy: FrameRange[];  // frames between two settled stretches
}

const NONE: ModalityData = { state: "looking", origin: null, runs: [], fixed: [], fixes: [], switches: [], messy: [] };
export const useModalityStore = create<ModalityData>(() => NONE);

const params = (videoId?: string) => ({ params: videoId ? { video_id: videoId } : undefined });
let timer: number | undefined;

/** Load the open clip's stretches; asks again while the server is still looking at the frames. */
export async function loadModality(fresh = true): Promise<void> {
  window.clearTimeout(timer);
  if (fresh) useModalityStore.setState(NONE);
  const project = useProjectStore.getState().project;
  if (!project?.frameCount) return;
  const { projectId, activeVideoId } = project;
  try {
    const { data } = await api.get<ModalityData>(`/projects/${projectId}/annotations/modality`, params(activeVideoId));
    if (!isCurrentProject(projectId, activeVideoId)) return;
    useModalityStore.setState(data);
    if (data.state === "looking") {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => void loadModality(false), 1500);
    }
  } catch { if (isCurrentProject(projectId, activeVideoId)) useModalityStore.setState({ ...NONE, state: "failed" }); }
}

/** Correct a stretch by hand; no tag goes back to the automatic one. */
export async function setModality(start: number, end: number, tag: Modality | null): Promise<void> {
  const project = useProjectStore.getState().project;
  if (!project) return;
  const { projectId, activeVideoId } = project;
  try {
    const { data } = await api.put<ModalityData>(`/projects/${projectId}/annotations/modality`, { start, end, tag }, params(activeVideoId));
    if (!isCurrentProject(projectId, activeVideoId)) return;
    const before = useModalityStore.getState().fixes;
    useModalityStore.setState(data);
    changed();
    record({ text: () => `RGB/IR of frames ${start} to ${end}`, frame: start, undo: () => putFixes(before), redo: () => putFixes(data.fixes) });
    say(tag ? `Frames ${start}–${end} are ${MODALITY_NAMES[tag]} now.` : `Frames ${start}–${end} have their automatic tag again.`);
  } catch (error) { say(requestError(error)); }
}

async function putFixes(fixes: ModalityData["fixes"]) {
  const project = useProjectStore.getState().project;
  if (!project) return;
  const { data } = await api.put<ModalityData>(`/projects/${project.projectId}/annotations/modality/fixes`, { fixes }, params(project.activeVideoId));
  if (isCurrentProject(project.projectId, project.activeVideoId)) useModalityStore.setState(data);
  changed();
}

/** The videos list filters by it. */
const changed = () => window.dispatchEvent(new Event("clip-modality-changed"));

export function jumpToSwitch(direction: -1 | 1): void {
  const { state, switches } = useModalityStore.getState();
  const { frameIndex, setFrameIndex } = useAnnotationStore.getState();
  const target = direction < 0 ? [...switches].reverse().find(frame => frame < frameIndex) : switches.find(frame => frame > frameIndex);
  if (target !== undefined) setFrameIndex(target);
  else say(state === "looking" ? "Still looking for RGB/IR switches." : `No RGB/IR switch ${direction < 0 ? "before" : "after"} this frame.`);
}

/** The messy switch at this frame, unless it is skipped already. */
export function suggestedSkip(messy: FrameRange[], skip: FrameRange[], frame: number): FrameRange | undefined {
  return messy.find(([from, to]) => from <= frame && frame <= to && !skip.some(([a, b]) => a <= from && to <= b));
}

export function acceptSkip(): void {
  const range = suggestedSkip(useModalityStore.getState().messy, useTrackStore.getState().skip, useAnnotationStore.getState().frameIndex);
  if (range) addSkip(range);
  else say("No skip is suggested on this frame. S goes to the next RGB/IR switch.");
}
