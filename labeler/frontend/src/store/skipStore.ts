// label_ui_kit: frame ranges left out of the YOLO export. X starts a range, X again ends it; X inside a range removes it.
import { create } from "zustand";
import { api } from "../api/client";
import { isCurrentProject } from "../utils/project";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { record } from "./historyStore";
import { useProjectStore } from "./projectStore";
import { inRanges, useTrackStore, type FrameRange } from "./trackStore";

export const useSkipStore = create<{ owner: string; start?: number }>(() => ({ owner: "" }));

const videoKey = () => { const project = useProjectStore.getState().project; return project ? `${project.projectId}:${project.activeVideoId ?? ""}` : ""; };

/** First frame of the range being marked in the open video. */
export function pendingStart(state: { owner: string; start?: number }): number | undefined {
  return state.owner === videoKey() ? state.start : undefined;
}

export function toggleSkip() {
  const project = useProjectStore.getState().project;
  if (!project?.frameCount) return;
  const frame = useAnnotationStore.getState().frameIndex;
  const { skip } = useTrackStore.getState();
  const start = pendingStart(useSkipStore.getState());
  if (start !== undefined) {
    const range: FrameRange = [Math.min(start, frame), Math.max(start, frame)];
    addSkip(range);
  } else if (inRanges(skip, frame)) {
    const range = skip.find(([from, to]) => from <= frame && frame <= to)!;
    void save(skip.filter(item => item !== range), `Frames ${range[0]}–${range[1]} are back in the export.`);
  } else {
    useSkipStore.setState({ owner: videoKey(), start: frame });
    say(`Skipping from frame ${frame}: go to the last bad frame and press X again (Esc cancels).`);
  }
}

export function addSkip(range: FrameRange) {
  void save([...useTrackStore.getState().skip, range], `Frames ${range[0]}–${range[1]} will be left out of the YOLO export. X on one of them undoes it.`);
}

/** True when there was a half-marked range to drop. */
export function cancelSkip(): boolean {
  if (pendingStart(useSkipStore.getState()) === undefined) return false;
  useSkipStore.setState({ start: undefined });
  say("Skip cancelled.");
  return true;
}

async function save(ranges: FrameRange[], message: string) {
  const before = useTrackStore.getState().skip;
  const frame = useAnnotationStore.getState().frameIndex;
  try {
    const after = await put(ranges);
    if (!after) return;
    useSkipStore.setState({ start: undefined });
    record({ text: () => "skipped frames", frame, undo: () => put(before), redo: () => put(after) });
    say(message);
  } catch (error) { say(requestError(error)); }
}

async function put(ranges: FrameRange[]): Promise<FrameRange[] | undefined> {
  const project = useProjectStore.getState().project;
  if (!project) return undefined;
  const { projectId, activeVideoId } = project;
  const { data } = await api.put<{ skip: FrameRange[] }>(`/projects/${projectId}/annotations/skip`, { ranges }, { params: activeVideoId ? { video_id: activeVideoId } : undefined });
  if (!isCurrentProject(projectId, activeVideoId)) return undefined;
  useTrackStore.setState({ skip: data.skip });
  return data.skip;
}
