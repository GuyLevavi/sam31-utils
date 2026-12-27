// label_ui_kit: which frames each object has a mask on, as ranges, plus the clicks saved for it.
import { create } from "zustand";
import { api } from "../api/client";
import type { PointPrompt } from "../types/annotation";
import { isCurrentProject } from "../utils/project";
import { useAnnotationStore } from "./annotationStore";
import { useProjectStore } from "./projectStore";

export type FrameRange = [number, number];
export interface Track { masks: FrameRange[]; empty: FrameRange[]; stale: FrameRange[]; keys: number[]; points: Record<string, PointPrompt[]> }

interface TrackState {
  owner: string;
  tracks: Record<number, Track>;
  skip: FrameRange[];  // left out of the YOLO export
}

export const useTrackStore = create<TrackState>(() => ({ owner: "", tracks: {}, skip: [] }));

let loading = false;
let again = false;

/** Reload the ranges of the open video. Calls made while one is running collapse into a single extra run. */
export async function loadTracks(): Promise<void> {
  if (loading) { again = true; return; }
  loading = true;
  try {
    do {
      again = false;
      const project = useProjectStore.getState().project;
      if (!project || !project.frameCount) { useTrackStore.setState({ owner: "", tracks: {}, skip: [] }); continue; }
      const { projectId, activeVideoId } = project;
      const { data } = await api.get<{ objects: Record<number, Track>; skip: FrameRange[] }>(`/projects/${projectId}/annotations/tracks`, { params: activeVideoId ? { video_id: activeVideoId } : undefined });
      if (!isCurrentProject(projectId, activeVideoId)) { again = true; continue; }
      useTrackStore.setState({ owner: `${projectId}:${activeVideoId ?? ""}`, tracks: data.objects, skip: data.skip });
      useAnnotationStore.getState().setAnnotatedFrames(union(Object.values(data.objects).flatMap(track => track.masks)));
    } while (again);
  } catch {
    /* keep the last known ranges; the next change reloads them */
  } finally {
    loading = false;
  }
}

export function inRanges(ranges: FrameRange[] | undefined, frame: number): boolean {
  return Boolean(ranges?.some(([from, to]) => from <= frame && frame <= to));
}

export function hasFrame(ranges: FrameRange[] | undefined, frame: number): boolean {
  return (ranges ?? []).some(([from, to]) => from <= frame && frame <= to);
}

export function countFrames(ranges: FrameRange[] | undefined): number {
  return (ranges ?? []).reduce((sum, [from, to]) => sum + to - from + 1, 0);
}

function union(ranges: FrameRange[]): number[] {
  const frames = new Set<number>();
  for (const [from, to] of ranges) for (let frame = from; frame <= to; frame += 1) frames.add(frame);
  return [...frames].sort((left, right) => left - right);
}
