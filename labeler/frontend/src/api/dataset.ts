import { api } from "./client";
import type { Split, VideoStats } from "./project";

/** Frames of each kind; has: which of them the clip really has, not only for a moment. */
export interface ClipModality { rgb: number; ir: number; unsure: number; has: Array<"rgb" | "ir"> }
export interface DatasetClip {
  video_id: string; name: string; split: Split; flight: string; done: boolean;
  images: number; without_objects: number; left_out: Record<string, number>; unclassed: string[];
  objects: Record<string, number>; boxes: Record<string, number>;
  modality: { rgb?: number; ir?: number; unsure?: number } | null;  // null: being looked at
}
export interface Dataset { classes: string[]; stride: number; leave_out: string[]; clips: DatasetClip[] }
export interface DatasetSettings { stride: number; leave_out: string[] }

/** Per clip; null while its frames are looked at, one clip after the other. */
export async function getClipModality(projectId: string) {
  const { data } = await api.get<{ videos: Record<string, ClipModality | null> }>(`/projects/${projectId}/videos/modality`);
  return data.videos;
}

/** Without settings: those used last in this project. */
export async function getDataset(projectId: string, settings?: DatasetSettings, signal?: AbortSignal) {
  const params = new URLSearchParams();
  if (settings) {
    params.append("stride", String(settings.stride));
    for (const name of ["", ...settings.leave_out]) params.append("leave_out", name);  // the empty one says: not those used last
  }
  const { data } = await api.get<Dataset>(`/projects/${projectId}/dataset`, { params, signal });
  return data;
}

export async function suggestSplit(projectId: string, request: DatasetSettings & { share: number; keep_val: boolean; all_clips: boolean; split: Record<string, Split>; flight: Record<string, string> }) {
  const { data } = await api.post<{ split: Record<string, Split> }>(`/projects/${projectId}/dataset/suggest`, request);
  return data.split;
}

export async function saveDataset(projectId: string, request: DatasetSettings & { split: Record<string, Split>; flight: Record<string, string> }) {
  const { data } = await api.put<{ videos: Record<string, VideoStats> }>(`/projects/${projectId}/dataset`, request);
  return data.videos;
}
