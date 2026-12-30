import axios from "axios";
import type { SegmentPayload } from "../types/sam";
import type { normalizeObject } from "../utils/project";
import { api } from "./client";

export async function startSession(projectId: string, videoId?: string) {
  const { data } = await api.post(`/projects/${projectId}/sam/session`, {}, { params: videoId ? { video_id: videoId } : undefined });
  return data as { session_id: string; object_ids: number[]; backend: string; device: string; video_supported: boolean; multiplex_supported: boolean; fallback_error?: string | null };
}

export async function getVideoSession(projectId: string, videoId?: string, signal?: AbortSignal) {
  const { data } = await api.get<{ session: { session_id: string; object_ids: number[] } | null; backend: string; device: string }>(
    `/projects/${projectId}/sam/session`, { params: videoId ? { video_id: videoId } : undefined, signal }
  );
  return data;
}

export async function resetSession(projectId: string, sessionId: string, videoId?: string) {
  const { data } = await api.post(
    `/projects/${projectId}/sam/session/reset`,
    { session_id: sessionId },
    { params: videoId ? { video_id: videoId } : undefined }
  );
  return data as { ok: boolean; session_id: string };
}

export async function renumberObjects(projectId: string, sessionId?: string, videoId?: string) {
  const { data } = await api.post(`/projects/${projectId}/sam/renumber`, { session_id: sessionId ?? "" }, { params: videoId ? { video_id: videoId } : undefined });
  return data as { moved: Record<number, number>; objects: Parameters<typeof normalizeObject>[0][] };
}

export async function switchBackend(backend: string) {
  const { data } = await api.post("/sam/backend", { backend });
  return data as BackendSwitchResult;
}

export async function switchDevice(device: string) {
  const { data } = await api.post("/sam/device", { device });
  return data as DeviceSwitchResult;
}

export async function switchProjectBackend(projectId: string, backend: string) {
  try {
    return await switchBackend(backend);
  } catch (error) {
    if (!axios.isAxiosError(error) || error.response?.status !== 404) {
      throw error;
    }
    const { data } = await api.post(`/projects/${projectId}/sam/backend`, { backend });
    return data as BackendSwitchResult;
  }
}

export async function segmentFrame(projectId: string, payload: SegmentPayload, videoId?: string) {
  const { data } = await api.post(`/projects/${projectId}/sam/segment`, payload, { params: videoId ? { video_id: videoId } : undefined });
  return data;
}

const CUT = "The connection to the labeler was cut. What was done so far is saved; propagate again to continue.";

export async function propagate(
  projectId: string,
  payload: Record<string, unknown>,
  videoId: string | undefined,
  options: { onPlan: (plan: PropagatePlan) => void; onPass: (index: number) => void; onFrame: (frameIndex: number, held: Array<[number, number]>) => void; onSpeed: (speed: Speed) => void; signal: AbortSignal }
): Promise<{ cancelled: boolean; speed?: Speed; reason?: string }> {
  const params = videoId ? `?video_id=${encodeURIComponent(videoId)}` : "";
  const response = await fetch(`api/projects/${projectId}/sam/propagate${params}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: options.signal
  });
  if (!response.ok || !response.body) {
    const text = await response.text();
    let detail = text;
    try { detail = JSON.parse(text).detail ?? text; } catch { /* not JSON */ }
    throw new Error(detail || response.statusText);
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    // the server sends a sign of life every few seconds; without one the connection is gone, though the browser may not notice
    let quiet: number | undefined;
    const silence = new Promise<never>((_, reject) => { quiet = window.setTimeout(() => { void reader.cancel().catch(() => undefined); reject(new Error(CUT)); }, 45000); });
    const { value, done } = await Promise.race([reader.read(), silence]).catch((error) => { throw error instanceof TypeError ? new Error(CUT) : error; }).finally(() => window.clearTimeout(quiet));
    if (done) throw new Error(CUT);
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line) as PropagateEvent;
      if (event.type === "frame") options.onFrame(event.frame_index, event.held ?? []);
      else if (event.type === "plan") options.onPlan(event);
      else if (event.type === "pass") options.onPass(event.index);
      else if (event.type === "speed") options.onSpeed(event);
      else if (event.type === "error") throw new Error(event.detail);
      else if (event.type === "done" || event.type === "cancelled") {
        // Do not wait for EOF: a proxy may keep the connection open after the last event.
        void reader.cancel().catch(() => undefined);
        return { cancelled: event.type === "cancelled", speed: event.speed, reason: event.reason };
      }
    }
  }
}

/** Held on the pod now. Memory in GB; gpu_sam_gb is SAM's share where it is known. */
export interface MemoryState {
  loaded: boolean; others: number;
  clips: Array<{ session_id: string; project_id: string; project: string; video_id?: string; name: string; busy: boolean }>;
  pictures: { clips: number; frames: number; mb: number };
  gpu_used_gb?: number; gpu_total_gb?: number; gpu_sam_gb?: number; ram_used_gb?: number; ram_limit_gb?: number; ram_labeler_gb?: number;
}

export async function getMemory() {
  return (await api.get<MemoryState>("/sam/memory")).data;
}

export async function releaseMemory() {
  await api.post("/sam/memory/release");
}

/** What propagate would do with the same payload. */
export async function planPropagation(projectId: string, payload: Record<string, unknown>, videoId: string | undefined, signal: AbortSignal) {
  const { data } = await api.post(`/projects/${projectId}/sam/propagate/plan`, payload, { params: videoId ? { video_id: videoId } : undefined, signal });
  return data as PropagatePlan;
}

/** `finished` is true once SAM has let go of the session. Waits up to a few seconds for that. */
export async function cancelPropagation(projectId: string, sessionId: string, videoId?: string) {
  const { data } = await api.post(
    `/projects/${projectId}/sam/propagate/cancel`,
    { session_id: sessionId, wait: 3 },
    { params: videoId ? { video_id: videoId } : undefined, timeout: 10000 }
  );
  return data as { cancelled: boolean; finished: boolean };
}

/** passes: [objects, first frame, last frame], tracked one after the other; backwards where first > last. */
export interface PropagatePlan { total: number; object_ids: number[]; untracked: number[]; passes: Array<[number[], number, number]> }

/** Measured on the server; memory in GB, left out where the pod does not tell. In the result of a run it is the highest value. */
export interface Speed { fps?: number; fps_now?: number; seconds?: number; gpu_used_gb?: number; gpu_total_gb?: number; ram_used_gb?: number; ram_limit_gb?: number; ram_labeler_gb?: number; warning?: string }

type PropagateEvent =
  | ({ type: "speed" } & Speed)
  | ({ type: "plan" } & PropagatePlan)
  | { type: "pass"; index: number }
  | { type: "frame"; frame_index: number; object_ids: number[]; held?: Array<[number, number]> }
  | { type: "heartbeat" }
  | { type: "done" | "cancelled"; backend: string; speed?: Speed; reason?: string }
  | { type: "error"; detail: string };

interface BackendSwitchResult {
  backend: string;
  video_supported: boolean;
  multiplex_supported: boolean;
  fallback_error?: string | null;
}

interface DeviceSwitchResult {
  device: string;
  devices: Array<{ id: string; label: string; available: boolean; total_memory_mb?: number }>;
  backend: string;
  fallback_error?: string | null;
}

export async function getGPUResources() {
  const { data } = await api.get<{ pool: boolean; free: number; idle_seconds: number }>("/sam/resources");
  return data;
}
