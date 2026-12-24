import axios from "axios";
import type { SegmentPayload } from "../types/sam";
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

export async function closeSession(projectId: string, sessionId: string) {
  await api.post(`/projects/${projectId}/sam/session/close`, { session_id: sessionId });
}

export async function resetSession(projectId: string, sessionId: string, videoId?: string) {
  const { data } = await api.post(
    `/projects/${projectId}/sam/session/reset`,
    { session_id: sessionId },
    { params: videoId ? { video_id: videoId } : undefined }
  );
  return data as { ok: boolean; session_id: string };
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

export async function propagate(
  projectId: string,
  payload: Record<string, unknown>,
  videoId: string | undefined,
  options: { onPlan: (plan: PropagatePlan) => void; onFrame: (frameIndex: number) => void; signal: AbortSignal }
): Promise<{ cancelled: boolean }> {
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
    const { value, done } = await reader.read();
    if (done) throw new Error("The connection to the server was cut. What was done so far is saved; propagate again to continue.");
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line) as PropagateEvent;
      if (event.type === "frame") options.onFrame(event.frame_index);
      else if (event.type === "plan") options.onPlan(event);
      else if (event.type === "error") throw new Error(event.detail);
      else if (event.type === "done" || event.type === "cancelled") {
        // Do not wait for EOF: a proxy may keep the connection open after the last event.
        void reader.cancel().catch(() => undefined);
        return { cancelled: event.type === "cancelled" };
      }
    }
  }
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

export interface PropagatePlan { total: number; object_ids: number[]; untracked: number[] }

type PropagateEvent =
  | ({ type: "plan" } & PropagatePlan)
  | { type: "frame"; frame_index: number; object_ids: number[] }
  | { type: "heartbeat" }
  | { type: "done" | "cancelled"; backend: string }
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
