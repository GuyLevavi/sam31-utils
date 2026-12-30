import { api } from "./client";
import type { FrameAnnotation, MaskPolygon } from "../types/annotation";

const MAX_CACHED_FRAME_ANNOTATIONS = 600;
const frameAnnotationCache = new Map<string, { annotation: FrameAnnotation; lastUsed: number }>();
const frameAnnotationRequests = new Map<string, Promise<FrameAnnotation>>();
// Bumped on every invalidation/forced reload so a response that was already in flight
// (read on the server before a propagated frame was saved) can never repopulate the cache.
const frameAnnotationGenerations = new Map<string, number>();

export function peekFrameAnnotations(projectId: string, frameIndex: number, videoId?: string) {
  return frameAnnotationCache.get(frameAnnotationKey(projectId, frameIndex, videoId))?.annotation;
}

export async function getFrameAnnotations(projectId: string, frameIndex: number, videoId?: string, options?: { force?: boolean }) {
  const key = frameAnnotationKey(projectId, frameIndex, videoId);
  const cached = frameAnnotationCache.get(key);
  if (cached && !options?.force) {
    cached.lastUsed = Date.now();
    return cached.annotation;
  }
  const existing = frameAnnotationRequests.get(key);
  if (existing && !options?.force) return existing;
  if (options?.force) bumpGeneration(key);

  const request: Promise<FrameAnnotation> = fetchFrameAnnotations(projectId, frameIndex, videoId, key).finally(() => {
    if (frameAnnotationRequests.get(key) === request) frameAnnotationRequests.delete(key);
  });
  frameAnnotationRequests.set(key, request);
  return request;
}

export function preloadFrameAnnotations(projectId: string, frameIndex: number, videoId?: string) {
  return getFrameAnnotations(projectId, frameIndex, videoId).catch(() => undefined);
}

export function invalidateFrameAnnotations(projectId: string, frameIndex: number, videoId?: string) {
  const key = frameAnnotationKey(projectId, frameIndex, videoId);
  bumpGeneration(key);
  frameAnnotationCache.delete(key);
  frameAnnotationRequests.delete(key);
}

export function invalidateVideoAnnotations(projectId: string, videoId?: string) {
  const prefix = `${projectId}:${videoId ?? ""}:`;
  for (const key of new Set([...frameAnnotationCache.keys(), ...frameAnnotationRequests.keys()])) {
    if (!key.startsWith(prefix)) continue;
    bumpGeneration(key);
    frameAnnotationCache.delete(key);
    frameAnnotationRequests.delete(key);
  }
}

async function fetchFrameAnnotations(projectId: string, frameIndex: number, videoId: string | undefined, key: string) {
  const generation = frameAnnotationGenerations.get(key) ?? 0;
  const { data } = await api.get(`/projects/${projectId}/annotations/${frameIndex}`, { params: videoId ? { video_id: videoId } : undefined });
  const annotation = normalizeFrameAnnotation(data);
  if ((frameAnnotationGenerations.get(key) ?? 0) === generation) {
    frameAnnotationCache.set(key, { annotation, lastUsed: Date.now() });
    trimFrameAnnotationCache();
  }
  return annotation;
}

function bumpGeneration(key: string) {
  frameAnnotationGenerations.set(key, (frameAnnotationGenerations.get(key) ?? 0) + 1);
}

interface SaveAnnotationOptions {
  allowOverwrite?: boolean;
}

export async function savePolygonAnnotation(projectId: string, frameIndex: number, objectId: number | undefined, polygons: MaskPolygon[], videoId?: string, options?: SaveAnnotationOptions) {
  const { data } = await api.post(`/projects/${projectId}/annotations/polygon`, {
    frame_index: frameIndex,
    ...(objectId !== undefined ? { object_id: objectId } : {}),
    polygons,
    is_keyframe: true,
    allow_overwrite: Boolean(options?.allowOverwrite)
  }, { params: videoId ? { video_id: videoId } : undefined });
  invalidateFrameAnnotations(projectId, frameIndex, videoId);
  return data;
}

export async function saveBBoxAnnotation(projectId: string, frameIndex: number, objectId: number | undefined, bbox: [number, number, number, number], videoId?: string, options?: SaveAnnotationOptions) {
  const { data } = await api.post(`/projects/${projectId}/annotations/bbox`, {
    frame_index: frameIndex,
    ...(objectId !== undefined ? { object_id: objectId } : {}),
    bbox,
    is_keyframe: true,
    allow_overwrite: Boolean(options?.allowOverwrite)
  }, { params: videoId ? { video_id: videoId } : undefined });
  invalidateFrameAnnotations(projectId, frameIndex, videoId);
  return data;
}

export async function updateFrameAnnotation(projectId: string, frameIndex: number, objectId: number, patch: { locked?: boolean }, videoId?: string) {
  const { data } = await api.patch(`/projects/${projectId}/annotations/${frameIndex}/objects/${objectId}`, patch, { params: videoId ? { video_id: videoId } : undefined });
  invalidateFrameAnnotations(projectId, frameIndex, videoId);
  return data;
}

export async function batchDeleteAnnotations(
  projectId: string,
  payload: {
    startFrame: number;
    endFrame: number;
    objectIds?: number[];
    deleteAnnotations: boolean;
    deletePrompts: boolean;
  },
  videoId?: string
) {
  const { data } = await api.post(`/projects/${projectId}/annotations/batch-delete`, {
    start_frame: payload.startFrame,
    end_frame: payload.endFrame,
    object_ids: payload.objectIds?.length ? payload.objectIds : undefined,
    delete_annotations: payload.deleteAnnotations,
    delete_prompts: payload.deletePrompts
  }, { params: videoId ? { video_id: videoId } : undefined });
  for (const frameIndex of data.affected_frames ?? []) {
    invalidateFrameAnnotations(projectId, Number(frameIndex), videoId);
  }
  return data as {
    deleted_annotations: number;
    deleted_prompts: number;
    deleted_object_ids: number[];
    affected_frames: number[];
    undo: string;
  };
}

const forVideo = (videoId?: string) => ({ params: videoId ? { video_id: videoId } : undefined });

/** Take back an edit. The new token does it again. moved: numbers taken meanwhile. changed: nothing was done, because the
 *  object got newer masks or edits since. */
export async function undoEdit(projectId: string, token: string, videoId?: string, sessionId?: string) {
  const { data } = await api.post(`/projects/${projectId}/annotations/undo/${token}`, {}, { params: { video_id: videoId, session_id: sessionId } });
  invalidateVideoAnnotations(projectId, videoId);
  return data as { changed?: boolean; undo: string; moved: Record<number, number>; gone: number[]; objects: any[] };
}

/** [frame, state, origin] of masks that were out of date, to take an accept back. */
export type AcceptedMask = [number, number, number | null];

export async function reviewObject(projectId: string, objectId: number, change: { finished?: boolean; accept?: [number, number]; restore?: AcceptedMask[] }, videoId?: string) {
  const { data } = await api.put(`/projects/${projectId}/annotations/review/${objectId}`, change, forVideo(videoId));
  return data as { object: any; accepted: AcceptedMask[] };
}

function normalizeFrameAnnotation(data: any): FrameAnnotation {
  const objects: FrameAnnotation["objects"] = {};
  for (const [objectKey, ann] of Object.entries<any>(data.objects ?? {})) {
    const objectId = Number(objectKey);
    objects[objectId] = {
      objectId: Number(ann.object_id ?? objectId),
      trackId: Number(ann.track_id ?? objectId),
      frameIndex: Number(ann.frame_index ?? data.frame_index ?? 0),
      maskUrl: ann.mask_url,
      polygons: ann.polygons ?? [],
      bbox: ann.bbox ?? [0, 0, 0, 0],
      area: Number(ann.area ?? 0),
      score: ann.score,
      source: ann.source ?? "manual",
      isKeyframe: Boolean(ann.is_keyframe ?? ann.isKeyframe),
      locked: Boolean(ann.locked)
    };
  }
  return { frameIndex: Number(data.frame_index ?? 0), objects };
}

function frameAnnotationKey(projectId: string, frameIndex: number, videoId?: string) {
  return `${projectId}:${videoId ?? ""}:${frameIndex}`;
}

function trimFrameAnnotationCache() {
  if (frameAnnotationCache.size <= MAX_CACHED_FRAME_ANNOTATIONS) return;
  const entries = [...frameAnnotationCache.entries()].sort((a, b) => a[1].lastUsed - b[1].lastUsed);
  for (const [key] of entries.slice(0, frameAnnotationCache.size - MAX_CACHED_FRAME_ANNOTATIONS)) {
    frameAnnotationCache.delete(key);
  }
}
