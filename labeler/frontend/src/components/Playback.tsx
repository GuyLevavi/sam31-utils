import { ChevronLeft, ChevronRight, Pause, Play, SkipBack, SkipForward } from "lucide-react";
import { useEffect } from "react";
import { preloadFrameAnnotations } from "../api/annotation";
import { useAnnotationStore } from "../store/annotationStore";
import { useProjectStore } from "../store/projectStore";

const PRELOAD_AHEAD_FRAMES = 10;
const MAX_CACHED_FRAMES = 240;
const frameCache = new Map<string, { image: HTMLImageElement; lastUsed: number }>();
const frameRequests = new Map<string, Promise<void>>();

/** Play, step and frame number. Also reads frames ahead. */
export default function Playback() {
  const project = useProjectStore((s) => s.project);
  const frameIndex = useAnnotationStore((s) => s.frameIndex);
  const annotatedFrames = useAnnotationStore((s) => s.annotatedFrames);
  const playing = useAnnotationStore((s) => s.playing);
  const scrubbing = useAnnotationStore((s) => s.scrubbing);
  const setFrameIndex = useAnnotationStore((s) => s.setFrameIndex);
  const setPlaying = useAnnotationStore((s) => s.setPlaying);
  const togglePlaying = useAnnotationStore((s) => s.togglePlaying);
  useEffect(() => {
    if (!project || scrubbing) return;
    const start = frameIndex + 1;
    const end = Math.min(project.frameCount - 1, frameIndex + PRELOAD_AHEAD_FRAMES);
    for (let index = start; index <= end; index += 1) {
      preloadFrame(frameUrl(project.projectId, index, project.activeVideoId));
    }
  }, [project, frameIndex, scrubbing]);

  useEffect(() => {
    if (!playing || !project) return;
    if (frameIndex >= project.frameCount - 1) {
      setPlaying(false);
      return;
    }

    let cancelled = false;
    let timeoutId: number | undefined;
    const delay = Math.max(30, 1000 / Math.max(project.fps, 1));

    timeoutId = window.setTimeout(() => {
      const currentFrame = useAnnotationStore.getState().frameIndex;
      const nextFrame = Math.min(project.frameCount - 1, currentFrame + 1);
      const nextUrl = frameUrl(project.projectId, nextFrame, project.activeVideoId);

      Promise.all([
        preloadFrame(nextUrl),
        preloadFrameAnnotations(project.projectId, nextFrame, project.activeVideoId)
      ]).then(() => {
        if (cancelled) return;
        setFrameIndex(nextFrame);
        if (nextFrame >= project.frameCount - 1) setPlaying(false);
      }).catch(() => {
        if (cancelled) return;
        setPlaying(false);
      });
    }, delay);

    return () => {
      cancelled = true;
      if (timeoutId !== undefined) window.clearTimeout(timeoutId);
    };
  }, [playing, project, frameIndex, setFrameIndex, setPlaying]);

  if (!project || project.frameCount === 0) return null;

  const first = annotatedFrames[0];
  const latest = annotatedFrames[annotatedFrames.length - 1];
  return (
    <div className="playback">
      <button title="First labelled frame" disabled={first === undefined} onClick={() => setFrameIndex(first)}><SkipBack size={15} /></button>
      <button title="Previous frame (A or ←, Shift: 10)" onClick={() => setFrameIndex(Math.max(0, frameIndex - 1))}><ChevronLeft size={16} /></button>
      <button title="Play or pause (Space)" onClick={togglePlaying}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
      <button title="Next frame (D or →, Shift: 10)" onClick={() => setFrameIndex(Math.min(project.frameCount - 1, frameIndex + 1))}><ChevronRight size={16} /></button>
      <button title="Last labelled frame" disabled={latest === undefined} onClick={() => setFrameIndex(latest)}><SkipForward size={15} /></button>
      <input aria-label="Frame number" type="number" min={0} max={project.frameCount - 1} value={frameIndex} onChange={(e) => { const value = Math.round(Number(e.target.value)); if (Number.isFinite(value)) setFrameIndex(Math.min(project.frameCount - 1, Math.max(0, value))); }} />
      <span>/ {project.frameCount - 1}</span>
    </div>
  );
}

/** Picture and masks of a frame, ready to be shown together. */
export function loadFrame(projectId: string, frameIndex: number, videoId?: string) {
  return Promise.all([preloadFrame(frameUrl(projectId, frameIndex, videoId)).catch(() => undefined), preloadFrameAnnotations(projectId, frameIndex, videoId)]);
}

function frameUrl(projectId: string, frameIndex: number, videoId?: string) {
  const params = videoId ? `?video_id=${videoId}` : "";
  return `api/projects/${projectId}/frames/${frameIndex}${params}`;
}

function preloadFrame(url: string) {
  const cached = frameCache.get(url);
  if (cached) {
    cached.lastUsed = Date.now();
    return Promise.resolve();
  }
  const existing = frameRequests.get(url);
  if (existing) return existing;

  const request = new Promise<void>((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      frameCache.set(url, { image, lastUsed: Date.now() });
      frameRequests.delete(url);
      trimFrameCache();
      resolve();
    };
    image.onerror = () => {
      frameRequests.delete(url);
      reject(new Error(`Failed to load frame: ${url}`));
    };
    image.src = url;
  });
  frameRequests.set(url, request);
  return request;
}

function trimFrameCache() {
  if (frameCache.size <= MAX_CACHED_FRAMES) return;
  const entries = [...frameCache.entries()].sort((a, b) => a[1].lastUsed - b[1].lastUsed);
  for (const [url] of entries.slice(0, frameCache.size - MAX_CACHED_FRAMES)) {
    frameCache.delete(url);
  }
}
