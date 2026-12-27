// label_ui_kit: one propagation at a time, run outside React so drawing can never hold up the stream or Stop.
import { useMemo } from "react";
import { create } from "zustand";
import { cancelPropagation, planPropagation, propagate, type PropagatePlan, type Speed } from "../api/sam";
import { invalidateFrameAnnotations, invalidateVideoAnnotations } from "../api/annotation";
import { isCurrentProject } from "../utils/project";
import { requestError } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { useProjectStore } from "./projectStore";
import { loadTracks, type FrameRange } from "./trackStore";

export type Direction = "forward" | "backward" | "bidirectional";

interface Run { projectId: string; videoId?: string; sessionId: string; label: string; controller: AbortController }
interface PropagationState { run?: Run; renumbering?: boolean; stopping: boolean; frame: number; done: number; total: number; message: string; alert?: boolean; speed?: Speed; passes: PropagatePlan["passes"]; pass: number; next?: PropagatePlan }  // next: what Propagate would do now

export const usePropagationStore = create<PropagationState>(() => ({ stopping: false, frame: 0, done: 0, total: 0, message: "", passes: [], pass: 0 }));
const set = usePropagationStore.setState;
export const isRunning = () => Boolean(usePropagationStore.getState().run) || Boolean(usePropagationStore.getState().renumbering);

const PAINT_MS = 200;    // the page is updated at most this often, however fast frames arrive
const TRACKS_MS = 1500;

/** What the run on screen does with an object: tracked in the current pass, in a later one, or in none any more. */
export interface ObjectWork { state: "now" | "waiting" | "done" | "idle"; ranges: FrameRange[] }

/** By object id; objects the run leaves alone are missing. Undefined while nothing runs on the video shown. */
export function useObjectWork(): Record<number, ObjectWork> | undefined {
  const { run, passes, pass } = usePropagationStore();
  const project = useProjectStore((state) => state.project);
  const here = run && project && run.projectId === project.projectId && run.videoId === project.activeVideoId;
  return useMemo(() => {
    if (!here || !passes.length) return undefined;
    const work: Record<number, ObjectWork> = {};
    passes.forEach(([ids, from, to], index) => ids.forEach((id) => {
      const item = work[id] ??= { state: "done", ranges: [] };
      if (index === pass) item.state = "now";
      else if (index > pass && item.state === "done") item.state = "waiting";
      item.ranges.push([Math.min(from, to), Math.max(from, to)]);
    }));
    return work;
  }, [here, passes, pass]);
}

/** " GPU 18.2 of 40 GB, RAM 9.1 of 64 GB", as far as known. */
export function memoryText(speed: Speed): string {
  const part = (name: string, used?: number, total?: number) => used === undefined ? [] : [`${name} ${used.toFixed(1)}${total ? ` of ${Math.round(total)}` : ""} GB`];
  const parts = [...part("GPU", speed.gpu_used_gb, speed.gpu_total_gb), ...part("RAM", speed.ram_used_gb, speed.ram_limit_gb)];
  return parts.length ? ` ${parts.join(", ")}` : "";
}

/** objectIds: linked to the session; others: not tracked now, only named afterwards if they miss something. */
export interface PropagationOptions { objectIds: number[]; others: number[]; start: number; end: number; direction: Direction; redo: boolean }

const payloadOf = (sessionId: string, options: PropagationOptions) => ({ session_id: sessionId, object_ids: options.objectIds, others: options.others,
  start_frame: options.start, end_frame: options.end, direction: options.direction, mode: "auto", redo: options.redo });

/** Ask the server what a run with these options would do. */
export async function planNext(options: PropagationOptions, signal: AbortSignal) {
  const project = useProjectStore.getState().project;
  const { sessionId } = useAnnotationStore.getState();
  if (!project || !sessionId || !options.objectIds.length) { set({ next: undefined }); return; }
  try {
    const next = await planPropagation(project.projectId, payloadOf(sessionId, options), project.activeVideoId, signal);
    if (!signal.aborted) set({ next });
  } catch { if (!signal.aborted) set({ next: undefined }); }
}

export async function startPropagation(options: PropagationOptions) {
  const project = useProjectStore.getState().project;
  const { sessionId } = useAnnotationStore.getState();
  if (!project || !sessionId || isRunning()) return;
  if (!options.objectIds.length) { set({ message: options.others.length ? "None of these objects is tracked now. Click each one once, then propagate." : "Nothing to propagate yet: click on an object first." }); return; }
  const label = project.videos.find(video => video.videoId === project.activeVideoId)?.name ?? project.name;
  const run: Run = { projectId: project.projectId, videoId: project.activeVideoId, sessionId, label, controller: new AbortController() };
  set({ run, stopping: false, frame: options.start, done: 0, total: 0, speed: undefined, passes: [], pass: 0, alert: false, message: "Checking what is missing…" });

  const fresh = new Set<number>();
  const covered = new Set<number>();  // a frame is done twice when some objects run forward over it and others backward
  let done = 0;
  let timer: number | undefined;
  let tracksAt = Date.now();
  let plan: PropagatePlan | undefined;
  const paint = () => {
    timer = undefined;
    if (usePropagationStore.getState().run !== run) return;
    const frames = [...fresh];
    fresh.clear();
    if (frames.length) set({ done, frame: frames[frames.length - 1] });
    for (const frame of frames) invalidateFrameAnnotations(run.projectId, frame, run.videoId);
    if (!isCurrentProject(run.projectId, run.videoId)) return;
    if (frames.includes(useAnnotationStore.getState().frameIndex)) useAnnotationStore.getState().refreshOverlay();
    if (Date.now() - tracksAt > TRACKS_MS) { tracksAt = Date.now(); void loadTracks(); }
  };

  let message: string;
  let speed: Speed | undefined;
  let alert = false;
  try {
    const result = await propagate(run.projectId, payloadOf(sessionId, options), run.videoId, {
      signal: run.controller.signal,
      onPlan: (value) => {
        plan = value;
        if (usePropagationStore.getState().run === run) set({ total: value.total, passes: value.passes, message: "" });
      },
      onPass: (pass) => {
        window.clearTimeout(timer);
        paint();  // frames of the pass before
        if (usePropagationStore.getState().run === run) set({ pass, frame: plan?.passes[pass]?.[1] ?? options.start });
      },
      onSpeed: (speed) => { if (usePropagationStore.getState().run === run) set({ speed }); },
      onFrame: (frame) => {
        done += 1;
        fresh.add(frame);
        covered.add(frame);
        timer ??= window.setTimeout(paint, PAINT_MS);
      }
    });
    speed = result.speed;
    alert = Boolean(result.reason);
    if (result.reason) message = `Stopped to keep the pod alive. ${result.reason} All ${covered.size} frames done so far are saved. Close other programs in the pod, or restart the labeler, then propagate again to continue.`;
    else if (result.cancelled) message = `Stopped after ${covered.size} frames. Propagate again to continue from here.`;
    else if (plan?.total === 0) message = `Nothing left to do ${options.direction === "forward" ? "after" : options.direction === "backward" ? "before" : "around"} the clicks in this range. Tick Redo to track it again.`;
    else message = `Done: ${covered.size} frames.`;
    const skipped = plan?.untracked ?? [];
    if (speed?.fps && speed.seconds && !alert) message += ` ${speed.fps.toFixed(1)} fps, ${Math.round(speed.seconds)} s.${memoryText(speed)}`;
    if (skipped.length) message += ` Skipped, not tracked now: ${skipped.map(id => `#${id}`).join(", ")} (click them once first).`;
  } catch (error) {
    message = run.controller.signal.aborted ? `Stopped after ${covered.size} frames. Propagate again to continue from here.` : requestError(error, "Propagation failed.");
  }
  window.clearTimeout(timer);
  invalidateVideoAnnotations(run.projectId, run.videoId);
  if (usePropagationStore.getState().run === run) set({ run: undefined, stopping: false, done, message, alert });
  if (isCurrentProject(run.projectId, run.videoId)) useAnnotationStore.getState().refreshOverlay();
  window.dispatchEvent(new Event("video-stats-changed"));
}

/** Stop is settled with the server directly; it does not depend on the frame stream still being alive. */
export async function stopPropagation() {
  const { run, stopping } = usePropagationStore.getState();
  if (!run || stopping) return;
  set({ stopping: true, message: "Stopping…" });
  const started = Date.now();
  while (usePropagationStore.getState().run === run) {
    try {
      const { finished } = await cancelPropagation(run.projectId, run.sessionId, run.videoId);
      if (finished) break;
      if (usePropagationStore.getState().run === run) set({ message: `SAM is finishing the frame it is on (${Math.round((Date.now() - started) / 1000)} s)…` });
    } catch {
      if (Date.now() - started > 20000) break;  // unreachable: dropping the stream stops the run on the server
      await new Promise(resolve => window.setTimeout(resolve, 1000));
    }
  }
  run.controller.abort();
}
