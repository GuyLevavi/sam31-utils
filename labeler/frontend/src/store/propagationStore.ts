// label_ui_kit: one propagation at a time, others wait in a queue; run outside React so drawing can never hold up the stream or Stop.
import { useMemo } from "react";
import { create } from "zustand";
import { cancelPropagation, planPropagation, propagate, startSession, type PropagatePlan, type Speed } from "../api/sam";
import { invalidateFrameAnnotations, invalidateVideoAnnotations } from "../api/annotation";
import { isCurrentProject } from "../utils/project";
import type { ProjectInfo } from "../types/project";
import { ensureSession } from "../utils/samSession";
import { requestError, say } from "../utils/say";
import { useAnnotationStore } from "./annotationStore";
import { useProjectStore } from "./projectStore";
import { loadTracks, type FrameRange } from "./trackStore";

export type Direction = "forward" | "backward" | "bidirectional";

interface Run { projectId: string; videoId?: string; sessionId: string; label: string; controller: AbortController }
export interface QueuedRun { id: number; projectId: string; videoId?: string; label: string; objectId?: number; start: number; end: number; direction: Direction; redo: boolean }
interface PropagationState { run?: Run; renumbering?: boolean; stopping: boolean; frame: number; done: number; total: number; message: string; alert?: boolean; speed?: Speed; passes: PropagatePlan["passes"]; pass: number; next?: PropagatePlan;  // next: what Propagate would do now
  earlier: number[];  // objects the run was done with when it planned again because of a click
  joining: number[];  // clicked since it planned: tracked from there in one of the next passes
  held: FrameRange[];  // frames SAM keeps in memory while it tracks
  live: boolean;  // SAM takes clicks while it tracks
  queue: QueuedRun[]; results: Array<{ label: string; message: string }> }

export const usePropagationStore = create<PropagationState>(() => ({ stopping: false, frame: 0, done: 0, total: 0, message: "", passes: [], pass: 0, earlier: [], joining: [], held: [], live: false, queue: [], results: [] }));
const set = usePropagationStore.setState;
export const isRunning = () => Boolean(usePropagationStore.getState().run) || Boolean(usePropagationStore.getState().renumbering);

/** The run on the open video takes this object along. */
export const joinRun = (objectId: number) => set((state) => state.run && !state.joining.includes(objectId) ? { joining: [...state.joining, objectId] } : state);

/** Why objects of the open video cannot be changed now, if so. sam: the change needs SAM, which has one clip loaded at a time. */
export function changeBlocked(sam = false): string | undefined {
  const { run, live, renumbering } = usePropagationStore.getState();
  if (renumbering) return "The objects are being renumbered.";
  if (!run) return undefined;
  if (!live) return "Propagation is running. Stop it first (G); nothing done so far is lost.";
  if (sam && !isCurrentProject(run.projectId, run.videoId)) return `SAM is propagating ${run.label} and takes clicks only there until it is done.`;
  return undefined;
}

const PAINT_MS = 200;    // the page is updated at most this often, however fast frames arrive
const TRACKS_MS = 1500;

/** What the run on screen does with an object: tracked in the current pass, in a later one, or in none any more. */
export interface ObjectWork { state: "now" | "waiting" | "done" | "idle"; ranges: FrameRange[] }

/** By object id; objects the run leaves alone are missing. Undefined while nothing runs on the video shown. */
export function useObjectWork(): Record<number, ObjectWork> | undefined {
  const { run, passes, pass, earlier, joining } = usePropagationStore();
  const project = useProjectStore((state) => state.project);
  const here = run && project && run.projectId === project.projectId && run.videoId === project.activeVideoId;
  return useMemo(() => {
    if (!here || !(passes.length || earlier.length || joining.length)) return undefined;
    const work: Record<number, ObjectWork> = {};
    earlier.forEach((id) => { work[id] = { state: "done", ranges: [] }; });
    passes.forEach(([ids, from, to], index) => ids.forEach((id) => {
      const item = work[id] ??= { state: "done", ranges: [] };
      if (index === pass) item.state = "now";
      else if (index > pass && item.state === "done") item.state = "waiting";
      item.ranges.push([Math.min(from, to), Math.max(from, to)]);
    }));
    joining.forEach((id) => { work[id] = { state: "waiting", ranges: work[id]?.ranges ?? [] }; });
    return work;
  }, [here, passes, pass, earlier, joining]);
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

/** A run to be done: the options for the open video now, or a queued one. No objectIds: every object that can be tracked then. */
type Job = Omit<QueuedRun, "id"> & { objectIds?: number[]; others?: number[]; sessionId?: string };

export async function startPropagation(options: PropagationOptions) {
  const project = useProjectStore.getState().project;
  const { sessionId } = useAnnotationStore.getState();
  if (!project || !sessionId || isRunning()) return;
  if (!options.objectIds.length) { set({ message: options.others.length ? "None of these objects is tracked now. Click each one once, then propagate." : "Nothing to propagate yet: click on an object first." }); return; }
  set({ results: [] });
  await runJob({ ...options, sessionId, projectId: project.projectId, videoId: project.activeVideoId, label: labelOf(project) });
}

export const labelOf = (project: ProjectInfo) => project.videos.find(video => video.videoId === project.activeVideoId)?.name ?? project.name;

let nextId = 1;

/** Do this on the open video once everything before it is done. objectId: only this object. */
export function queuePropagation(options: Pick<PropagationOptions, "start" | "end" | "direction" | "redo">, objectId?: number) {
  const project = useProjectStore.getState().project;
  if (!project || !usePropagationStore.getState().run) return;
  const { start, end, direction, redo } = options;
  const item: QueuedRun = { id: nextId++, projectId: project.projectId, videoId: project.activeVideoId, label: labelOf(project), objectId, start, end, direction, redo };
  set((state) => ({ queue: [...state.queue, item] }));
  say(`Queued: ${describeQueued(item)}.`);
}

export const unqueue = (drop: (item: QueuedRun) => boolean) => set((state) => ({ queue: state.queue.filter(item => !drop(item)) }));

/** The object is gone; its number may be given to another one. */
export function unqueueObject(projectId: string, videoId: string | undefined, objectId: number) {
  unqueue(item => item.projectId === projectId && item.videoId === videoId && item.objectId === objectId);
}

export function describeQueued(item: QueuedRun): string {
  const direction = { forward: "forward", backward: "backward", bidirectional: "both ways" }[item.direction];
  return `${item.label}, ${item.objectId === undefined ? "all objects" : `#${item.objectId}`}, ${direction}, ${item.start} to ${item.end}${item.redo ? ", Redo" : ""}`;
}

window.addEventListener("beforeunload", (event) => { if (usePropagationStore.getState().queue.length) event.preventDefault(); });

/** The clip's SAM session. The one of the clip on screen is shared with the clicks; any other replaces it. */
async function sessionFor(run: Run): Promise<{ id: string; objectIds: number[] }> {
  for (let attempt = 1; ; attempt += 1) {
    if (run.controller.signal.aborted) throw new Error("Stopped.");
    try {
      if (isCurrentProject(run.projectId, run.videoId)) {
        const id = await ensureSession(run.projectId, run.videoId);
        return { id, objectIds: [...useAnnotationStore.getState().sessionObjectIds] };
      }
      const session = await startSession(run.projectId, run.videoId);
      if (isCurrentProject(run.projectId, run.videoId)) {  // opened meanwhile
        useAnnotationStore.getState().setSession(session.session_id, session.backend);
        useAnnotationStore.getState().addSessionObjectIds(session.object_ids);
      } else useAnnotationStore.getState().clearSession();
      return { id: session.session_id, objectIds: session.object_ids };
    } catch (error) {
      if (attempt >= 20 || !/busy|video changed/i.test(requestError(error))) throw error;  // SAM finishes a click, or loads another clip
      await new Promise(resolve => window.setTimeout(resolve, 1500));
    }
  }
}

async function runJob(options: Job) {
  const run: Run = { projectId: options.projectId, videoId: options.videoId, sessionId: options.sessionId ?? "", label: options.label, controller: new AbortController() };
  set({ run, stopping: false, frame: options.start, done: 0, total: 0, speed: undefined, passes: [], pass: 0, earlier: [], joining: [], held: [], alert: false, message: "Checking what is missing…" });

  const fresh = new Set<number>();
  const covered = new Set<number>();  // a frame is done twice when some objects run forward over it and others backward
  let done = 0;
  let held: FrameRange[] = [];
  let timer: number | undefined;
  let tracksAt = Date.now();
  let plan: PropagatePlan | undefined;
  const paint = () => {
    timer = undefined;
    if (usePropagationStore.getState().run !== run) return;
    const frames = [...fresh];
    fresh.clear();
    if (frames.length) set({ done, held, frame: frames[frames.length - 1] });
    for (const frame of frames) invalidateFrameAnnotations(run.projectId, frame, run.videoId);
    if (!isCurrentProject(run.projectId, run.videoId)) return;
    if (frames.includes(useAnnotationStore.getState().frameIndex)) useAnnotationStore.getState().refreshOverlay();
    if (Date.now() - tracksAt > TRACKS_MS) { tracksAt = Date.now(); void loadTracks(); }
  };

  let message: string;
  let speed: Speed | undefined;
  let alert = false;
  let halted = false;  // by the user or for memory: the queue stops too
  try {
    let { objectIds, others = [] } = options;
    if (!run.sessionId) {
      const session = await sessionFor(run);
      run.sessionId = session.id;
      objectIds = options.objectId === undefined ? session.objectIds : session.objectIds.filter(id => id === options.objectId);
      if (!objectIds.length) throw new Error(options.objectId === undefined ? "No object to track there. Click on one first." : `#${options.objectId} is not tracked now. Click it once, then propagate.`);
      others = [];
    }
    const result = await propagate(run.projectId, payloadOf(run.sessionId, { ...options, objectIds: objectIds ?? [], others }), run.videoId, {
      signal: run.controller.signal,
      onPlan: (value) => {
        const known = plan?.object_ids ?? [];
        plan = plan ? { ...plan, passes: value.passes, object_ids: [...new Set([...known, ...value.object_ids])], total: done + value.total } : value;
        if (usePropagationStore.getState().run === run) set({ total: plan.total, passes: value.passes, pass: 0, joining: [], earlier: known.filter(id => !value.object_ids.includes(id)), message: "" });
      },
      onPass: (pass) => {
        window.clearTimeout(timer);
        paint();  // frames of the pass before
        if (usePropagationStore.getState().run === run) set({ pass, frame: plan?.passes[pass]?.[1] ?? options.start });
      },
      onSpeed: (speed) => { if (usePropagationStore.getState().run === run) set({ speed }); },
      onFrame: (frame, kept) => {
        held = kept;
        done += 1;
        fresh.add(frame);
        covered.add(frame);
        timer ??= window.setTimeout(paint, PAINT_MS);
      }
    });
    speed = result.speed;
    alert = Boolean(result.reason);
    halted = result.cancelled;
    if (result.reason) message = `Stopped to keep the pod alive. ${result.reason} All ${covered.size} frames done so far are saved. Close other programs in the pod, or restart the labeler, then propagate again to continue.`;
    else if (result.cancelled) message = `Stopped after ${covered.size} frames. Propagate again to continue from here.`;
    else if (plan?.total === 0) message = `Nothing left to do ${options.direction === "forward" ? "after" : options.direction === "backward" ? "before" : "around"} the clicks in this range. Tick Redo to track it again.`;
    else message = `Done: ${covered.size} frames.`;
    const skipped = plan?.untracked ?? [];
    if (speed?.fps && speed.seconds && !alert) message += ` ${speed.fps.toFixed(1)} fps, ${Math.round(speed.seconds)} s.${memoryText(speed)}`;
    if (skipped.length) message += ` Skipped, not tracked now: ${skipped.map(id => `#${id}`).join(", ")} (click them once first).`;
  } catch (error) {
    halted = run.controller.signal.aborted;
    message = halted ? `Stopped after ${covered.size} frames. Propagate again to continue from here.` : requestError(error, "Propagation failed.");
  }
  window.clearTimeout(timer);
  invalidateVideoAnnotations(run.projectId, run.videoId);
  let queue = usePropagationStore.getState().queue;
  if (halted && queue.length) {
    message += ` The queue is emptied too (${queue.length} waiting).`;
    queue = [];
  }
  set((state) => ({ run: undefined, held: [], stopping: false, done, message, alert, queue, results: [...state.results, { label: run.label, message }] }));
  if (isCurrentProject(run.projectId, run.videoId)) useAnnotationStore.getState().refreshOverlay();
  window.dispatchEvent(new Event("video-stats-changed"));
  if (queue.length) {
    const [{ id: _id, ...next }, ...rest] = queue;
    set({ queue: rest });
    void runJob(next);
  }
}

/** Stop is settled with the server directly; it does not depend on the frame stream still being alive. */
export async function stopPropagation() {
  const { run, stopping } = usePropagationStore.getState();
  if (!run || stopping) return;
  set({ stopping: true, message: "Stopping…" });
  const started = Date.now();
  if (!run.sessionId) { run.controller.abort(); return; }  // still waiting for the clip's session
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
