// label_ui_kit: which frame is on screen. annotationStore.frameIndex is where the user wants to be; the picture follows as
// fast as it loads, always together with its masks. Only the newest wish counts, so fast stepping never piles up requests.
import { create } from "zustand";
import { peekFrameAnnotations, preloadFrameAnnotations } from "../api/annotation";
import { useAnnotationStore } from "./annotationStore";
import { onReconnect, reportFailure } from "./connectionStore";
import { useProjectStore } from "./projectStore";

interface ViewState {
  owner: string;
  shown?: number;             // the frame on screen
  image?: HTMLImageElement;   // its picture, decoded
  slow: boolean;              // the wanted frame has been awaited for a while
  failed: boolean;            // it could not be loaded; tried again
}
export const useViewStore = create<ViewState>(() => ({ owner: "", slow: false, failed: false }));

const SLOW_MS = 250;      // no loading sign for shorter waits
const RETRY_MS = 1500;
const KEEP = 600;         // pictures in the browser, compressed
const AHEAD = 10;
const pictures = new Map<string, HTMLImageElement>();  // oldest use first
const fetching = new Map<string, { promise: Promise<HTMLImageElement>; controller: AbortController }>();

let chasing = false;      // a wanted frame is being loaded
let step = 1;             // how the user moves: +1, -1, +10 …
let slowTimer: number | undefined;
let retryTimer: number | undefined;

const urlOf = (projectId: string, frame: number, videoId?: string) => `api/projects/${projectId}/frames/${frame}${videoId ? `?video_id=${videoId}` : ""}`;

function wish() {
  const project = useProjectStore.getState().project;
  if (!project?.frameCount) return undefined;
  const { projectId, activeVideoId, frameCount } = project;
  return { projectId, videoId: activeVideoId, frameCount, frame: useAnnotationStore.getState().frameIndex, owner: `${projectId}:${activeVideoId ?? ""}` };
}

function known(url: string): HTMLImageElement | undefined {
  const image = pictures.get(url);
  if (image) { pictures.delete(url); pictures.set(url, image); }
  return image;
}

function picture(url: string): Promise<HTMLImageElement> {
  const ready = known(url);
  if (ready) return Promise.resolve(ready);
  const running = fetching.get(url);
  if (running) return running.promise;
  const controller = new AbortController();
  const promise: Promise<HTMLImageElement> = (async () => {
    const response = await fetch(url, { signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const image = new Image();
    image.draggable = false;
    image.decoding = "sync";  // painted in the same moment as the masks
    image.src = URL.createObjectURL(await response.blob());
    await image.decode();
    pictures.set(url, image);
    for (const [old, item] of pictures) {
      if (pictures.size <= KEEP) break;
      if (item === useViewStore.getState().image) continue;
      URL.revokeObjectURL(item.src);
      pictures.delete(old);
    }
    return image;
  })().finally(() => { if (fetching.get(url)?.promise === promise) fetching.delete(url); });
  promise.catch(() => undefined);
  fetching.set(url, { promise, controller });
  return promise;
}

/** Load a frame's picture and masks, to be shown together. */
export function loadFrame(projectId: string, frame: number, videoId?: string) {
  return Promise.all([picture(urlOf(projectId, frame, videoId)), preloadFrameAnnotations(projectId, frame, videoId)]);
}

function show(owner: string, frame: number, image: HTMLImageElement) {
  useViewStore.setState({ owner, shown: frame, image, failed: false });
  settle();
}

/** The loading sign belongs to the wanted frame only. */
function settle() {
  const want = wish();
  const { owner, shown, slow } = useViewStore.getState();
  if (!want || (owner === want.owner && shown === want.frame)) {
    window.clearTimeout(slowTimer);
    slowTimer = undefined;
    if (slow) useViewStore.setState({ slow: false });
  } else slowTimer ??= window.setTimeout(() => useViewStore.setState({ slow: true }), SLOW_MS);
}

async function follow() {
  const now = wish();
  if (!now) return;
  settle();
  const image = known(urlOf(now.projectId, now.frame, now.videoId));
  if (image && peekFrameAnnotations(now.projectId, now.frame, now.videoId)) show(now.owner, now.frame, image);
  if (chasing) return;  // it goes on to the newest wish by itself
  chasing = true;
  try {
    for (;;) {
      const want = wish();
      const view = useViewStore.getState();
      if (!want || (view.owner === want.owner && view.shown === want.frame)) break;
      cancelAhead(want);
      try {
        const [loaded] = await loadFrame(want.projectId, want.frame, want.videoId);
        const after = wish();
        const current = useViewStore.getState();
        // frames on the way are shown too, unless the wanted one came first
        if (after?.owner === want.owner && !(current.owner === after.owner && current.shown === after.frame)) show(want.owner, want.frame, loaded);
      } catch (error) {
        const after = wish();
        if (after?.owner !== want.owner || after.frame !== want.frame) continue;
        useViewStore.setState({ failed: true });
        reportFailure(error);
        window.clearTimeout(retryTimer);
        retryTimer = window.setTimeout(() => void follow(), RETRY_MS);
        return;
      }
    }
  } finally { chasing = false; }
  void readAhead();
}

function framesAhead(want: NonNullable<ReturnType<typeof wish>>): number[] {
  const { playing, speed } = useAnnotationStore.getState();
  if (playing) return Array.from({ length: Math.ceil(AHEAD * Math.max(1, speed)) }, (_, k) => want.frame + 1 + k).filter(frame => frame < want.frameCount);
  const near = Math.abs(step) > 1 ? [1, 2, 3, 4, 5].map(k => k * step).concat([1, -1, -step]) : Array.from({ length: AHEAD }, (_, k) => (k + 1) * step).concat([-step, -2 * step]);
  return near.map(offset => want.frame + offset).filter(frame => frame >= 0 && frame < want.frameCount);
}

function cancelAhead(want: NonNullable<ReturnType<typeof wish>>) {
  const keep = new Set([want.frame, ...framesAhead(want)].map(frame => urlOf(want.projectId, frame, want.videoId)));
  for (const [url, { controller }] of fetching) if (!keep.has(url)) { controller.abort(); fetching.delete(url); }
}

let reading = 0;
async function readAhead() {
  if (reading >= (useAnnotationStore.getState().playing ? 4 : 2)) return;
  reading += 1;
  try {
    for (;;) {
      const want = wish();
      if (!want || chasing) return;
      const next = framesAhead(want).find(frame => {
        const url = urlOf(want.projectId, frame, want.videoId);
        return !fetching.has(url) && (!pictures.has(url) || !peekFrameAnnotations(want.projectId, frame, want.videoId));
      });
      if (next === undefined) return;
      await loadFrame(want.projectId, next, want.videoId);
    }
  } catch { /* asked again when it is wanted */ } finally { reading -= 1; }
}

useAnnotationStore.subscribe((state, before) => {
  if (state.frameIndex === before.frameIndex) return;
  const moved = state.frameIndex - before.frameIndex;
  step = state.playing || Math.abs(moved) > 10 ? 1 : moved;
  void follow();
});
useProjectStore.subscribe((state, before) => {
  if (state.project === before.project) return;
  const want = wish();
  if (want?.owner !== useViewStore.getState().owner) {
    step = 1;
    useViewStore.setState({ owner: want?.owner ?? "", shown: undefined, image: undefined, failed: false });
  }
  void follow();
});
onReconnect(() => void follow());

/** True when the picture on screen is the one the frame number says. Edits by mouse need that. */
export function pictureIsCurrent(): boolean {
  const want = wish();
  const { owner, shown } = useViewStore.getState();
  return want !== undefined && owner === want.owner && shown === want.frame;
}
