import { create } from "zustand";
import type { BoxPrompt } from "../types/annotation";

export type ToolMode = "point" | "box" | "view" | "manual-bbox" | "manual-polygon";
type FramePromptState = { box?: BoxPrompt; textPrompt: string };

interface AnnotationState {
  frameIndex: number;
  sessionId?: string;
  sessionObjectIds: number[];
  backend: string;
  samDevice: string;
  tool: ToolMode;
  box?: BoxPrompt;
  textPrompt: string;
  promptsByFrame: Record<number, FramePromptState>;
  overlayVersion: number;
  annotatedFrames: number[];
  zoom: number;
  fit: boolean;
  tags: boolean;  // numbers of all objects on the picture
  playing: boolean;
  scrubbing: boolean;
  speed: number;  // of playback; 1 is the clip's own
  hideFinished: boolean;  // rows of finished objects
  setSpeed: (speed: number) => void;
  toggleHideFinished: () => void;
  setFrameIndex: (frameIndex: number) => void;
  setSession: (sessionId: string, backend: string) => void;
  clearSession: () => void;
  resetSessionObjects: () => void;
  addSessionObjectIds: (ids: number[]) => void;
  removeSessionObjectId: (id: number) => void;
  setBackend: (backend: string) => void;
  setSamDevice: (samDevice: string) => void;
  setTool: (tool: ToolMode) => void;
  setBox: (box?: BoxPrompt) => void;
  setZoom: (zoom: number, fit?: boolean) => void;
  setFit: () => void;
  setPlaying: (playing: boolean) => void;
  setScrubbing: (scrubbing: boolean) => void;
  togglePlaying: () => void;
  toggleTags: () => void;
  clearPrompts: () => void;
  setTextPrompt: (textPrompt: string) => void;
  refreshOverlay: () => void;
  setAnnotatedFrames: (frames: number[]) => void;
}

export const useAnnotationStore = create<AnnotationState>((set) => ({
  frameIndex: 0,
  sessionObjectIds: [],
  backend: "mock",
  samDevice: "cuda:0",
  tool: "point",
  textPrompt: "",
  promptsByFrame: {},
  overlayVersion: 0,
  annotatedFrames: [],
  zoom: 1,
  fit: true,
  tags: readTags(),
  playing: false,
  scrubbing: false,
  speed: Number(kept("playSpeed")) || 1,
  hideFinished: kept("hideFinished") === "1",
  setSpeed: (speed) => { keep("playSpeed", String(speed)); set({ speed }); },
  toggleHideFinished: () => set((state) => { keep("hideFinished", state.hideFinished ? "0" : "1"); return { hideFinished: !state.hideFinished }; }),
  setFrameIndex: (frameIndex) => set((state) => {
    const prompt = state.promptsByFrame[frameIndex];
    return { frameIndex, box: prompt?.box, textPrompt: prompt?.textPrompt ?? "" };
  }),
  setSession: (sessionId, backend) => set(current => ({ sessionId, backend, sessionObjectIds: current.sessionId === sessionId ? current.sessionObjectIds : [] })),
  clearSession: () => set({ sessionId: undefined, sessionObjectIds: [] }),
  resetSessionObjects: () => set({ sessionObjectIds: [] }),
  addSessionObjectIds: (ids) => set((state) => ({
    sessionObjectIds: [...new Set([...state.sessionObjectIds, ...ids])]
  })),
  removeSessionObjectId: (id) => set((state) => ({
    sessionObjectIds: state.sessionObjectIds.filter((objectId) => objectId !== id)
  })),
  setBackend: (backend) => set({ backend }),
  setSamDevice: (samDevice) => set({ samDevice }),
  setTool: (tool) => set({ tool }),
  setBox: (box) => set((state) => ({
    box,
    promptsByFrame: setFramePrompt(state.promptsByFrame, state.frameIndex, { box, textPrompt: state.textPrompt })
  })),
  setZoom: (zoom, fit = false) => set({ zoom: Math.min(8, Math.max(0.1, zoom)), fit }),
  setFit: () => set({ fit: true }),
  setPlaying: (playing) => set({ playing }),
  setScrubbing: (scrubbing) => set({ scrubbing }),
  togglePlaying: () => set((state) => ({ playing: !state.playing })),
  toggleTags: () => set((state) => {
    try { localStorage.setItem("objectTags", state.tags ? "0" : "1"); } catch { /* private mode */ }
    return { tags: !state.tags };
  }),
  clearPrompts: () => set((state) => ({ box: undefined, textPrompt: "", promptsByFrame: setFramePrompt(state.promptsByFrame, state.frameIndex, { textPrompt: "" }) })),
  setTextPrompt: (textPrompt) => set((state) => ({
    textPrompt,
    promptsByFrame: setFramePrompt(state.promptsByFrame, state.frameIndex, { box: state.box, textPrompt })
  })),
  refreshOverlay: () => set((state) => ({ overlayVersion: state.overlayVersion + 1 })),
  setAnnotatedFrames: (frames) => set({ annotatedFrames: frames })
}));

function kept(key: string): string | null {
  try { return localStorage.getItem(key); } catch { return null; }
}

function keep(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* private mode */ }
}

function readTags(): boolean {
  try { return localStorage.getItem("objectTags") !== "0"; } catch { return true; }
}

function setFramePrompt(promptsByFrame: Record<number, FramePromptState>, frameIndex: number, prompt: FramePromptState) {
  const next = { ...promptsByFrame };
  if (prompt.box || prompt.textPrompt) next[frameIndex] = prompt;
  else delete next[frameIndex];
  return next;
}
