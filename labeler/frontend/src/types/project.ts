export interface VideoInfo {
  videoId?: string;
  name: string;
  relativePath?: string;
  fps: number;
  width: number;
  height: number;
  frameCount: number;
  duration: number;
  importState?: string;
  importDone?: number;
  importTotal?: number;
  importError?: string;
  importNote?: string;
  frameSource?: string;
  sourcePath?: string;
}

export interface ProjectInfo {
  projectId: string;
  name: string;
  videos: VideoInfo[];
  activeVideoId?: string;
  paths: Record<string, string>;
  fps: number;
  width: number;
  height: number;
  frameCount: number;
  duration: number;
}
