import axios from "axios";
import { normalizeProject, applyProjectPayload, defaultProjectName, clearWorkspace } from "../utils/project";
import { FolderPlus, HardDrive, Search, Trash2 } from "lucide-react";
import { activateVideo, createProject, getProject, importFromPod, listProjects, removeVideo, type ProjectSummary } from "../api/project";
import PodBrowser from "./PodBrowser";
import { useProjectStore } from "../store/projectStore";
import { useAnnotationStore } from "../store/annotationStore";
import type { ProjectInfo } from "../types/project";
import { useEffect, useMemo, useRef, useState } from "react";


export default function ProjectPanel() {
  const { project, setProject, setObjects } = useProjectStore();
  const { setAnnotatedFrames, setFrameIndex } = useAnnotationStore();
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectFilter, setProjectFilter] = useState("");
  const [projectOffset, setProjectOffset] = useState(0);
  const [projectTotal, setProjectTotal] = useState(0);
  const [projectRevision, setProjectRevision] = useState(0);
  const [showCreate, setShowCreate] = useState(false);
  const [newProjectName, setNewProjectName] = useState(defaultProjectName);
  const [projectRoot, setProjectRoot] = useState(() => localStorage.getItem("projectRoot") ?? "");
  const [projectFolder, setProjectFolder] = useState(() => safeFolderName(newProjectName));
  const [creating, setCreating] = useState(false);
  const [createMessage, setCreateMessage] = useState("");
  const [videoFilter, setVideoFilter] = useState("");
  const [podOpen, setPodOpen] = useState(false);
  const importing = (project?.videos ?? []).some(video => video.importState === "queued" || video.importState === "processing");

  // While videos are importing on the pod, refresh the project list of videos every 2 s.
  useEffect(() => {
    if (!project || !importing) return;
    const projectId = project.projectId;
    const timer = window.setInterval(async () => {
      try {
        const data = await getProject(projectId);
        const current = useProjectStore.getState().project;
        if (current?.projectId !== projectId) return;
        const fresh = normalizeProject(data.project);
        const ready = (id?: string) => { const v = fresh.videos.find(item => item.videoId === id); return Boolean(v && (!v.importState || v.importState === "ready")); };
        if (ready(current.activeVideoId)) setProject({ ...current, videos: fresh.videos });
        else if (ready(fresh.activeVideoId)) { applyProjectPayload(data); setFrameIndex(0); }  // first clip finished: open it
        else setProject({ ...current, videos: fresh.videos, activeVideoId: undefined });
      } catch { /* keep polling */ }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [project?.projectId, importing]); // eslint-disable-line react-hooks/exhaustive-deps

  async function onImportFromPod(paths: string[]) {
    if (!project) return;
    const data = await importFromPod(project.projectId, paths);
    const current = useProjectStore.getState().project;
    const fresh = normalizeProject(data.project);
    if (current && current.projectId === fresh.projectId) setProject({ ...current, videos: fresh.videos });
    else setProject(fresh);
  }

  const filteredVideos = useMemo(() => {
    const videos = project?.videos ?? [];
    const indexedVideos = videos.map((video, index) => ({ video, index }));
    const query = videoFilter.trim().toLowerCase();
    if (!query) return indexedVideos;
    return indexedVideos.filter(({ video }) => videoDisplayLabel(video).toLowerCase().includes(query));
  }, [project?.videos, videoFilter]);

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(() => {
      listProjects(projectFilter, projectOffset).then(data => {
        if (active) { setProjects(data.projects); setProjectTotal(data.total); }
      }).catch(() => { if (active) setCreateMessage("Failed to load project list"); });
    }, 200);
    return () => { active = false; window.clearTimeout(timer); };
  }, [projectFilter, projectOffset, projectRevision]);

  useEffect(() => {
    const refresh = () => setProjectRevision(value => value + 1);
    window.addEventListener("projects-changed", refresh);
    return () => window.removeEventListener("projects-changed", refresh);
  }, []);

  async function openProject(projectId: string) {
    if (!projectId) return;
    const data = await getProject(projectId);
    applyProjectPayload(data);
  }

  async function onRemoveVideo(videoId: string, name: string) {
    if (!project) return;
    if (!window.confirm(`Remove "${name}" from this project?\n\nThe file on the pod is not touched. Its labels, masks and exports are kept in removed_videos/ in the project folder.`)) return;
    const projectId = project.projectId;
    const wasActive = project.activeVideoId === videoId;
    try {
      const data = await removeVideo(projectId, videoId);
      if (useProjectStore.getState().project?.projectId !== projectId) return;
      const fresh = normalizeProject(data.project);
      if (!wasActive) { setProject({ ...useProjectStore.getState().project!, videos: fresh.videos }); return; }
      useAnnotationStore.getState().clearSession();
      if (fresh.activeVideoId) applyProjectPayload(await getProject(projectId, fresh.activeVideoId));
      else { clearWorkspace(); setProject(fresh); }
    } catch (error) {
      const detail = axios.isAxiosError(error) ? error.response?.data?.detail : undefined;
      window.alert(typeof detail === "string" ? detail : "Could not remove the video.");
    }
  }

  const videoKeyRef = useRef<(step: number) => void>(() => undefined);
  videoKeyRef.current = (step: number) => {
    if (!project) return;
    const ready = project.videos.filter(video => !video.importState || video.importState === "ready");
    if (ready.length < 2) return;
    const at = ready.findIndex(video => video.videoId === project.activeVideoId);
    const next = ready[(at + step + ready.length) % ready.length];
    if (next?.videoId) void openVideo(next.videoId);
  };
  useEffect(() => {
    const run = (event: Event) => videoKeyRef.current(Number((event as CustomEvent).detail) || 1);
    window.addEventListener("hotkey:video", run);
    return () => window.removeEventListener("hotkey:video", run);
  }, []);

  async function openVideo(videoId: string) {
    if (!project || !videoId) return;
    const data = await activateVideo(project.projectId, videoId);
    applyProjectPayload(data);
  }


  async function onCreate() {
    if (creating) return;
    const name = newProjectName.trim();
    if (!name) { setCreateMessage("Enter a project name"); return; }
    const root = projectRoot.trim();
    const folder = projectFolder.trim() || safeFolderName(name);
    const projectDir = root ? joinPath(root, folder) : undefined;
    setCreating(true);
    setCreateMessage("Creating project...");
    try {
      const created = await createProject(name, projectDir);
      if (root) localStorage.setItem("projectRoot", root);
      setProject(normalizeProject(created));
      setObjects([]);
      setAnnotatedFrames([]);
      setProjectOffset(0);
      setProjectFilter("");
      setProjectRevision(value => value + 1);
      setShowCreate(false);
      setCreateMessage("");
    } catch (error) {
      const detail = axios.isAxiosError(error) ? error.response?.data?.detail : undefined;
      setCreateMessage(typeof detail === "string" ? detail : error instanceof Error ? error.message : "Failed to create project.");
    } finally {
      setCreating(false);
    }
  }

  return (
    <section className="panel">
      <div className="panel-title">Project</div>
      <button className="command" disabled={creating} onClick={() => {
        if (!showCreate) {
          const name = defaultProjectName();
          setNewProjectName(name);
          setProjectFolder(safeFolderName(name));
          setCreateMessage("");
        }
        setShowCreate(!showCreate);
      }} title="Create project">
        <FolderPlus size={18} /> New
      </button>
      {showCreate && (
        <div className="create-project-panel">
          <label>
            <span>Name</span>
            <input
              className="text-input"
              maxLength={120}
              value={newProjectName}
              onChange={(event) => {
                setNewProjectName(event.target.value);
                setProjectFolder(safeFolderName(event.target.value));
              }}
            />
          </label>
          <label>
            <span>Root Directory</span>
            <input
              className="text-input"
              placeholder="blank = default projects folder"
              value={projectRoot}
              onChange={(event) => setProjectRoot(event.target.value)}
            />
          </label>
          <label>
            <span>Folder</span>
            <input className="text-input" value={projectFolder} onChange={(event) => setProjectFolder(event.target.value)} />
          </label>
          <div className="path-preview" title={projectRoot ? joinPath(projectRoot, projectFolder || safeFolderName(newProjectName)) : "Default projects folder"}>
            {projectRoot ? joinPath(projectRoot, projectFolder || safeFolderName(newProjectName)) : "Default projects folder"}
          </div>
          <div className="create-actions">
            <button className="primary" disabled={creating || !newProjectName.trim()} onClick={onCreate}>{creating ? "Creating..." : "Create"}</button>
            <button className="command" onClick={() => setShowCreate(false)}>Cancel</button>
          </div>
          {createMessage && <span className="status-line">{createMessage}</span>}
        </div>
      )}
      <input className="text-input" placeholder="Search my projects" value={projectFilter} onChange={e => { setProjectFilter(e.target.value); setProjectOffset(0); }} />
      <select className="text-input" value={project?.projectId ?? ""} onChange={(e) => openProject(e.target.value)}>
        <option value="">Open project</option>
        {project && !projects.some(item => item.project_id === project.projectId) && <option value={project.projectId}>{project.name}</option>}
        {projects.map((item) => <option value={item.project_id} key={item.project_id} disabled={item.data_status === "missing"}>{item.name}{item.data_status === "missing" ? " (files missing)" : ""}</option>)}
      </select>
      <div className="project-pagination">
        <button className="command" disabled={projectOffset === 0} onClick={() => setProjectOffset(value => Math.max(0, value - 50))}>Previous</button>
        <span>{projectTotal} projects</span>
        <button className="command" disabled={projectOffset + 50 >= projectTotal} onClick={() => setProjectOffset(value => value + 50)}>Next</button>
      </div>
      <div className="upload-actions">
        <button className="command" disabled={!project} title={project ? "Add videos or frame folders that are on the pod" : "Open or create a project first"} onClick={() => setPodOpen(true)} style={{ gridColumn: "1 / -1" }}>
          <HardDrive size={18} /> Add from pod
        </button>
      </div>
      {podOpen && <PodBrowser onClose={() => setPodOpen(false)} onImport={onImportFromPod} />}
      {createMessage && !showCreate && <span className="status-line">{createMessage}</span>}
      {project && (
        <div className="meta project-meta">
          <strong>{project.name}</strong>
          {project.videos.length === 0 && <span>No videos yet: click Add from pod</span>}
        </div>
      )}
      {project && project.videos.length > 0 && (
        <div className="video-picker">
          <div className="video-picker-title">
            <span>Videos</span>
            <span>{project.videos.length}</span>
          </div>
          {project.videos.length > 5 && (
            <label className="video-search">
              <Search size={15} />
              <input value={videoFilter} onChange={(event) => setVideoFilter(event.target.value)} placeholder="Search videos" />
            </label>
          )}
          <div className="video-list">
            {filteredVideos.map(({ video, index }) => {
              const active = video.videoId === project.activeVideoId;
              const label = videoDisplayLabel(video);
              return (
                <div key={video.videoId} style={{ position: "relative", display: "grid" }}>
                <button
                  className={`video-item ${active ? "selected" : ""}`}
                  style={{ paddingRight: 30 }}
                  disabled={Boolean(video.importState && video.importState !== "ready")}
                  onClick={() => video.videoId && openVideo(video.videoId)}
                  title={video.sourcePath ?? label}
                >
                  <span className="video-name-row">
                    <span className="video-index">#{index + 1}</span>
                    <span className="video-name">{video.name}</span>
                  </span>
                  <span className="video-path">{video.relativePath ?? video.videoId}</span>
                  {(!video.importState || video.importState === "ready") && <span className="video-meta">{video.frameCount} frames · {video.fps.toFixed(2)} fps · {video.width}×{video.height}</span>}
                  {(video.importState === "queued" || video.importState === "processing") && <span className="video-meta">
                    Preparing on pod… {video.importDone ?? 0}{video.importTotal ? ` / ${video.importTotal}` : ""} frames
                    <progress style={{ width: "100%" }} value={video.importDone ?? 0} max={video.importTotal || undefined} />
                  </span>}
                  {video.importState === "failed" && <span className="video-meta" style={{ color: "#b42318" }}>Failed: {video.importError}</span>}
                </button>
                <button type="button" className="video-remove" title="Remove from project (the pod file is not touched)" aria-label={`Remove ${video.name}`}
                  onClick={() => video.videoId && void onRemoveVideo(video.videoId, video.name)}
                  style={{ position: "absolute", top: 4, right: 4, border: "none", background: "transparent", color: "#64748b", cursor: "pointer", padding: 4, borderRadius: 5, lineHeight: 0 }}>
                  <Trash2 size={15} />
                </button>
                </div>
              );
            })}
            {filteredVideos.length === 0 && <span className="empty-prompts">No matching videos</span>}
          </div>
        </div>
      )}
      {project && (
        <details className="path-manager">
          <summary>Project Paths</summary>
          <PathRow label="Project Directory" value={project.paths.project_dir} />
          <PathRow label="Frames" value={project.paths.active_frames_dir} />
          <PathRow label="Masks" value={project.paths.active_masks_dir} />
          <PathRow label="Exports" value={project.paths.active_exports_dir} />
        </details>
      )}
    </section>
  );
}

function safeFolderName(value: string) {
  return (value.trim() || "project").replace(/[\\/:*?"<>|]+/g, "-").replace(/\s+/g, "_").slice(0, 80);
}

function joinPath(root: string, folder: string) {
  const cleanedRoot = root.replace(/[\\/]+$/, "");
  const cleanedFolder = folder.replace(/^[\\/]+/, "");
  return `${cleanedRoot}/${cleanedFolder}`;
}

function isVideoFile(file: File) {
  const name = file.name.toLowerCase();
  return file.type.startsWith("video/") || /\.(avi|m4v|mkv|mov|mp4|mpeg|mpg|webm)$/.test(name);
}

function videoDisplayLabel(video: ProjectInfo["videos"][number]) {
  return [video.name, video.relativePath, video.videoId].filter(Boolean).join(" ");
}

function PathRow({ label, value }: { label: string; value?: string }) {
  if (!value) return null;
  return (
    <div className="path-row" title={value}>
      <span>{label}</span>
      <code>{value}</code>
    </div>
  );
}
