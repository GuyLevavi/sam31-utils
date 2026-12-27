import axios from "axios";
import { normalizeProject, applyProjectPayload, defaultProjectName, clearWorkspace } from "../utils/project";
import { FolderOpen, FolderPlus, HardDrive, Search, Sparkles, Trash2 } from "lucide-react";
import { activateVideo, createProject, getProject, getVideoStats, importFromPod, importPipelineRun, listProjects, removeVideo, setVideoSplit, setVideoStatus, type LabelStatus, type Split, type ProjectSummary, type VideoStats } from "../api/project";
import PodBrowser from "./PodBrowser";
import HelpTip from "./HelpTip";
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
  const [runOpen, setRunOpen] = useState(false);
  const [runMinScore, setRunMinScore] = useState("0.5");
  const [runClasses, setRunClasses] = useState("");
  const [runStride, setRunStride] = useState("1");
  const [runOffset, setRunOffset] = useState("0");
  const [runKeepSuspect, setRunKeepSuspect] = useState(false);
  const [stats, setStats] = useState<Record<string, VideoStats>>({});

  // per-video progress (labelled frames, objects, status); refreshed after segment / propagate / delete
  useEffect(() => {
    if (!project) { setStats({}); return; }
    const projectId = project.projectId;
    let active = true;
    const load = () => { getVideoStats(projectId).then(value => { if (active) setStats(value); }).catch(() => undefined); };
    load();
    window.addEventListener("video-stats-changed", load);
    return () => { active = false; window.removeEventListener("video-stats-changed", load); };
  }, [project?.projectId, project?.videos.length, project?.videos.filter(video => video.importState === "ready" || !video.importState).length]); // eslint-disable-line react-hooks/exhaustive-deps

  // reopen the last project after a page reload
  useEffect(() => {
    let last: string | null = null;
    try { last = localStorage.getItem("lastProjectId"); } catch { /* private mode */ }
    if (last && !useProjectStore.getState().project) getProject(last).then(data => { if (!useProjectStore.getState().project) applyProjectPayload(data); }).catch(() => { try { localStorage.removeItem("lastProjectId"); } catch { /* ignore */ } });
  }, []);

  async function onStatus(videoId: string, status: LabelStatus | null) {
    if (!project) return;
    try { setStats(await setVideoStatus(project.projectId, videoId, status)); window.dispatchEvent(new Event("projects-changed")); }
    catch (error) { window.alert(axios.isAxiosError(error) && typeof error.response?.data?.detail === "string" ? error.response.data.detail : "Could not change the status."); }
  }
  async function onSplit(videoId: string, split: Split) {
    if (!project) return;
    try { setStats(await setVideoSplit(project.projectId, videoId, split)); }
    catch (error) { window.alert(axios.isAxiosError(error) && typeof error.response?.data?.detail === "string" ? error.response.data.detail : "Could not change train/val."); }
  }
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

  // Pseudo-labels from a pipeline run (pipeline/sam31_video.py) become ordinary objects to review and fix.
  async function onImportRun(paths: string[]) {
    if (!project || !paths.length) return;
    const projectId = project.projectId, videoId = project.activeVideoId;
    const result = await importPipelineRun(projectId, videoId, paths[0], {
      min_score: Number(runMinScore) || 0, stride: Math.max(1, Number(runStride) || 1), frame_offset: Number(runOffset) || 0,
      skip_suspect: !runKeepSuspect, classes: runClasses.trim() ? runClasses.split(",").map(c => c.trim()).filter(Boolean) : undefined });
    if (useProjectStore.getState().project?.projectId === projectId) applyProjectPayload(await getProject(projectId, videoId));
    setCreateMessage(`Imported ${result.annotations} pseudo-labels on ${result.frames} frames (${Object.keys(result.objects).length} objects)`);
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
      listProjects("", 0, 6).then(data => {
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
      <div className="panel-title">Project<HelpTip title="Projects and videos">
        <ul>
          <li><b>Status</b>: <i>To do</i> (no labels) and <i>In progress</i> (some frames labelled) are set automatically. <i>Done</i> is yours to set from the dropdown; <i>Auto</i> goes back to automatic.</li>
          <li><b>train / val</b> decides where a Done clip goes in the YOLO export.</li>
          <li><b>Add from pod</b> uses files already on the pod; nothing is uploaded. With torchcodec a video is only scanned (a second or two) and its frames are decoded when you look at them, so <b>keep the source file where it is</b> while labelling. Without torchcodec the clip is converted to JPEG frames in the background (the Add dialog says which).</li>
          <li>The first view of a far-away frame can take up to a second or two (the decoder starts from the previous keyframe); stepping and playback are read ahead.</li>
          <li><b>Removing a clip</b> moves its masks, labels and exports into the project's <code>removed_videos</code> folder (recoverable by hand) and deletes any JPEG frames made for it. The original video file is never touched.</li>
          <li>The last project you opened reopens after a page reload. <b>Projects</b> lists all of them with how many videos are done.</li>
        </ul>
      </HelpTip></div>
      <div className="current-project" style={{ display: "grid", gap: 2 }}>
        <strong style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={project?.name}>{project ? project.name : "No project open"}</strong>
        {project && <span style={{ color: "#64748b", fontSize: 12 }}>{project.videos.length} video{project.videos.length === 1 ? "" : "s"}{Object.keys(stats).length ? ` · ${Object.values(stats).filter(item => item.label_status === "done").length} done` : ""}</span>}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
      <button className="command" title="All projects: open, rename, trash, restore" onClick={() => window.dispatchEvent(new Event("open-projects"))}>
        <FolderOpen size={18} /> Projects
      </button>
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
      </div>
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
      {projects.filter(item => item.project_id !== project?.projectId).length > 0 && <div className="recent-projects" style={{ display: "grid", gap: 3 }}>
        <span style={{ color: "#64748b", fontSize: 12 }}>Recent</span>
        {projects.filter(item => item.project_id !== project?.projectId).slice(0, 5).map(item => (
          <button key={item.project_id} className="command" disabled={item.data_status === "missing"} title={item.data_status === "missing" ? "Project files missing" : `Open ${item.name}`}
            style={{ justifyContent: "space-between", fontWeight: 400, minHeight: 30 }} onClick={() => void openProject(item.project_id)}>
            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{item.name}</span>
            {typeof item.video_count === "number" && <span style={{ color: "#64748b", fontSize: 11, whiteSpace: "nowrap" }}>{item.videos_done ?? 0}/{item.video_count}</span>}
          </button>))}
      </div>}
      <div className="upload-actions">
        <button className="command" disabled={!project} title={project ? "Add videos or frame folders that are on the pod" : "Open or create a project first"} onClick={() => setPodOpen(true)} style={{ gridColumn: "1 / -1" }}>
          <HardDrive size={18} /> Add from pod
        </button>
        <button className="command" disabled={!project?.activeVideoId} title={project?.activeVideoId ? "Load SAM 3.1 pseudo-labels from a pipeline run folder into this video" : "Open a video first"} onClick={() => setRunOpen(true)} style={{ gridColumn: "1 / -1" }}>
          <Sparkles size={18} /> Import pseudo-labels
        </button>
      </div>
      {podOpen && <PodBrowser onClose={() => setPodOpen(false)} onImport={onImportFromPod} />}
      {runOpen && <PodBrowser single title="Import pseudo-labels" actionLabel="Import into this video"
        hint="Tick a pipeline run folder (holds frames.jsonl from sam31_video.py). Its tracks become objects in the open video, named by class; review and fix them like propagated masks."
        onClose={() => setRunOpen(false)} onImport={onImportRun}>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 8 }}>
          <label>Min score<input className="text-input" value={runMinScore} onChange={e => setRunMinScore(e.target.value)} /></label>
          <label>Classes<input className="text-input" placeholder="all" value={runClasses} onChange={e => setRunClasses(e.target.value)} /></label>
          <label>Every n-th frame<input className="text-input" value={runStride} onChange={e => setRunStride(e.target.value)} /></label>
          <label title="labeler frame = run frame - offset (when this video is a clip of the run's video)">Frame offset<input className="text-input" value={runOffset} onChange={e => setRunOffset(e.target.value)} /></label>
        </div>
        <label style={{ display: "flex", gap: 8, alignItems: "center", fontWeight: 400 }}><input type="checkbox" checked={runKeepSuspect} onChange={e => setRunKeepSuspect(e.target.checked)} /> Also import boxes flagged as suspect (jump guard)</label>
      </PodBrowser>}
      {createMessage && !showCreate && <span className="status-line">{createMessage}</span>}
      {project && project.videos.length === 0 && <span className="empty-prompts">No videos yet: click Add from pod</span>}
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
                  {(!video.importState || video.importState === "ready") && video.videoId && stats[video.videoId] && <span className="video-meta" style={{ paddingBottom: 23 }}>
                    <span title={`${stats[video.videoId].annotated_frames} of ${stats[video.videoId].frame_count || video.frameCount} frames labelled`}>{stats[video.videoId].annotated_frames} labelled · {stats[video.videoId].objects} objects</span>
                  </span>}
                  {(video.importState === "queued" || video.importState === "processing") && <span className="video-meta">
                    Preparing on pod… {video.importDone ?? 0}{video.importTotal ? ` / ${video.importTotal}` : ""} frames
                    <progress style={{ width: "100%" }} value={video.importDone ?? 0} max={video.importTotal || undefined} />
                  </span>}
                  {video.importState === "failed" && <span className="video-meta" style={{ color: "#b42318" }}>Failed: {video.importError}</span>}
                  {video.importNote && video.importState !== "failed" && <span className="video-meta" title={video.importNote}>JPEG frames (no torchcodec)</span>}
                </button>
                {video.videoId && stats[video.videoId] && <select aria-label={`Status of ${video.name}`} title="Label status (Done is set by you; the others follow the labels)"
                  value={stats[video.videoId].label_status_manual ? stats[video.videoId].label_status : ""}
                  onChange={(event) => video.videoId && void onStatus(video.videoId, (event.target.value || null) as LabelStatus | null)}
                  style={{ position: "absolute", bottom: 6, left: 7, width: 122, height: 20, fontSize: 11, fontWeight: 600, border: 0, borderRadius: 5, padding: "0 2px", ...STATUS_LOOK[stats[video.videoId].label_status] }}>
                  <option value="">{stats[video.videoId].label_status_manual ? "Auto" : `${STATUS_NAME[stats[video.videoId].label_status]} (auto)`}</option><option value="todo">To do</option><option value="in_progress">In progress</option><option value="done">Done</option>
                </select>}
                {video.videoId && stats[video.videoId] && <select className={`split-select ${stats[video.videoId].split}`} aria-label={`Dataset half of ${video.name}`} title="Train or val in the YOLO export. Keep clips of one flight on the same side."
                  value={stats[video.videoId].split} onChange={(event) => video.videoId && void onSplit(video.videoId, event.target.value as Split)}>
                  <option value="train">train</option><option value="val">val</option>
                </select>}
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

const STATUS_NAME: Record<LabelStatus, string> = { todo: "To do", in_progress: "In progress", done: "Done" };
const STATUS_LOOK: Record<LabelStatus, { color: string; background: string }> = {
  todo: { color: "#64748b", background: "#f1f5f9" }, in_progress: { color: "#b45309", background: "#fef3c7" }, done: { color: "#047857", background: "#d1fae5" } };

function PathRow({ label, value }: { label: string; value?: string }) {
  if (!value) return null;
  return (
    <div className="path-row" title={value}>
      <span>{label}</span>
      <code>{value}</code>
    </div>
  );
}
