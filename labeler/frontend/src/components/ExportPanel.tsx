import { Download } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { exportProject, getExportJob, type ExportJob } from "../api/export";
import { useProjectStore } from "../store/projectStore";
import HelpTip from "./HelpTip";

const terminal = (job: ExportJob) => ["completed", "failed", "cancelled"].includes(job.status);

function describeError(error: unknown): string {
  if (axios.isAxiosError(error) && typeof error.response?.data?.detail === "string") return error.response.data.detail;
  return error instanceof Error ? error.message : "Export failed, please retry";
}

export default function ExportPanel() {
  const project = useProjectStore(state => state.project);
  const key = project ? `export-job:${project.projectId}:${project.activeVideoId ?? "legacy"}` : undefined;
  const currentKey = useRef(key);
  currentKey.current = key;
  const [tracked, setTracked] = useState<{ key: string; id: string } | null>(null);
  const jobId = tracked?.key === key ? tracked?.id : null;
  const [job, setJob] = useState<ExportJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [stride, setStride] = useState(5);

  useEffect(() => {
    setJob(null);
    const saved = key ? localStorage.getItem(key) : null;
    setTracked(key && saved ? { key, id: saved } : null);
    setSubmitting(false);
    setError("");
  }, [key]);

  useEffect(() => {
    if (!project || !jobId) return;
    const projectId = project.projectId;
    const controller = new AbortController();
    let stopped = false;
    let timer: number | undefined;
    async function poll() {
      try {
        const fresh = await getExportJob(projectId, jobId!, controller.signal);
        if (stopped) return;
        setJob(fresh);
        setError("");
        if (!terminal(fresh)) timer = window.setTimeout(poll, 750);
      } catch (failure) {
        if (stopped) return;
        setError(`Progress query failed: ${describeError(failure)}`);
        if (axios.isAxiosError(failure) && failure.response?.status === 404) {
          if (key) localStorage.removeItem(key);
          setTracked(null);
          setJob(null);
        } else {
          timer = window.setTimeout(poll, 2000);
        }
      }
    }
    void poll();
    return () => { stopped = true; controller.abort(); window.clearTimeout(timer); };
  }, [project?.projectId, jobId, key]);

  async function submit(format: string, stride?: number) {
    if (!project || !key || submitting) return;
    const submittedKey = key;
    setSubmitting(true);
    setError("");
    try {
      const created = await exportProject(project.projectId, format, project.activeVideoId, stride);
      localStorage.setItem(submittedKey, created.job_id);
      if (currentKey.current !== submittedKey) return;
      setJob(created);
      setTracked({ key: submittedKey, id: created.job_id });
    } catch (failure) {
      if (currentKey.current === submittedKey) setError(describeError(failure));
    } finally {
      if (currentKey.current === submittedKey) setSubmitting(false);
    }
  }

  const active = submitting || Boolean(jobId && (!job || !terminal(job)));
  return <div className="export-panel">
    <div className="yolo-export">
      <button className="primary" disabled={!project || active} title="All clips marked Done, as one YOLO dataset in a folder on the pod" onClick={() => void submit("yolo", stride)}><Download size={16} /> Export YOLO dataset</button>
      <label>every <input type="number" aria-label="Every Nth frame" min={1} max={1000} value={stride} onChange={event => setStride(Math.min(1000, Math.max(1, Math.round(Number(event.target.value)) || 1)))} /> frames</label>
      <HelpTip title="YOLO export">
        <ul>
          <li>Takes every clip whose status is <b>Done</b>, and puts it in train or val as set in the Videos list. Keep clips of one flight on the same side.</li>
          <li>Each box is drawn around the mask, without stray specks. A frame with nothing on it gets an empty label file, so a Done clip without objects is all background.</li>
          <li><b>Left out:</b> skipped frames (X), frames where a mask is out of date, and frames where an object was not tracked on to the end of the clip. The count is shown when it finishes.</li>
          <li>Before its first mask an object is taken to be out of the picture. If it was visible earlier, propagate it backward.</li>
          <li>Every export is a new folder; delete old ones on the pod when you no longer need them.</li>
        </ul>
      </HelpTip>
    </div>
    <div className={`export-select ${project ? "" : "disabled"}`}>
      <Download size={18} />
      <select disabled={!project || active} value="" onChange={event => { if (event.target.value) void submit(event.target.value); }}>
        <option value="">{active ? "Exporting…" : "Other formats"}</option>
        <option value="project_json">Project JSON</option>
        <option value="mask_png">Mask PNG</option>
        <option value="coco_video_json">COCO JSON</option>
        <option value="all_videos_zip">All Videos ZIP</option>
      </select>
    </div>
    {submitting && <span className="status-line">Submitting background job…</span>}
    {job && <div className="propagation-progress" aria-live="polite">
      <div className="propagation-progress-head"><span>{job.stage}</span><span>{Math.floor(job.progress)}%</span></div>
      <progress aria-label="Export progress" value={job.progress} max={100} />
      {job.status === "queued" && <span className="status-line">Job queued; you can keep labeling.</span>}
      {job.status === "completed" && job.download_url && <a className="command" href={job.download_url.replace(/^\/+/, "")} download><Download size={16} />Download export</a>}
      {job.status === "completed" && job.summary && <span className="status-line">{job.summary}</span>}
      {job.status === "completed" && job.pod_path && <span className="status-line" title={job.pod_path}>Saved on pod: <code style={{ wordBreak: "break-all", userSelect: "all" }}>{job.pod_path}</code></span>}
      {job.error && <span className="status-line" role="alert">{job.error}</span>}
    </div>}
    {error && <span className="status-line" role="alert">{error}</span>}
  </div>;
}
