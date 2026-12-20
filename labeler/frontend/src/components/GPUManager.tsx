import { useEffect, useState, type FormEvent } from "react";
import { Cpu, RefreshCw, Save, Power } from "lucide-react";
import axios from "axios";
import { getGPUAdmin, saveGPUSettings, releaseGPUSession, type GPUSettings, type GPUSnapshot, type GPUSession } from "../api/gpu";
import { useAnnotationStore } from "../store/annotationStore";

function describeError(error: unknown) {
  const detail = axios.isAxiosError(error) ? error.response?.data?.detail : undefined;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return "Invalid settings: check the number ranges and GPU list.";
  return error instanceof Error ? error.message : "Action failed, please retry.";
}

export default function GPUManager({ onClose }: { onClose: () => void }) {
  const [snapshot, setSnapshot] = useState<GPUSnapshot | null>(null);
  const [form, setForm] = useState<GPUSettings | null>(null);
  const [loadError, setLoadError] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const value = await getGPUAdmin();
        if (active) { setSnapshot(value); setForm(previous => previous ?? value.settings); setLoadError(""); }
      } catch (failure) { if (active) setLoadError(describeError(failure)); }
    };
    void load();
    const timer = window.setInterval(load, 10000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  async function refresh() {
    setRefreshing(true);
    try { setSnapshot(await getGPUAdmin()); setLoadError(""); }
    catch (failure) { setLoadError(describeError(failure)); }
    finally { setRefreshing(false); }
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    if (!form || busy) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const saved = await saveGPUSettings(form);
      setForm(saved);
      setNotice("Settings saved (kept across restarts). Allocation rules apply to new sessions; the idle-release time also applies to existing ones.");
      await refresh();
      window.dispatchEvent(new Event("sam-resources-changed"));
    } catch (failure) { setError(describeError(failure)); }
    finally { setBusy(false); }
  }

  async function release(session: GPUSession) {
    const detail = session.busy ? "Aborts loading or running inference; unsaved results are lost. " : "Closes the inference session and releases the GPU. ";
    if (!window.confirm(`${session.username} · ${session.project_name}\n${detail}Saved annotations are kept. Continue?`)) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await releaseGPUSession(session.session_id, session.busy);
      if (useAnnotationStore.getState().sessionId === session.session_id) useAnnotationStore.getState().clearSession();
      setNotice("Session released; saved annotations are kept.");
      await refresh();
      window.dispatchEvent(new Event("sam-resources-changed"));
    } catch (failure) { setError(describeError(failure)); }
    finally { setBusy(false); }
  }

  function numberField(name: keyof GPUSettings, label: string, min: number, max: number, divisor = 1) {
    if (!form) return null;
    return <label>{label}<input className="text-input" type="number" required min={min} max={max} step={divisor === 60 ? 0.5 : 1} value={Number(form[name]) / divisor} onChange={event => setForm({ ...form, [name]: event.target.valueAsNumber * divisor })} /></label>;
  }

  return <section className="project-manager gpu-manager" role="dialog" aria-modal="true" aria-labelledby="gpu-manager-title">
    <div className="project-manager-inner">
      <header className="project-manager-header"><div><h1 id="gpu-manager-title"><Cpu size={25} />GPU</h1><p>Configure GPU allocation and auto-release; see what each account is using.</p></div><button className="command" onClick={onClose}>Back to labeling</button></header>
      {(loadError || error) && <p className="project-manager-error" role="alert">{error || loadError}</p>}
      {notice && <p className="project-manager-notice" role="status">{notice}</p>}
      {!form && !loadError && <p>Loading settings…</p>}
      {form && <form className="gpu-settings" onSubmit={save}>
        <header><div><h2>Allocation policy</h2><p>At most one session per account and one inference process per GPU.</p></div><button className="primary" disabled={busy}><Save size={16} />{busy ? "Working…" : "Save settings"}</button></header>
        <fieldset disabled={busy}>
          <label>Model<select className="text-input" value={form.sam_backend} onChange={event => setForm({ ...form, sam_backend: event.target.value as GPUSettings["sam_backend"] })}><option value="sam3_multiplex_video">SAM3.1 multi-object video</option><option value="sam3_video">SAM3 Video</option><option value="mock">Mock mode (no GPU)</option></select></label>
          <label className="gpu-pool-toggle"><span>On-demand GPU pool</span><span><input type="checkbox" checked={form.sam_gpu_pool} onChange={event => setForm({ ...form, sam_gpu_pool: event.target.checked })} />Separate inference process per user</span></label>
          <label>Allowed GPUs<input className="text-input" value={form.sam_gpu_devices} placeholder="Empty = all; e.g. 0,1,3" onChange={event => setForm({ ...form, sam_gpu_devices: event.target.value })} /><small>Physical indices (below) or full GPU UUIDs, comma-separated.</small></label>
          {numberField("sam_gpu_min_free_mb", "Min free VRAM (MiB)", 1, 1048576)}
          {numberField("sam_gpu_max_used_mb", "Max used VRAM (MiB)", 0, 1048576)}
          {numberField("sam_gpu_max_utilization", "Max utilization (%)", 0, 100)}
          {numberField("sam_session_idle_seconds", "Auto-release when idle (minutes)", 0.5, 10080, 60)}
          {numberField("sam_worker_timeout_seconds", "Inference process timeout (s)", 30, 86400)}
        </fieldset>
        <p className="gpu-settings-note">Changing the allow-list does not end existing sessions. Switching model or GPU-pool mode needs all sessions released; turning the GPU pool off returns to the legacy single-process mode (no per-user process, no auto-release).</p>
      </form>}
      <div className="gpu-section-heading"><div><h2>GPU status</h2><p>Refreshes about every 10 s. GPUs used by other programs are never force-released.</p></div><button className="command" disabled={refreshing || busy} onClick={() => void refresh()}><RefreshCw size={16} />Refresh</button></div>
      {snapshot?.discovery_error && <p className="project-manager-error" role="status">{snapshot.discovery_error} Settings can still be saved.</p>}
      <div className="gpu-device-grid">{snapshot?.devices.map(device => <article className="gpu-device" key={device.id}>
        <header><strong>{device.label}</strong><span className={`gpu-state ${device.available ? "free" : ""}`}>{device.reserved ? "Assigned" : !device.allowed ? "Not allowed" : device.available ? "Available" : "Unavailable"}</span></header>
        <small title={device.id}>{device.id}</small>
        <dl><div><dt>Free / total VRAM</dt><dd>{(device.free_memory_mb / 1024).toFixed(1)} / {(device.total_memory_mb / 1024).toFixed(1)} GiB</dd></div><div><dt>Utilization</dt><dd>{device.utilization}%</dd></div></dl>
        <meter min={0} max={device.total_memory_mb} value={device.used_memory_mb} aria-label={`${device.label} Used VRAM`} />
      </article>)}</div>
      <div className="gpu-section-heading"><div><h2>Account Session</h2><p>{snapshot?.sessions.length ?? 0} sessions · Force release aborts the current inference.</p></div></div>
      <div className="project-manager-table gpu-session-table"><table><thead><tr><th>Account</th><th>Project</th><th>Device</th><th>Status</th><th>Actions</th></tr></thead><tbody>
        {snapshot?.sessions.map(session => <tr key={session.session_id}><td><strong>{session.username}</strong></td><td>{session.project_name}</td><td>{session.device}</td><td>{!session.ready ? "Loading" : session.busy ? "Inferring" : `Idle ${Math.floor(session.idle_seconds / 60)} min`}</td><td><button className={`command ${session.busy ? "danger" : ""}`} disabled={busy} onClick={() => void release(session)}><Power size={15} />{session.busy ? "Force release" : "Release"}</button></td></tr>)}
        {snapshot && snapshot.sessions.length === 0 && <tr><td colSpan={5} className="gpu-empty">No sessions; no GPU-pool model loaded.</td></tr>}
      </tbody></table></div>
    </div>
  </section>;
}
