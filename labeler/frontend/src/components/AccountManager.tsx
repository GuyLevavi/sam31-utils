import { useEffect, useState, type FormEvent } from "react";
import { KeyRound, Plus, RefreshCw, Search, X } from "lucide-react";
import axios from "axios";
import { api } from "../api/client";
import type { User } from "../types/account";

function describeError(error: unknown) {
  const detail = axios.isAxiosError(error) ? error.response?.data?.detail : undefined;
  return typeof detail === "string" ? detail : "Action failed: check input and retry.";
}

export default function AccountManager({ user, onClose }: { user: User; onClose: () => void }) {
  const [users, setUsers] = useState<User[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("all");
  const [creating, setCreating] = useState(false);
  const [target, setTarget] = useState<User | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    let active = true;
    api.get<{ users: User[] }>("/auth/users")
      .then(result => { if (active) setUsers(result.data.users); })
      .catch(failure => { if (active) setError(describeError(failure)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  async function refresh() {
    setLoading(true);
    try { setUsers((await api.get<{ users: User[] }>("/auth/users")).data.users); }
    finally { setLoading(false); }
  }

  function clearEditor() {
    setCreating(false); setTarget(null); setUsername(""); setPassword(""); setConfirmation("");
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (busy || (!creating && !target)) return;
    if (password !== confirmation) { setError("The passwords do not match"); return; }
    setBusy(true); setError(""); setNotice("");
    try {
      if (target) {
        await api.post(`/auth/users/${target.id}/password`, { password });
        if (target.id === user.id) { clearEditor(); window.location.reload(); return; }
        setNotice(`Password reset for ${target.username}; they must log in again.`);
      } else {
        await api.post("/auth/users", { username, password });
        setQuery(""); setStatus("all");
        setNotice(`Account ${username} created.`);
      }
      clearEditor();
      await refresh();
    } catch (failure) { setError(describeError(failure)); }
    finally { setBusy(false); }
  }

  async function toggleActive(item: User) {
    if (busy || item.id === user.id) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await api.patch(`/auth/users/${item.id}`, { active: !item.active });
      setNotice(item.active ? `${item.username} disabled; old logins revoked.` : `${item.username} enabled.`);
      await refresh();
    } catch (failure) { setError(describeError(failure)); }
    finally { setBusy(false); }
  }

  const rows = users.filter(item => item.username.toLowerCase().includes(query.trim().toLowerCase()) &&
    (status === "all" || item.active === (status === "active")));

  return <section className="project-manager account-manager" role="dialog" aria-modal="true" aria-labelledby="account-manager-title">
    <div className="project-manager-inner">
      <header className="project-manager-header"><div><h1 id="account-manager-title">Accounts</h1><p>Create accounts, enable/disable them, or reset passwords.</p></div><button className="command" onClick={onClose}>Back to labeling</button></header>
      <div className="project-manager-toolbar">
        <label className="project-owner-filter"><span>Status</span><select className="text-input" value={status} onChange={event => setStatus(event.target.value)}><option value="all">All accounts</option><option value="active">Active</option><option value="disabled">Disabled</option></select></label>
        <div className="project-search-field"><Search size={17} aria-hidden="true" /><input aria-label="Search account name" placeholder="Search account name…" value={query} onChange={event => setQuery(event.target.value)} />{query && <button type="button" aria-label="Clear search" onClick={() => setQuery("")}><X size={15} /></button>}</div>
        <button className="command project-refresh" disabled={busy || loading} onClick={() => { setError(""); void refresh().catch(failure => setError(describeError(failure))); }}><RefreshCw size={16} className={loading ? "project-refresh-spinning" : ""} />Refresh</button>
        <button className="primary" disabled={busy} onClick={() => { const open = !creating; clearEditor(); setCreating(open); setError(""); setNotice(""); }}><Plus size={17} />New account</button>
      </div>
      {error && <p className="project-manager-error" role="alert">{error}</p>}
      {notice && <p className="project-manager-notice" role="status">{notice}</p>}
      {(creating || target) && <form className="project-manager-editor account-manager-editor" onSubmit={submit}>
        <div className="account-editor-heading"><h2>{target ? `Reset password: ${target.username}` : "New user account"}</h2><p>{target ? "After the reset the account must log in again; projects, annotations and SAM session are kept." : "Regular accounts only see their own projects. Usernames: letters, digits, underscore, dot, hyphen."}</p></div>
        <fieldset disabled={busy}>
          {creating && <label>Username<input autoFocus className="text-input" autoComplete="off" required maxLength={80} pattern="[a-zA-Z0-9_.-]+" value={username} onChange={event => setUsername(event.target.value)} /></label>}
          <label>{target ? "New password" : "Password"} (at least 6 characters)<input autoFocus={Boolean(target)} className="text-input" type="password" autoComplete="new-password" required minLength={6} maxLength={256} value={password} onChange={event => setPassword(event.target.value)} /></label>
          <label>Confirm password<input className="text-input" type="password" autoComplete="new-password" required minLength={6} maxLength={256} value={confirmation} onChange={event => setConfirmation(event.target.value)} /></label>
        </fieldset>
        <div className="account-editor-actions"><button className="primary" disabled={busy}>{busy ? "Working…" : target ? target.id === user.id ? "Reset and log in again" : "Confirm reset" : "Create account"}</button><button type="button" className="command" disabled={busy} onClick={clearEditor}>Cancel</button></div>
      </form>}
      <div className="project-manager-table account-manager-table" aria-busy={loading}><table><colgroup><col className="account-col-name" /><col /><col /><col className="account-col-actions" /></colgroup><thead><tr><th>Account name</th><th>Role</th><th>Status</th><th>Actions</th></tr></thead><tbody>
        {rows.map(item => <tr key={item.id}><td><strong>{item.username}</strong>{item.id === user.id && <span className="account-self-tag">Current account</span>}</td><td>{item.admin ? "Admin" : "User"}</td><td><span className={`account-status ${item.active ? "enabled" : "disabled"}`}><i />{item.active ? "Active" : "Disabled"}</span></td><td><div className="project-manager-actions"><button className="command" disabled={busy} onClick={() => { clearEditor(); setTarget(item); setError(""); setNotice(""); }}><KeyRound size={15} />Reset password</button><button className={`command ${item.active ? "danger" : ""}`} disabled={busy || item.id === user.id} title={item.id === user.id ? "Cannot disable the current account" : undefined} onClick={() => void toggleActive(item)}>{item.active ? "Disable" : "Enable"}</button></div></td></tr>)}
        {rows.length === 0 && <tr><td colSpan={4} className="project-manager-empty">{loading ? "Loading accounts…" : "No matching accounts"}</td></tr>}
      </tbody></table></div>
      <footer className="project-manager-footer"><span>{users.length} accounts{query || status !== "all" ? `, showing ${rows.length}` : ""}</span><span className="account-manager-hint">Disabling an account revokes its logins immediately.</span></footer>
    </div>
  </section>;
}
