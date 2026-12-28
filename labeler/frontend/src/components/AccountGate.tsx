import ChangePasswordDialog from "./ChangePasswordDialog";
import { useEffect, useState, type ReactNode } from "react";
import { api } from "../api/client";

import type { User } from "../types/account";
import ProjectManager from "./ProjectManager";
import GPUManager from "./GPUManager";
import AccountManager from "./AccountManager";

function errorMessage(error: unknown): string {
  const detail = (error as { response?: { data?: { detail?: unknown } } }).response?.data?.detail;
  return typeof detail === "string" ? detail : "Action failed: check input (username: letters, digits, _.-; password at least 6 characters)";
}

export default function AccountGate({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);
  const [setup, setSetup] = useState(false);
  const [codeNeeded, setCodeNeeded] = useState(false);
  const [code, setCode] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [page, setPage] = useState<"accounts" | "projects" | "gpu" | null>(null);
  const [passwordOpen, setPasswordOpen] = useState(false);

  useEffect(() => {
    async function init() {
      try {
        const status = await api.get("/auth/status");
        setSetup(!status.data.initialized);
        setCodeNeeded(Boolean(status.data.setup_code_needed));
        if (status.data.initialized) {
          try { setUser((await api.get("/auth/me")).data.user); } catch { /* Login required. */ }
        }
      } catch { setMessage("Cannot reach the server; refresh and retry"); }
      setReady(true);
    }
    void init();
  }, []);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    try {
      if (setup) { await api.post("/auth/setup", { username, password, code }); setSetup(false); }
      setUser((await api.post("/auth/login", { username, password })).data.user);
      setUsername("");
      setPassword("");
    } catch (error) { setMessage(errorMessage(error)); }
    finally { setBusy(false); }
  }

  const form = <form onSubmit={submit} className="account-form">
    <label>Username<input className="text-input" autoComplete="username" value={username} required maxLength={80} pattern="[a-zA-Z0-9_.-]+" onChange={e => setUsername(e.target.value)} /></label>
    <label>Password (at least 6 characters)<input className="text-input" type="password" autoComplete={setup ? "new-password" : "current-password"} required minLength={6} maxLength={256} value={password} onChange={e => setPassword(e.target.value)} /></label>
    {setup && codeNeeded && <label>Setup code (in the labeler's log, printed when it started)<input className="text-input" autoComplete="off" required maxLength={80} value={code} onChange={e => setCode(e.target.value)} /></label>}
    <button className="primary" disabled={busy}>{busy ? "Working…" : setup ? "Create admin and log in" : "Log in"}</button>
  </form>;

  useEffect(() => {
    const open = () => setPage("projects");
    window.addEventListener("open-projects", open);
    return () => window.removeEventListener("open-projects", open);
  }, []);

  if (!ready) return <div className="account-screen">Connecting…</div>;
  if (!user) return <div className="account-screen"><section className="panel account-card">
    <h2>{setup ? "Create the admin account" : "Log in to video labeling"}</h2>
    {setup && <p>The first admin created takes over existing projects. The admin creates other accounts; each sees only its own projects.</p>}
    {form}
    {message && <p role="status">{message}</p>}
  </section></div>;

  return <>
    <div className="account-bar"><span>{user.username}{user.admin ? " · Admin" : ""}</span>
      <button className="command" aria-pressed={page === "projects"} onClick={() => setPage(page === "projects" ? null : "projects")}>Projects</button>
      {Boolean(user.admin) && <button className="command" aria-pressed={page === "accounts"} onClick={() => setPage(page === "accounts" ? null : "accounts")}>Accounts</button>}
      {Boolean(user.admin) && <button className="command" aria-pressed={page === "gpu"} onClick={() => setPage(page === "gpu" ? null : "gpu")}>GPU</button>}
      <button className="command" onClick={() => { setPage(null); setPasswordOpen(true); }}>Change password</button>
      <button className="command" onClick={async () => { await api.post("/auth/logout"); window.location.reload(); }}>Log out</button>
    </div>
    {children}
    {passwordOpen && <ChangePasswordDialog onClose={() => setPasswordOpen(false)} onSuccess={() => window.location.reload()} />}
    {Boolean(user.admin) && page === "accounts" && <AccountManager user={user} onClose={() => setPage(null)} />}
    {Boolean(user.admin) && page === "gpu" && <GPUManager onClose={() => setPage(null)} />}
    {page === "projects" && <ProjectManager user={user} onClose={() => setPage(null)} />}
  </>;
}
