import { useState } from "react";
import axios from "axios";
import { api } from "../api/client";

export default function ChangePasswordDialog({ onClose, onSuccess }: { onClose: () => void; onSuccess: () => void }) {
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (busy) return;
    if (newPassword !== confirmation) { setMessage("The new passwords do not match"); return; }
    setBusy(true); setMessage("");
    try {
      await api.post("/auth/password", { current_password: currentPassword, new_password: newPassword });
      setCurrentPassword(""); setNewPassword(""); setConfirmation("");
      onSuccess();
    } catch (error) {
      const detail = axios.isAxiosError(error) ? error.response?.data?.detail : undefined;
      setMessage(typeof detail === "string" ? detail : "Change failed, please retry");
    } finally { setBusy(false); }
  }

  return <div className="account-screen account-modal" role="dialog" aria-modal="true" aria-labelledby="change-password-title">
    <section className="panel account-card">
      <h2 id="change-password-title">Change my password</h2>
      <p>You will log in again with the new password. Projects, annotations and SAM session are kept.</p>
      <form className="account-form" onSubmit={submit}>
        <label>Current password<input autoFocus className="text-input" type="password" autoComplete="current-password" required maxLength={256} value={currentPassword} onChange={event => setCurrentPassword(event.target.value)} /></label>
        <label>New password (at least 6 characters)<input className="text-input" type="password" autoComplete="new-password" required minLength={6} maxLength={256} value={newPassword} onChange={event => setNewPassword(event.target.value)} /></label>
        <label>Confirm new password<input className="text-input" type="password" autoComplete="new-password" required minLength={6} maxLength={256} value={confirmation} onChange={event => setConfirmation(event.target.value)} /></label>
        {message && <p role="alert">{message}</p>}
        <button className="primary" disabled={busy}>{busy ? "Saving…" : "Change and log in again"}</button>
        <button className="command" type="button" disabled={busy} onClick={onClose}>Cancel</button>
      </form>
    </section>
  </div>;
}
