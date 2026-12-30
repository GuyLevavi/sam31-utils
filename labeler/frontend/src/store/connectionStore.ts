// label_ui_kit: is the labeler on the pod still there? Asked every few seconds, and at once when a request fails.
import { create } from "zustand";

interface ConnectionState { state: "ok" | "lost" | "back"; since: number; restarted: boolean }
export const useConnectionStore = create<ConnectionState>(() => ({ state: "ok", since: 0, restarted: false }));

const EVERY_MS = 4000;
const LOST_MS = 1500;      // between tries while it is gone
const PATIENCE_MS = 6000;  // a labeler that is busy still answers within this
let server: string | undefined;  // changes when the labeler is restarted
let checking = false;
let timer: number | undefined;
let backTimer: number | undefined;
const listeners = new Set<(restarted: boolean) => void>();

/** Called when the connection is back. */
export function onReconnect(listener: (restarted: boolean) => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

/** No answer from the labeler itself: the network, the port-forward or the gateway in between. */
export function isOffline(error: unknown): boolean {
  const { response, code, name } = (error ?? {}) as { response?: { status: number; data?: { detail?: unknown } }; code?: string; name?: string };
  if (code === "ERR_CANCELED" || name === "AbortError" || name === "CanceledError") return false;
  if (response) return [502, 503, 504].includes(response.status) && typeof response.data?.detail !== "string";
  return code === "ERR_NETWORK" || code === "ECONNABORTED" || error instanceof TypeError;
}

export function reportFailure(error: unknown) {
  if (isOffline(error) || error instanceof Error && /^HTTP 50[234]$/.test(error.message)) void check();
}

/** Resolves when the labeler answers. */
export function connected(): Promise<void> {
  void check();
  return new Promise(resolve => {
    const stop = useConnectionStore.subscribe(({ state }) => { if (state !== "lost") { stop(); resolve(); } });
    window.setTimeout(() => { if (useConnectionStore.getState().state !== "lost") { stop(); resolve(); } }, 1000);
  });
}

async function answers(): Promise<string | undefined> {
  const controller = new AbortController();
  const limit = window.setTimeout(() => controller.abort(), PATIENCE_MS);
  try {
    const response = await fetch("api/ping", { cache: "no-store", signal: controller.signal });
    return response.ok ? String((await response.json()).server) : undefined;  // a gateway's own page is not JSON
  } catch { return undefined; } finally { window.clearTimeout(limit); }
}

export async function check() {
  if (checking) return;
  checking = true;
  window.clearTimeout(timer);
  let found = await answers();
  if (!found && useConnectionStore.getState().state !== "lost") {
    await new Promise(resolve => window.setTimeout(resolve, 500));
    found = await answers();
  }
  const { state } = useConnectionStore.getState();
  if (!found && state !== "lost") {
    window.clearTimeout(backTimer);
    useConnectionStore.setState({ state: "lost", since: Date.now(), restarted: false });
  } else if (found) {
    const restarted = server !== undefined && server !== found;
    server = found;
    if (state === "lost" || restarted) {
      useConnectionStore.setState({ state: "back", restarted });
      window.clearTimeout(backTimer);
      backTimer = window.setTimeout(() => useConnectionStore.setState({ state: "ok" }), 6000);
      for (const listener of listeners) listener(restarted);
    }
  }
  checking = false;
  timer = window.setTimeout(() => void check(), found ? EVERY_MS : LOST_MS);
}

if (typeof document !== "undefined") {
  window.addEventListener("online", () => void check());
  window.addEventListener("offline", () => void check());
  document.addEventListener("visibilitychange", () => { if (!document.hidden) void check(); });
  void check();
}
