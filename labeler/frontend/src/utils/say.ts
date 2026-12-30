import { isOffline } from "../store/connectionStore";

/** Show a short message in the status line (and briefly over the video). */
export function say(message: string) {
  window.dispatchEvent(new CustomEvent("hotkey:message", { detail: message }));
}

export function requestError(error: unknown, fallback = "Request failed."): string {
  const detail = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (isOffline(error)) return "No connection to the labeler, so this was not saved.";
  return error instanceof Error ? error.message : fallback;
}
