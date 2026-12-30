// label_ui_kit: says so when the labeler on the pod cannot be reached, and loads everything again when it is back.
import { PlugZap, Unplug } from "lucide-react";
import { useEffect, useState } from "react";
import { invalidateVideoAnnotations } from "../api/annotation";
import { getProject } from "../api/project";
import { useAnnotationStore } from "../store/annotationStore";
import { useClickStore } from "../store/clickStore";
import { check, onReconnect, useConnectionStore } from "../store/connectionStore";
import { loadModality } from "../store/modalityStore";
import { useProjectStore } from "../store/projectStore";
import { showChange } from "../store/tokenEdits";
import { isCurrentProject, normalizeObject } from "../utils/project";

async function reload(restarted: boolean) {
  if (restarted) useAnnotationStore.getState().clearSession();  // SAM's session went with it
  window.dispatchEvent(new Event("sam-resources-changed"));
  const { project } = useProjectStore.getState();
  if (!project) return;
  const { projectId, activeVideoId } = project;
  invalidateVideoAnnotations(projectId, activeVideoId);
  try {
    const { annotations } = await getProject(projectId, activeVideoId);
    if (!isCurrentProject(projectId, activeVideoId)) return;
    const { objects, setObjects } = useProjectStore.getState();
    setObjects([...Object.values(annotations?.objects ?? {}).map(normalizeObject), ...objects.filter(item => item.objectId < 0)]);
    void loadModality(false);
    await showChange();
  } catch { /* gone again: the next return loads it */ }
}

export default function ConnectionBanner() {
  const { state, since, restarted } = useConnectionStore();
  const waiting = useClickStore((store) => store.busy.length);
  const [, tick] = useState(0);
  useEffect(() => onReconnect((again) => void reload(again)), []);
  useEffect(() => {
    if (state !== "lost") return;
    const timer = window.setInterval(() => tick(value => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, [state]);
  if (state === "ok") return null;
  const seconds = Math.max(1, Math.round((Date.now() - since) / 1000));
  return state === "lost"
    ? <div className="connection lost" role="alert"><Unplug size={16} /> <strong>Connection to the labeler lost</strong> {seconds < 60 ? `${seconds} s ago` : `${Math.floor(seconds / 60)} min ago`}. Trying again…
        <span>{waiting ? `${waiting === 1 ? "Your last click is" : "Your last clicks are"} sent when it is back. ` : ""}Everything saved before is safe on the pod; other edits have to wait.</span>
        <button onClick={() => void check()}>Try now</button></div>
    : <div className="connection back" role="status"><PlugZap size={16} /> <strong>{restarted ? "The labeler was restarted." : "Connected again."}</strong>{restarted ? "SAM loads again with your next click, and deletions and drawn masks from before the restart cannot be undone." : ""}</div>;
}
