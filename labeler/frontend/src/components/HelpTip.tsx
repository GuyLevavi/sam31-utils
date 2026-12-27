// label_ui_kit: the "?" beside a panel. It opens the help window at the page about that panel.
import type { HelpTopic } from "./HelpWindow";

export function openHelp(topic: HelpTopic = "start") {
  window.dispatchEvent(new CustomEvent("help:open", { detail: topic }));
}

export default function HelpTip({ topic, title }: { topic: HelpTopic; title: string }) {
  return (
    <button type="button" className="help-tip-button" title={`Help: ${title}`} aria-label={`Help: ${title}`}
      onClick={(event) => { event.preventDefault(); event.stopPropagation(); event.currentTarget.blur(); openHelp(topic); }}>?</button>
  );
}
