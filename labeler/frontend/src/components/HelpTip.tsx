// label_ui_kit: small "?" that explains a panel. Opens on hover or focus, stays open on click, Esc closes.
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

export default function HelpTip({ title, children }: { title: string; children: ReactNode }) {
  const [hover, setHover] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const open = hover || pinned;

  useLayoutEffect(() => {
    if (!open || !button.current) return;
    const anchor = button.current.getBoundingClientRect();
    const width = Math.min(340, window.innerWidth - 16);
    const height = box.current?.offsetHeight ?? 200;
    const left = Math.max(8, Math.min(anchor.left, window.innerWidth - width - 8));
    const below = anchor.bottom + 6;
    const top = below + height > window.innerHeight - 8 ? Math.max(8, anchor.top - height - 6) : below;
    setPos({ left, top });
  }, [open]);

  useEffect(() => {
    if (!pinned) return;
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent && event.key !== "Escape") return;
      if (event.type === "mousedown" && (box.current?.contains(event.target as Node) || button.current?.contains(event.target as Node))) return;
      setPinned(false);
    };
    window.addEventListener("mousedown", close);
    window.addEventListener("keydown", close);
    return () => { window.removeEventListener("mousedown", close); window.removeEventListener("keydown", close); };
  }, [pinned]);

  return <span className="help-tip" onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}>
    <button ref={button} type="button" className="help-tip-button" aria-label={`Help: ${title}`} aria-expanded={open}
      onFocus={() => setHover(true)} onBlur={() => setHover(false)}
      onClick={(event) => { event.preventDefault(); event.stopPropagation(); setPinned(value => !value); }}>?</button>
    {open && <div ref={box} role="tooltip" className="help-tip-box" style={pos ? { left: pos.left, top: pos.top } : { visibility: "hidden" }}
      onClick={(event) => { event.preventDefault(); event.stopPropagation(); }}>
      <strong>{title}</strong>
      {children}
    </div>}
  </span>;
}
