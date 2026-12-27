import { useClassStore } from "../store/classStore";

/** Picks one of the fixed classes. A name that is not in the list shows as unset: it cannot be exported. */
export default function ClassSelect({ value, label, title, onPick }: { value: string; label: string; title?: string; onPick: (category: string) => void }) {
  const classes = useClassStore((state) => state.classes);
  const known = classes.includes(value);
  return (
    <select className={`class-select ${known ? "" : "unset"}`} aria-label={label} title={title} value={known ? value : ""} onChange={(event) => { onPick(event.target.value); event.target.blur(); }}>
      {!known && <option value="" disabled>{value && !/^(new object|object \d+)$/.test(value) ? `${value} → class?` : "class?"}</option>}
      {classes.map((name, index) => <option key={name} value={name}>{name.replace(/_/g, " ")}{index < 9 ? `  (⇧${index + 1})` : ""}</option>)}
    </select>
  );
}
