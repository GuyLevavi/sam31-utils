import { useClassStore } from "../store/classStore";
import { setNewClass, useClickStore } from "../store/clickStore";
import ClassSelect from "./ClassSelect";

const MOST_BUTTONS = 8;

/** Class of the next objects: one button per class, or a list when there are many or the window is narrow. */
export default function ClassBar() {
  const classes = useClassStore((state) => state.classes);
  const newClass = useClickStore((state) => state.newClass);
  return (
    <div className="class-bar" role="group" aria-label="Class of new objects">
      <span title="Class of the next objects you click. SAM ignores it.">New objects{newClass ? "" : ": class?"}</span>
      {classes.length <= MOST_BUTTONS && <div className={`class-buttons ${newClass ? "" : "unset"}`}>
        {classes.map((name, index) => <button key={name} className={name === newClass ? "active" : ""} aria-pressed={name === newClass}
          title={`New objects are ${name.replace(/_/g, " ")}. Shift+${index + 1} also changes the selected object.`}
          onClick={(event) => { setNewClass(name); event.currentTarget.blur(); }}>{name.replace(/_/g, " ")}</button>)}
      </div>}
      <span className={classes.length <= MOST_BUTTONS ? "class-list narrow-only" : "class-list"}><ClassSelect value={newClass} label="Class of new objects" onPick={setNewClass} /></span>
    </div>
  );
}
