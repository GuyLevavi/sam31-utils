// label_ui_kit: all instructions in one large window, one page per topic. On-screen hints stay short and point here.
import { X } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useClassStore } from "../store/classStore";
import ObjectMark from "./ObjectMark";

const TOPICS = [
  ["start", "Quick start"],
  ["mouse", "Mouse"],
  ["keys", "Keyboard"],
  ["objects", "Telling objects apart"],
  ["timeline", "Objects bar"],
  ["propagate", "Propagate"],
  ["span", "Start and end"],
  ["fix", "Fixing masks"],
  ["undo", "Undo and finishing"],
  ["find", "Find by text or box"],
  ["modality", "RGB and IR"],
  ["classes", "Classes and skipping"],
  ["export", "Videos and export"],
  ["sam", "SAM and memory"],
] as const;

export type HelpTopic = typeof TOPICS[number][0];

const K = ({ children }: { children: ReactNode }) => <kbd>{children}</kbd>;

function Keys({ rows }: { rows: Array<[ReactNode, ReactNode]> }) {
  return <table className="help-keys"><tbody>{rows.map(([keys, what], index) => <tr key={index}><th scope="row">{keys}</th><td>{what}</td></tr>)}</tbody></table>;
}

function Lane({ kind }: { kind: "solid" | "stale" | "lost" | "none" | "key" | "absent" | "skip" }) {
  return <span className={`help-lane ${kind}`} aria-hidden="true" />;
}

export default function HelpWindow({ topic, onTopic, onClose }: { topic: HelpTopic; onTopic: (topic: HelpTopic) => void; onClose: () => void }) {
  const page = useRef<HTMLDivElement>(null);
  const [opener] = useState(() => document.activeElement as HTMLElement | null);
  useEffect(() => { page.current?.scrollTo({ top: 0 }); page.current?.focus(); }, [topic]);
  useEffect(() => () => opener?.focus?.(), [opener]);

  return (
    <div className="account-screen account-modal help-window" role="dialog" aria-modal="true" aria-label="Help" onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="help-card">
        <nav className="help-nav" aria-label="Help topics">
          <strong>Help</strong>
          {TOPICS.map(([id, title]) => <button key={id} className={id === topic ? "active" : ""} aria-current={id === topic ? "page" : undefined} onClick={() => onTopic(id)}>{title}</button>)}
        </nav>
        <div className="help-page" ref={page} tabIndex={-1}>
          <h2>{TOPICS.find(([id]) => id === topic)?.[1]}</h2>
          <Page topic={topic} go={onTopic} />
        </div>
        <button className="help-close" title="Close (Esc)" aria-label="Close help" onClick={onClose}><X size={18} /></button>
      </div>
    </div>
  );
}

function Page({ topic, go }: { topic: HelpTopic; go: (topic: HelpTopic) => void }) {
  const classes = useClassStore((state) => state.classes);
  const link = (to: HelpTopic, text: string) => <button className="help-link" onClick={() => go(to)}>{text}</button>;
  switch (topic) {
    case "start": return <>
      <p className="help-lead">Label one clip from start to end:</p>
      <ol className="help-steps">
        <li><b>Open a clip.</b> Pick it in the list on the left. SAM starts by itself.</li>
        <li><b>Pick the class</b> of the next objects at the top, under <b>New objects</b>.</li>
        <li><b>Mark each object.</b> <K>Shift</K> + left click makes a new one. Left click adds a missing part, right click cuts away what does not belong.</li>
        <li><b>Propagate.</b> Press <K>G</K>. SAM follows every object through the clip.</li>
        <li><b>Check.</b> Step with <K>A</K> and <K>D</K>, or play with <K>Space</K>. Where a mask goes wrong, click to fix it and press <K>G</K> again.</li>
        <li><b>Finish.</b> Set the clip to <b>Done</b> in the list. Done clips go into the YOLO export.</li>
      </ol>
      <p className="help-note">Everything is saved as you go. After a break, open the clip and carry on.</p>
      <p>Next: {link("mouse", "Mouse")} · {link("fix", "Fixing masks")} · {link("propagate", "Propagate")}</p>
    </>;
    case "mouse": return <>
      <h3>Marking</h3>
      <Keys rows={[
        [<K>Left click</K>, <>Add to the selected object. With nothing selected, make a new one.</>],
        [<K>Right click</K>, <>Cut away from the selected object.</>],
        [<><K>Shift</K> + <K>Left click</K></>, <>Make a new object.</>],
        [<K>Left click on a point</K>, <>Remove that point.</>],
      ]} />
      <h3>Choosing an object</h3>
      <Keys rows={[
        [<K>Press the wheel</K>, <>Select the object under the mouse. Where masks overlap, press again for the next one.</>],
        [<K>Scroll</K>, <>Next or previous object.</>],
      ]} />
      <h3>Moving around</h3>
      <Keys rows={[
        [<><K>Shift</K> + <K>Scroll</K></>, <>Next or previous frame.</>],
        [<><K>Ctrl</K> + <K>Scroll</K></>, <>Zoom at the mouse.</>],
        [<K>Hold the wheel and drag</K>, <>Move the picture. <K>Alt</K> + drag does the same.</>],
      ]} />
    </>;
    case "keys": return <div className="help-columns">
      <section><h3>Frames</h3><Keys rows={[
        [<><K>A</K> <K>D</K></>, "Previous, next frame (also ← →)"],
        [<><K>Shift</K> + <K>A</K> <K>D</K></>, "10 frames"],
        [<><K>Home</K> <K>End</K></>, "First, last frame"],
        [<><K>Alt</K> + <K>←</K> <K>→</K></>, "Previous, next clicked frame of the selected object (also [ ])"],
        [<><K>S</K> <K>Shift</K> + <K>S</K></>, "Next, previous RGB/IR switch"],
        [<K>Space</K>, "Play or pause"],
        [<><K>,</K> <K>.</K></>, "Play slower, faster"],
      ]} /></section>
      <section><h3>Objects</h3><Keys rows={[
        [<><K>1</K> … <K>99</K></>, "Select by number; type 1 and 2 quickly for #12"],
        [<K>Tab</K>, "Next object (with Shift: previous)"],
        [<K>N</K>, "Select nothing"],
        [<><K>I</K> <K>O</K></>, "First, last frame of the selected object"],
        [<K>Delete</K>, "Not on this frame (again: put it back)"],
        [<K>F</K>, "Finished with this object (again: open it)"],
        [<><K>C</K> <K>Shift</K> + <K>C</K></>, "Out-of-date masks here, or all of the object, are good"],
        [<K>H</K>, "Hide or show the selected object"],
        [<K>L</K>, "Numbers on the picture on or off"],
        [<><K>Shift</K> + <K>1</K> …</>, "Class of the selected object and of new ones"],
      ]} /></section>
      <section><h3>Work</h3><Keys rows={[
        [<K>G</K>, "Propagate everything; again to stop"],
        [<><K>Shift</K> + <K>G</K></>, "Propagate the selected object only; during a run: queue it"],
        [<><K>Ctrl</K> + <K>Z</K></>, "Undo"],
        [<><K>Ctrl</K> + <K>Y</K></>, "Redo (also Ctrl + Shift + Z)"],
        [<K>X</K>, "Start or end a skipped range"],
        [<><K>Shift</K> + <K>X</K></>, "Skip the messy switch you are on"],
        [<K>Esc</K>, "Cancel"],
      ]} /></section>
      <section><h3>Tools</h3><Keys rows={[
        [<K>W</K>, "Click objects"],
        [<K>T</K>, "Find all by text"],
        [<K>Q</K>, "Find all by an example box"],
        [<K>V</K>, "Edit mask outlines"],
        [<K>R</K>, "Draw a box mask"],
        [<K>P</K>, "Draw a polygon mask"],
      ]} /></section>
      <section><h3>View</h3><Keys rows={[
        [<K>0</K>, "Fit the picture to the window"],
        [<><K>F2</K> <K>F3</K></>, "Left, right panel"],
        [<><K>PgUp</K> <K>PgDn</K></>, "Previous, next video"],
        [<K>?</K>, "This window"],
      ]} /></section>
    </div>;
    case "objects": return <>
      <p className="help-lead">The number of an object decides how it looks.</p>
      <ul>
        <li><b>Last digit = color.</b> #3, #13 and #23 are all yellow.</li>
        <li><b>Tens = line style.</b> Solid up to 9, then dashed, dotted, dash-dot and long dashes. From #50 it starts over.</li>
      </ul>
      <div className="help-marks">{[0, 10, 20, 30, 40].map(tens => <div key={tens}>{[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(digit => tens + digit).map(id => <span key={id}>{id > 0 && <><ObjectMark id={id} />{id}</>}</span>)}</div>)}</div>
      <h3>The selected object</h3>
      <p>It has a white outline, corner marks and a filled number on the picture. Its row in the objects bar is tinted, and its number is at the top left of the picture. Corner marks close in on it when you switch.</p>
      <p>Press <K>L</K> to hide the other numbers when they get in the way.</p>
    </>;
    case "timeline": return <>
      <p className="help-lead">One row per object, one column per frame.</p>
      <Keys rows={[
        [<Lane kind="solid" />, <><b>Solid:</b> has a mask.</>],
        [<Lane kind="stale" />, <><b>Striped:</b> out of date, because you clicked on an earlier frame. Propagate redoes it. If it looks right anyway, press <K>C</K>.</>],
        [<Lane kind="lost" />, <><b>Thin grey line:</b> SAM looked and did not find the object.</>],
        [<Lane kind="none" />, <><b>Blank:</b> not done yet.</>],
        [<Lane kind="key" />, <><b>Diamond:</b> a frame you clicked on or drew. <K>Alt</K> + <K>←</K> <K>→</K> jumps between them.</>],
        [<Lane kind="absent" />, <><b>Grey hatching:</b> not in the picture, set by you. The dark line is its start or end.</>],
        [<Lane kind="skip" />, <><b>Red hatching:</b> skipped, left out of the export.</>],
      ]} />
      <h3>Using it</h3>
      <ul>
        <li><b>Click</b> a row to select the object and go to that frame. <b>Drag</b> to look through frames.</li>
        <li><b>Drag the top edge</b> for more rows. "4 more ↓" means rows are hidden below.</li>
        <li><K>Ctrl</K> + <K>Scroll</K> zooms in time, <K>Shift</K> + <K>Scroll</K> moves along.</li>
      </ul>
      <h3>Gaps in the numbers</h3>
      <p>Deleting #3 leaves #4 as #4. Press <b>Renumber</b> at the top of the bar to move the higher numbers down. Masks, classes and clicks stay with their object; its color and line style follow the new number. If this clip is open in another tab, reload that tab.</p>
      <h3>In each row</h3>
      <ul>
        <li><b>Green dot:</b> Propagate will track this object. <b>Check mark:</b> nothing to do for it. <b>Grey dot:</b> left out, click on it to include it.</li>
        <li><b>Percentage:</b> frames that are up to date, counted from its first mask.</li>
        <li><b>Eye:</b> hide or show. <b>Broken link:</b> leave it out of Propagate and keep its masks; click on the object to include it again.</li>
        <li><b>Bin:</b> delete the object with all its masks. <K>Ctrl</K> + <K>Z</K> brings it back.</li>
      </ul>
    </>;
    case "propagate": return <>
      <p className="help-lead"><K>G</K> tracks every object through the frames where its mask is missing or out of date. The number on the button is how many objects that is with the direction, range and Redo you have set.</p>
      <Keys rows={[
        [<b>Forward</b>, "From each object's first click to the end of the range."],
        [<b>Backward</b>, "From its last click back to the start of the range."],
        [<b>Both ways</b>, "The whole range. Use it for objects you first clicked in the middle."],
        [<b>From, to</b>, "The frames to work on."],
        [<b>Redo</b>, "Track again where masks already exist."],
      ]} />
      <h3>While it runs</h3>
      <ul>
        <li><b>Green row, pulsing dot:</b> being tracked now. The bright marker in the row is the frame SAM is on.</li>
        <li><b>Ring:</b> waiting for its turn. <b>Check mark:</b> finished in this run.</li>
        <li><b>Faded row:</b> not part of this run, because it is up to date or not tracked.</li>
        <li><b>Pale bar:</b> the frames this run will fill.</li>
      </ul>
      <h3>Marking while it runs</h3>
      <ul>
        <li><b>Keep working on the same clip.</b> Click new objects, correct masks, undo, set start and end, draw or delete. Each click waits for the frame SAM is on.</li>
        <li><b>What you touch is tracked again</b> from your click in the same run, after the objects being tracked now. Until then its row shows a ring.</li>
        <li><b>Stop first</b> for Find all and for closing number gaps. Clicks on another clip also wait: SAM has one clip loaded at a time.</li>
      </ul>
      <h3>Several runs in a row</h3>
      <p>During a run, press <b>Queue</b> to line up more: this clip with other settings, one object (<K>Shift</K> + <K>G</K>), or another clip after you open it in the left panel. They run one after the other. Keep the page open. <b>Stop</b> also empties the queue.</p>
      <h3>Speed and memory</h3>
      <p>While it runs you see frames per second, GPU memory and RAM. The result shows the average speed and the highest memory use. Every run is also kept on the pod, with the last measurements before a crash: <code>bash scripts/performance.sh</code> in the kit folder.</p>
      <p>When memory gets high you see a warning. Before it is full, Propagate stops by itself and keeps every finished frame, so the pod is not killed.</p>
      <h3>Good to know</h3>
      <ul>
        <li><b>Stop at any time</b> with <K>G</K>. What is done is kept, and the next run carries on from there.</li>
        <li><b>It starts from the nearest good mask</b> before the gap. Out-of-date masks are never used as a start, and stay visible until they are replaced.</li>
        <li><b>Your own frames are safe.</b> Frames you clicked on, drew or locked are never overwritten.</li>
        <li><b>A new object runs alone.</b> The others are not tracked again.</li>
        <li><b>Many objects:</b> there is no limit of 16. It goes fastest when you click them all on the same frame.</li>
        <li><b>Objects that appear later</b> need their own click.</li>
        <li><b>Objects that leave</b> need an end frame: press <K>O</K> on the last one. See {link("span", "Start and end")}.</li>
      </ul>
    </>;
    case "span": return <>
      <p className="help-lead">Tell Propagate when an object enters and leaves the picture. It never tracks the object outside that time, not even with Redo.</p>
      <Keys rows={[
        [<><K>I</K> or <b>Start here</b></>, "This is the first frame with the selected object."],
        [<><K>O</K> or <b>End here</b></>, "This is the last frame with the selected object."],
        [<><K>Delete</K> or <b>Not here</b></>, "The object is not on this frame. Its mask goes and stays gone."],
      ]} />
      <p className="help-note">Press the same key on the same frame again to take it back. Masks that were hidden return.</p>
      <h3>When an object leaves the picture</h3>
      <ol>
        <li>Select it and go to the last frame where you see it.</li>
        <li>Press <K>O</K>. Any masks after that frame disappear.</li>
      </ol>
      <h3>When it comes back later</h3>
      <p>Go to the frame where you see it again and left click it. It keeps its number and counts as in the picture from there. Then press <K>G</K>.</p>
      <p>Start and end belong to one object. <b>From</b> and <b>to</b> beside Propagate limit a single run for all objects.</p>
    </>;
    case "fix": return <>
      <h3>Part of the object is missing, or too much is covered</h3>
      <p>Left click the missing part, or right click what does not belong. <K>Ctrl</K> + <K>Z</K> brings the old mask back.</p>
      <h3>The mask drifts away after some frames</h3>
      <ol>
        <li>Go to the first bad frame.</li>
        <li>Click there to fix it. The frames after it turn striped.</li>
        <li>Press <K>G</K>. Only the striped frames are redone, up to the next frame you clicked on.</li>
      </ol>
      <h3>The object was lost, for example at an RGB/IR switch</h3>
      <ol>
        <li>Keep the object selected. Its row shows a thin grey line.</li>
        <li>Press <K>S</K> to go to the switch, then to the first frame where you see it again, and left click it.</li>
        <li>Press <K>G</K>. It keeps its number, and the frames just before your click are filled in too.</li>
      </ol>
      <h3>SAM cannot get the outline right</h3>
      <p>Drag the outline with <K>V</K>, or draw the mask by hand with <K>P</K> (polygon) or <K>R</K> (box). This changes that frame only. To carry it on, set <b>From</b> to the next frame and propagate with <b>Redo</b>.</p>
      <h3>An object should not be there</h3>
      <p>Delete it with the bin in its row. To remove it from one frame only, press <K>Delete</K>. If it has left the picture, press <K>O</K> on its last frame.</p>
      <h3>You want SAM to do some frames again</h3>
      <p>Tick <b>Redo</b> beside Propagate and set <b>From</b> and <b>to</b>.</p>
    </>;
    case "undo": return <>
      <h3>Undo and redo</h3>
      <p><K>Ctrl</K> + <K>Z</K> takes back your last change on this clip, <K>Ctrl</K> + <K>Y</K> does it again. The arrows above the picture do the same; point at one to read what it will change.</p>
      <ul>
        <li><b>Covers</b> clicks, drawn masks, new and deleted objects, classes, start and end, skipped ranges, RGB/IR corrections and finished marks.</li>
        <li><b>Not Propagate itself.</b> To change what it made, click to fix it and propagate again.</li>
        <li><b>Undoing a click after Propagate</b> also marks the masks that came from it as out of date.</li>
        <li><b>Each clip has its own list.</b> It is lost when you reload the page.</li>
      </ul>
      <h3>Out-of-date masks that are fine</h3>
      <p>After a correction the frames behind it turn striped. If they look right, there is no need to track them again:</p>
      <Keys rows={[
        [<><K>C</K> or <b>Mask is good</b></>, "The striped stretch around this frame is good as it is."],
        [<><K>Shift</K> + <K>C</K></>, "All striped masks of the selected object."],
      ]} />
      <h3>Finished objects</h3>
      <p>Press <K>F</K> or <b>Finish</b> when an object is right on the whole clip. Its striped masks count as good, and Propagate and clicks leave it alone, also with Redo. <K>F</K> again opens it. The button at the top of the objects bar hides finished rows.</p>
      <p className="help-note">Finished only protects the object. The export still takes every object of a Done clip.</p>
    </>;
    case "find": return <>
      <p className="help-lead">Finds every match on this frame at once. Each match becomes a new object.</p>
      <Keys rows={[
        [<><K>T</K> text <K>Enter</K></>, <>Type what to find, such as <i>car</i>.</>],
        [<><K>Q</K> box <K>Enter</K></>, "Draw a box around one example."],
        [<K>Esc</K>, "Clear the text and the box."],
      ]} />
      <ul>
        <li><b>Use it first,</b> before you click objects. It also finds objects you already have, and makes them twice.</li>
        <li>Matches get the class chosen under <b>New objects</b>, unless your text is a class name itself.</li>
      </ul>
    </>;
    case "modality": return <>
      <p className="help-lead">The strip under the frame numbers shows where the clip is RGB and where it is infrared. SAM loses objects most often at the switches.</p>
      <h3>After Propagate</h3>
      <ol>
        <li>Press <K>S</K> to go to the next switch, <K>Shift</K> + <K>S</K> for the previous one.</li>
        <li>Step a few frames on with <K>D</K> and check the masks. See {link("fix", "Fixing masks")}.</li>
      </ol>
      <h3>Messy switches</h3>
      <p>Where the picture flips back and forth, the strip has a red outline. On such a frame press <b>Skip</b> or <K>Shift</K> + <K>X</K> to leave the stretch out of the YOLO export. Nothing is skipped unless you do.</p>
      <h3>When the tag is wrong</h3>
      <p>Click the strip, set the frames and choose <b>RGB</b>, <b>IR</b> or <b>unsure</b>. <b>Automatic</b> takes your correction back. Corrections are kept with your labels, not in the clip's own files.</p>
      <h3>Where it comes from</h3>
      <ul>
        <li><b>Clips made with <code>prepare.py</code></b> bring it with them, in a <code>.json</code> file beside the video.</li>
        <li><b>Other clips</b> are judged <b>by color</b>: gray is IR. Dark or washed-out RGB can pass as IR, and IR in a color palette as RGB, so look the strip over once.</li>
      </ul>
      <h3>In the export</h3>
      <p>The YOLO export lists the tag of every image in <code>frames.csv</code>. Use <code>data_rgb.yaml</code> or <code>data_ir.yaml</code> in place of <code>data.yaml</code> to score a model on the RGB or IR val images only.</p>
    </>;
    case "classes": return <>
      <h3>Classes</h3>
      <ul>
        <li><b>New objects</b> at the top sets the class of the next ones.</li>
        <li>The list in an object's row changes that object, on all its frames.</li>
        <li><K>Shift</K> + number does both: the selected object and the next ones.</li>
        <li><b>Yellow "class?"</b> means no class yet. Set one before you export.</li>
      </ul>
      {classes.length > 0 && <Keys rows={classes.slice(0, 9).map((name, index) => [<><K>Shift</K> + <K>{index + 1}</K></>, name.replace(/_/g, " ")])} />}
      <h3>Skipping bad frames</h3>
      <ol>
        <li>Press <K>X</K> on the first bad frame.</li>
        <li>Press <K>X</K> again on the last one. <K>Esc</K> cancels.</li>
      </ol>
      <p>Skipped frames keep their masks but are left out of the YOLO export. <K>X</K> on a skipped frame brings the range back.</p>
    </>;
    case "export": return <>
      <h3>Videos</h3>
      <ul>
        <li><b>Add from pod</b> uses files already on the pod. Keep the source file where it is while you label.</li>
        <li><b>Status:</b> To do and In progress are set for you. Set <b>Done</b> yourself.</li>
        <li><b>The three lists above the clips</b> show only RGB, IR or mixed clips, one status, or one side of train and val. <K>PgUp</K> <K>PgDn</K> stay within them.</li>
        <li><b>Removing a clip</b> moves its labels to the project's <code>removed_videos</code> folder. The video file is not touched.</li>
      </ul>
      <h3>YOLO export</h3>
      <p>Press <b>Train / val…</b> above the clips, or <b>YOLO dataset…</b> in the right panel (<K>F3</K>).</p>
      <ol className="help-steps">
        <li><b>Classes.</b> Click one to leave it out. Its labels stay in the project. The class numbers in the export then run on without a gap; <code>data.yaml</code> lists them.</li>
        <li><b>Suggest a split.</b> It gives val your share of the images, of RGB and IR, and of the objects of each class. Clips of one <b>flight</b> stay together, because they show the same vehicles.</li>
        <li><b>Check the flight names.</b> They come from the source video. Give clips the same name if they belong together.</li>
        <li><b>Change sides</b> by clicking train or val in the list. The table follows.</li>
        <li><b>Export.</b> It takes every Done clip and makes a new folder on the pod.</li>
      </ol>
      <p className="help-note">Leave "keep the present val clips" ticked once you have trained. New scores can then be compared with old ones.</p>
      <ul>
        <li>Boxes are drawn around the masks. A frame with no objects gets an empty label file.</li>
        <li><b>Left out:</b> skipped frames, frames with an out-of-date mask, and frames an object was not tracked to. The count is shown at the end.</li>
        <li><b>Before its first mask</b> an object counts as not in the picture. If it was visible earlier, propagate it backward first.</li>
      </ul>
    </>;
    case "sam": return <>
      <p className="help-lead">The SAM button at the top right names the clip SAM has in memory, also while you look at another one. Click it to see everything that is held.</p>
      <ul>
        <li><b>One clip at a time.</b> It is loaded when a video opens or on your first click, and marked <b>in SAM</b> in the list on the left. Looking at another clip leaves it there; clicking or propagating on the other clip swaps it.</li>
        <li><b>Frames.</b> While tracking, SAM keeps the frames it started from and the last 16. The purple line under the frame numbers shows them. Otherwise it keeps none, so memory does not grow with the length of the clip.</li>
        <li><b>Pictures</b> for viewing are kept in normal RAM: a clip is read once in the background after you open it, up to 400 MB for all clips together. If a picture is not there yet, the canvas says so and the masks wait for it.</li>
        <li><b>Masks</b> are on disk as soon as they are made.</li>
        <li><b>Release SAM</b> frees the GPU for other programs. SAM stays loaded until then. The next click or run loads it again, which takes a while.</li>
        <li><b>If the connection is lost,</b> a red bar says so and the page keeps trying. Clicks made meanwhile are sent when it is back.</li>
        <li><b>After a break or a restart</b> just carry on. Tracking continues from the saved masks.</li>
        <li><b>Reset tracking</b> clears what SAM remembers of the clip. All masks are kept.</li>
      </ul>
    </>;
  }
}
