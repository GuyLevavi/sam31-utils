import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from functools import wraps
from threading import RLock

from app.services import annotation_database as database
from app.services.propagation_plan import runs

from app.utils.color import color_for_object
from app.utils.project_registry import project_root
from app.utils.paths import video_dir


EMPTY, STALE, LOST, REFILLED = 1, 2, 3, 4  # track_state values, see annotation_database.py
LEAD_IN = 6  # frames SAM's mask memory spans
ALL_MASKS = 'SELECT object_id,frame FROM frames UNION SELECT object_id,frame FROM outside'  # also those put aside by set_absent


def _within(ranges: list[list[int]], frame: int) -> bool:
    return any(low <= frame <= high for low, high in ranges)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def serialized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class AnnotationStore:
    def __init__(self, projects_dir: Path):
        self.projects_dir = projects_dir
        self._lock = RLock()

    @serialized
    def project_dir(self, project_id: str) -> Path:
        return project_root(self.projects_dir, project_id)

    @serialized
    def annotations_path(self, project_id: str, video_id: str | None = None) -> Path:
        if video_id:
            return video_dir(self.projects_dir, project_id, video_id) / "annotations.json"
        active_video_id = self._active_video_id(project_id)
        if active_video_id:
            return video_dir(self.projects_dir, project_id, active_video_id) / "annotations.json"
        return self.project_dir(project_id) / "annotations.json"

    @serialized
    def init_annotations(self, project_id: str, video_id: str | None = None) -> dict[str, Any]:
        data = self._default_annotations(project_id, video_id)
        self.save(project_id, data, video_id)
        return data

    @serialized
    def load(self, project_id: str, video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            return self._normalize(database.snapshot(db), project_id, video_id)

    @serialized
    def save(self, project_id: str, data: dict[str, Any], video_id: str | None = None) -> None:
        with self._database(project_id, video_id) as db:
            database.replace(db, data)

    @serialized
    def _database(self, project_id: str, video_id: str | None = None):
        return database.connect(self.annotations_path(project_id, video_id), self._default_annotations(project_id, video_id))

    @serialized
    def object_records(self, project_id: str, video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            return {str(k): json.loads(v) for k, v in db.execute('SELECT id,data FROM objects ORDER BY id')}

    @serialized
    def summary(self, project_id: str, video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            return {'objects': {str(k): json.loads(v) for k, v in db.execute('SELECT id,data FROM objects ORDER BY id')},
                    'annotated_frames': [f for (f,) in db.execute('SELECT DISTINCT frame FROM frames ORDER BY frame')]}

    @serialized
    def counts(self, project_id: str, video_id: str | None = None) -> dict[str, int]:
        """label_ui_kit: cheap per-video progress numbers for the sidebar / project list."""
        with self._database(project_id, video_id) as db:
            frames = db.execute('SELECT COUNT(DISTINCT frame) FROM frames').fetchone()[0]
            objects = db.execute('SELECT COUNT(*) FROM objects').fetchone()[0]
        return {'annotated_frames': int(frames), 'objects': int(objects)}

    @serialized
    def revision(self, project_id: str, video_id: str | None = None) -> tuple[int, int]:
        with self._database(project_id, video_id):
            pass
        stat = self.annotations_path(project_id, video_id).with_suffix('.sqlite3').stat()
        return stat.st_mtime_ns, stat.st_size

    @serialized
    def next_object_id(self, data: dict[str, Any]) -> int:
        ids = [int(k) for k in data.get("objects", {}).keys()]
        return max(ids, default=0) + 1

    @serialized
    def ensure_object(self, project_id: str, object_id: int | None, category: str | None, frame_index: int = 0, video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            if object_id is None:
                object_id = db.execute('SELECT COALESCE(MAX(id),0)+1 FROM objects').fetchone()[0]
            row = db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()
            obj = json.loads(row[0]) if row else {
                'object_id': object_id, 'track_id': object_id,
                'category': category or f'object {object_id}', 'color': color_for_object(object_id),
                'visible': True, 'locked': False, 'created_frame': frame_index}
            if not row:
                taken = {self._folder(json.loads(data)) for (data,) in db.execute('SELECT data FROM objects')}
                folder, copy = self._folder(obj), 1
                while folder in taken:  # an object keeps its folder when it gets another number
                    copy += 1
                    folder = f'object_{object_id}_{copy}'
                obj['folder'] = folder
            if category:
                obj['category'] = category
            db.execute('INSERT OR REPLACE INTO objects VALUES (?,?)', (object_id, database.dump(obj)))
            return obj

    def track_state(self, project_id: str, object_id: int, frame_index: int, video_id: str | None = None) -> tuple | None:
        with self._database(project_id, video_id) as db:
            return db.execute('SELECT state,origin FROM track_state WHERE object_id=? AND frame=?', (object_id, frame_index)).fetchone()

    def restore_track_state(self, project_id: str, object_id: int, frame_index: int, state: tuple | None, video_id: str | None = None) -> None:
        """A mask that was out of date when it was corrected is still out of date when it comes back."""
        if state:
            with self._database(project_id, video_id) as db:
                db.execute('INSERT OR REPLACE INTO track_state VALUES (?,?,?,?)', (object_id, frame_index, *state))

    # ---- label_ui_kit: closing gaps in the object numbers ----
    @staticmethod
    def _folder(obj: dict[str, Any]) -> str:
        return obj.get('folder') or f"object_{obj['object_id']}"

    def mask_files(self, project_id: str, frame_index: int, video_id: str | None = None) -> dict[int, Path]:
        """Where the mask of each object on this frame is written."""
        masks = video_dir(self.projects_dir, project_id, video_id) / 'masks'
        return {int(k): masks / self._folder(obj) / f'{frame_index:06d}.png' for k, obj in self.object_records(project_id, video_id).items()}

    @serialized
    def renumber(self, project_id: str, video_id: str | None = None) -> dict[int, int]:
        """Give the objects the numbers 1 to N, in the same order. Returns old -> new for every object.

        One database transaction; mask files stay where they are, because each object remembers its folder."""
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            records = {object_id: json.loads(data) for object_id, data in db.execute('SELECT id,data FROM objects ORDER BY id')}
            numbers = {old: new for new, old in enumerate(records, 1)}
            moved = {old: new for old, new in numbers.items() if old != new}
            for table in ('keyframes', 'track_state', 'outside'):  # leftovers of deleted objects must not end up with another one
                db.execute(f'DELETE FROM {table} WHERE object_id NOT IN (SELECT id FROM objects)')
            for old, new in moved.items():  # ascending, so the new number is always free by now
                obj = records[old]
                changed = {**obj, 'object_id': new, 'track_id': new, 'folder': self._folder(obj)}
                if obj.get('category') == f'object {old}':
                    changed['category'] = f'object {new}'
                if tuple(obj.get('color') or ()) == color_for_object(old):
                    changed['color'] = color_for_object(new)
                db.execute('UPDATE objects SET id=?, data=? WHERE id=?', (new, database.dump(changed), old))
                for table in ('keyframes', 'track_state'):
                    db.execute(f'UPDATE {table} SET object_id=? WHERE object_id=?', (new, old))
                for table in ('frames', 'outside'):
                    rows = [(new, database.dump({**json.loads(data), 'object_id': new, 'track_id': new}), frame, old)
                            for frame, data in db.execute(f'SELECT frame,data FROM {table} WHERE object_id=?', (old,))]
                    db.executemany(f'UPDATE {table} SET object_id=?, data=? WHERE frame=? AND object_id=?', rows)
            prompts = [(prompt_id, json.loads(data)) for prompt_id, data in db.execute('SELECT id,data FROM prompts')]
            for prompt_id, prompt in prompts:
                old = prompt.get('object_id')
                if old in moved:
                    db.execute('UPDATE prompts SET data=? WHERE id=?', (database.dump({**prompt, 'object_id': moved[old]}), prompt_id))
                elif old is not None and old not in records:
                    db.execute('DELETE FROM prompts WHERE id=?', (prompt_id,))
        return numbers

    @serialized
    def add_prompt(self, project_id: str, prompt: dict[str, Any], video_id: str | None = None) -> None:
        with self._database(project_id, video_id) as db:
            db.execute('INSERT INTO prompts(data) VALUES (?)', (database.dump(prompt),))

    @serialized
    def save_frame_object(self, project_id: str, frame_index: int, annotation: dict[str, Any], is_keyframe: bool, video_id: str | None = None) -> None:
        self.save_frame_objects(project_id, frame_index, [annotation], is_keyframe, video_id)

    @serialized
    def save_frame_objects(self, project_id: str, frame_index: int, annotations: list[dict[str, Any]], is_keyframe: bool, video_id: str | None = None) -> None:
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            for annotation in annotations:
                object_id = int(annotation['object_id'])
                if is_keyframe:
                    self._back_in_picture(db, object_id, frame_index)
                row = db.execute('SELECT data FROM frames WHERE frame=? AND object_id=?', (frame_index, object_id)).fetchone()
                saved = dict(annotation)
                if row and 'locked' not in saved:
                    saved['locked'] = bool(json.loads(row[0]).get('locked', False))
                db.execute('INSERT OR REPLACE INTO frames VALUES (?,?,?)', (frame_index, object_id, database.dump(saved)))
                db.execute('DELETE FROM track_state WHERE object_id=? AND frame=?', (object_id, frame_index))
                if is_keyframe:
                    db.execute('INSERT OR IGNORE INTO keyframes VALUES (?,?)', (frame_index, object_id))

    # ---- label_ui_kit: which frames are done, per object ----
    @serialized
    def tracks(self, project_id: str, video_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Compact per-object timeline: frame ranges with a mask, tracked-but-absent, out of date, said to be out of the picture; prompted frames."""
        with self._database(project_id, video_id) as db:
            out = {object_id: {'masks': [], 'empty': [], 'stale': [], 'keys': [], 'points': {}} for (object_id,) in db.execute('SELECT id FROM objects')}
            absent = {object_id: self._absent(db, object_id) for object_id in out}
            for name, query in (('masks', 'SELECT object_id,frame FROM frames'), ('keys', 'SELECT object_id,frame FROM keyframes'),
                                ('empty', f'SELECT object_id,frame FROM track_state WHERE state={EMPTY}'),
                                ('stale', f'''SELECT t.object_id,t.frame FROM track_state t WHERE t.state={STALE} OR (t.state={LOST}
                                    AND EXISTS (SELECT 1 FROM frames f WHERE f.object_id=t.object_id AND f.frame=t.frame))''')):
                for object_id, frame in db.execute(query):
                    if object_id in out and not _within(absent[object_id], frame):
                        out[object_id][name].append(frame)
            for (text,) in db.execute('SELECT data FROM prompts ORDER BY id'):  # the last click set per frame wins
                prompt = json.loads(text)
                if prompt.get('points') and prompt.get('object_id') in out and not _within(absent[prompt['object_id']], prompt['frame_index']):
                    out[prompt['object_id']]['points'][str(prompt['frame_index'])] = prompt['points']
        return {str(k): {'masks': runs(v['masks']), 'empty': runs(v['empty']), 'stale': runs(v['stale']), 'keys': sorted(v['keys']), 'points': v['points'],
                         'absent': absent[k]}
                for k, v in out.items()}

    @serialized
    def frames_to_track(self, project_id: str, object_ids: list[int], start: int, end: int, redo: bool = False,
                        video_id: str | None = None) -> dict[int, set[int]]:
        """Frames in [start, end] without a usable mask. Prompted, hand-edited and locked frames are never redone, and frames
        where the object is not in the picture are never tracked."""
        need: dict[int, set[int]] = {}
        with self._database(project_id, video_id) as db:
            for object_id in object_ids:
                done = self._protected(db, object_id)
                if not redo:
                    done |= {f for (f,) in db.execute('SELECT frame FROM frames WHERE object_id=?', (object_id,))}
                    state = dict(db.execute('SELECT frame,state FROM track_state WHERE object_id=?', (object_id,)).fetchall())
                    done |= {f for f, value in state.items() if value == EMPTY}
                    done -= {f for f, value in state.items() if value in (STALE, LOST)}
                absent = self._absent(db, object_id)
                need[object_id] = {f for f in range(start, end + 1) if f not in done and not _within(absent, f)}
        return need

    @serialized
    def frames_to_refill(self, project_id: str, object_ids: list[int], video_id: str | None = None) -> dict[int, set[int]]:
        """Frames where SAM had lost the object before it was clicked again: they are tracked back from that click."""
        with self._database(project_id, video_id) as db:
            return {object_id: {f for (f,) in db.execute('SELECT frame FROM track_state WHERE object_id=? AND state=?', (object_id, LOST))}
                    for object_id in object_ids}

    @serialized
    def anchors(self, project_id: str, video_id: str | None = None) -> dict[int, list[int]]:
        """Per object that can be tracked from its saved masks: the frames set by hand (clicked, drawn, detected), else its first mask."""
        with self._database(project_id, video_id) as db:
            keys: dict[int, list[int]] = {}
            for object_id, frame in db.execute('SELECT k.object_id,k.frame FROM keyframes k JOIN frames f ON f.frame=k.frame AND f.object_id=k.object_id ORDER BY k.frame'):
                keys.setdefault(object_id, []).append(frame)
            first = db.execute(f'''SELECT f.object_id,MIN(f.frame) FROM frames f LEFT JOIN track_state t ON t.object_id=f.object_id AND t.frame=f.frame
                WHERE t.state IS NULL OR t.state NOT IN ({STALE},{LOST}) GROUP BY f.object_id''').fetchall()
            known = {object_id for (object_id,) in db.execute('SELECT id FROM objects')}
        return {object_id: keys.get(object_id, [frame]) for object_id, frame in first if object_id in known}

    @serialized
    def seed_masks(self, project_id: str, object_ids: list[int], start: int, step: int, video_id: str | None = None) -> dict[int, dict[int, str]]:
        """Masks a pass starting at `start` can begin from, per object: frame -> file. The nearest up-to-date one behind it and
        up to LEAD_IN frames further back, so that SAM sees the object move first, but never past a mask set by hand."""
        root = self.project_dir(project_id)
        out: dict[int, dict[int, str]] = {}
        with self._database(project_id, video_id) as db:
            for object_id in object_ids:
                hand = {f for (f,) in db.execute('SELECT frame FROM keyframes WHERE object_id=?', (object_id,))}
                rows = db.execute(f'''SELECT f.frame,f.data FROM frames f LEFT JOIN track_state t ON t.object_id=f.object_id AND t.frame=f.frame
                    WHERE f.object_id=? AND (f.frame-?)*?<0 AND (t.state IS NULL OR t.state NOT IN ({STALE},{LOST}))
                    ORDER BY f.frame*? DESC LIMIT ?''', (object_id, start, step, step, LEAD_IN + 1)).fetchall()
                seeds: dict[int, str] = {}
                for frame, data in rows:
                    if seeds and abs(frame - next(iter(seeds))) > LEAD_IN:
                        break
                    seeds[frame] = str(root / json.loads(data)['mask_path'])
                    if frame in hand:
                        break
                if seeds:
                    out[object_id] = seeds
        return out

    @serialized
    def is_lost(self, project_id: str, object_id: int, frame_index: int, video_id: str | None = None) -> bool:
        """SAM tracked the object through this frame and did not find it."""
        with self._database(project_id, video_id) as db:
            row = db.execute('SELECT state FROM track_state WHERE object_id=? AND frame=?', (object_id, frame_index)).fetchone()
            has_mask = db.execute('SELECT 1 FROM frames WHERE object_id=? AND frame=?', (object_id, frame_index)).fetchone()
        return bool(row and row[0] in (EMPTY, LOST) and not has_mask)

    @serialized
    def skip_ranges(self, project_id: str, video_id: str | None = None) -> list[list[int]]:
        """Frame ranges (inclusive) left out of the YOLO export. Their masks are kept."""
        with self._database(project_id, video_id) as db:
            row = db.execute("SELECT data FROM metadata WHERE key='skip_ranges'").fetchone()
        return json.loads(row[0]) if row else []

    @serialized
    def set_skip_ranges(self, project_id: str, ranges: list[tuple[int, int]], frame_count: int, video_id: str | None = None) -> list[list[int]]:
        merged: list[list[int]] = []
        for low, high in sorted((max(0, min(pair)), min(frame_count - 1, max(pair))) for pair in ranges):
            if low > high:
                continue
            if merged and low <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        with self._database(project_id, video_id) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('skip_ranges',?)", (database.dump(merged),))
        return merged

    # ---- label_ui_kit: RGB or infrared, where someone corrected the automatic tag (services/modality.py) ----
    @serialized
    def modality_fixes(self, project_id: str, video_id: str | None = None) -> list[list]:
        """[first frame, last frame, 'rgb' | 'ir' | 'unsure'], in order and without overlap."""
        with self._database(project_id, video_id) as db:
            row = db.execute("SELECT data FROM metadata WHERE key='modality_fixes'").fetchone()
        return json.loads(row[0]) if row else []

    @serialized
    def set_modality(self, project_id: str, low: int, high: int, tag: str | None, video_id: str | None = None) -> list[list]:
        """Correct the frames low to high; None goes back to the automatic tag there."""
        with self._database(project_id, video_id) as db:
            row = db.execute("SELECT data FROM metadata WHERE key='modality_fixes'").fetchone()
            fixes = []
            for start, end, old in json.loads(row[0]) if row else []:
                fixes += [part for part in ([start, min(end, low - 1), old], [max(start, high + 1), end, old]) if part[0] <= part[1]]
            if tag:
                fixes.append([low, high, tag])
            fixes.sort()
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('modality_fixes',?)", (database.dump(fixes),))
        return fixes

    # ---- label_ui_kit: frames where an object is not in the picture, set by hand (start, end, single frames) ----
    @staticmethod
    def _absent(db, object_id: int) -> list[list[int]]:
        row = db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()
        return json.loads(row[0]).get('absent', []) if row else []

    @serialized
    def set_absent(self, project_id: str, object_id: int, ranges: list[tuple[int, int]], frame_count: int, video_id: str | None = None) -> list[list[int]]:
        """Frame ranges (inclusive) without the object. Its masks there are put aside, not deleted, and are never tracked again."""
        merged = [list(span) for span in runs({f for a, b in ranges for f in range(max(0, min(a, b)), min(frame_count - 1, max(a, b)) + 1)})]
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM objects WHERE id=?', (object_id,)).fetchone():
                raise KeyError(object_id)
            masks = [f for (f,) in db.execute('SELECT frame FROM frames WHERE object_id=? UNION SELECT frame FROM outside WHERE object_id=?', (object_id, object_id))]
            if all(_within(merged, f) for f in masks):
                raise ValueError(f'That would leave #{object_id} without any mask. To remove it completely, use the bin in its row.')
            self._put_absent(db, object_id, merged)
        return merged

    @serialized
    def numbers(self, project_id: str, video_id: str | None = None) -> set[int]:
        with self._database(project_id, video_id) as db:
            return {k for (k,) in db.execute('SELECT id FROM objects')}

    @serialized
    def first_and_last(self, project_id: str, video_id: str | None = None) -> dict[int, tuple[int, int]]:
        """The first and last frame with a mask, per object."""
        with self._database(project_id, video_id) as db:
            return {k: (low, high) for k, low, high in db.execute('SELECT object_id,MIN(frame),MAX(frame) FROM frames GROUP BY object_id')}

    @staticmethod
    def _put_absent(db, object_id: int, ranges: list[list[int]], reopened: list[dict] | None = None) -> None:
        """Store the ranges and move masks to where they now belong. reopened: ranges cut short by a click, for undoing it."""
        obj = json.loads(db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()[0])
        db.execute('UPDATE objects SET data=? WHERE id=?', (database.dump({**obj, 'absent': ranges, 'reopened': reopened or []}), object_id))
        for low, high in ranges:
            db.execute('''INSERT OR REPLACE INTO outside SELECT f.object_id,f.frame,f.data,k.frame IS NOT NULL FROM frames f
                LEFT JOIN keyframes k ON k.object_id=f.object_id AND k.frame=f.frame WHERE f.object_id=? AND f.frame BETWEEN ? AND ?''', (object_id, low, high))
            for table in ('frames', 'keyframes'):
                db.execute(f'DELETE FROM {table} WHERE object_id=? AND frame BETWEEN ? AND ?', (object_id, low, high))
        for frame, data, keyframe in db.execute('SELECT frame,data,keyframe FROM outside WHERE object_id=?', (object_id,)).fetchall():
            if _within(ranges, frame):
                continue
            db.execute('INSERT OR IGNORE INTO frames VALUES (?,?,?)', (frame, object_id, data))
            if keyframe:
                db.execute('INSERT OR IGNORE INTO keyframes VALUES (?,?)', (frame, object_id))
                db.execute('DELETE FROM track_state WHERE object_id=? AND frame=?', (object_id, frame))
            db.execute('DELETE FROM outside WHERE object_id=? AND frame=?', (object_id, frame))

    def _back_in_picture(self, db, object_id: int, frame_index: int) -> None:
        """A click or drawing on a frame said to be without the object: it is back from there on."""
        ranges = self._absent(db, object_id)
        span = next((span for span in ranges if _within([span], frame_index)), None)
        if span is None:
            return
        db.execute('DELETE FROM outside WHERE object_id=? AND frame=?', (object_id, frame_index))
        db.executemany('INSERT OR REPLACE INTO track_state VALUES (?,?,?,?)', [(object_id, f, STALE, frame_index) for (f,) in db.execute(
            'SELECT frame FROM outside WHERE object_id=? AND frame>? AND frame<=?', (object_id, frame_index, span[1])).fetchall()])
        left = [other for other in ranges if other != span] + ([[span[0], frame_index - 1]] if frame_index > span[0] else [])
        before = json.loads(db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()[0]).get('reopened', [])
        self._put_absent(db, object_id, sorted(left), [*before, {'frame': frame_index, 'range': span}])

    def _undo_back_in_picture(self, db, object_id: int, frame_index: int) -> None:
        row = db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()
        reopened = json.loads(row[0]).get('reopened', []) if row else []
        for item in [item for item in reopened if item['frame'] == frame_index]:
            low, high = item['range']
            later = [f for (f,) in db.execute('SELECT frame FROM keyframes WHERE object_id=? AND frame>? AND frame<=?', (object_id, frame_index, high))]
            spans = [*self._absent(db, object_id), [low, min(later, default=high + 1) - 1]]
            self._put_absent(db, object_id, [list(span) for span in runs({f for a, b in spans for f in range(a, b + 1)})],
                             [other for other in reopened if other != item])

    @staticmethod
    def _protected(db, object_id: int) -> set[int]:
        keys = {f for (f,) in db.execute('SELECT k.frame FROM keyframes k JOIN frames f ON f.frame=k.frame AND f.object_id=k.object_id WHERE k.object_id=?', (object_id,))}
        return keys | {f for (f,) in db.execute("SELECT frame FROM frames WHERE object_id=? AND data LIKE '%\"locked\":true%'", (object_id,))}

    @serialized
    def mark_corrected(self, project_id: str, object_id: int, frame_index: int, video_id: str | None = None, again: bool = False) -> None:
        """A new prompt on frame_index makes the masks tracked past it out of date, up to the next prompted frame.
        again: the frame was prompted before, so those masks came from it and are no good without it either."""
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            self._keep_out_of_date(db, object_id, frame_index)
            db.execute('DELETE FROM track_state WHERE object_id=? AND frame=?', (object_id, frame_index))
            protected = self._protected(db, object_id)
            self._mark_lost_before(db, object_id, frame_index, protected)
            for low, high in self._tracked_from(db, object_id, frame_index):
                db.execute('DELETE FROM track_state WHERE object_id=? AND frame>=? AND frame<? AND state<>?', (object_id, low, high, STALE))
                rows = [(object_id, f, STALE, None if again else frame_index) for (f,) in db.execute(
                    f'SELECT frame FROM ({ALL_MASKS}) WHERE object_id=? AND frame>=? AND frame<?', (object_id, low, high)) if f not in protected]
                db.executemany('INSERT OR IGNORE INTO track_state VALUES (?,?,?,?)', rows)

    @staticmethod
    def _mark_lost_before(db, object_id: int, frame_index: int, protected: set[int]) -> None:
        """SAM lost the object some frames before this click (an RGB/IR switch, say): have those tracked back from it."""
        state = {f: (value, origin) for f, value, origin in db.execute(
            'SELECT frame,state,origin FROM track_state WHERE object_id=? AND frame<?', (object_id, frame_index))}
        lost, frame = [], frame_index - 1
        while frame not in protected and frame in state and (state[frame][0] in (EMPTY, LOST) or state[frame] == (REFILLED, frame_index)):
            lost.append((object_id, frame, LOST, frame_index))
            frame -= 1
        db.executemany('INSERT OR REPLACE INTO track_state VALUES (?,?,?,?)', lost)

    @staticmethod
    def _prompted(db, object_id: int | None = None) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        """Per object the frames with a prompt: those to be seen, and those a start or end frame hides. Hand-drawn masks do not steer SAM."""
        seen, hidden = {}, {}
        for found, query in ((seen, 'SELECT k.object_id,k.frame,f.data FROM keyframes k JOIN frames f ON f.frame=k.frame AND f.object_id=k.object_id WHERE 1'),
                             (hidden, 'SELECT k.object_id,k.frame,k.data FROM outside k WHERE k.keyframe')):
            for owner, frame, data in db.execute(query + (' AND k.object_id=?' if object_id else ''), (object_id,) if object_id else ()):
                if '"source":"manual"' not in data:
                    found.setdefault(owner, []).append(frame)
        return seen, hidden

    @staticmethod
    def _source(prompted: tuple[dict, dict], object_id: int, frame_index: int, back: bool) -> int | None:
        """The prompted frame that a mask tracked on frame_index comes from."""
        for frames in prompted:
            if behind := [f for f in frames.get(object_id, ()) if (f > frame_index if back else f < frame_index)]:
                return min(behind) if back else max(behind)
        return None

    @staticmethod
    def _tracked_from(db, object_id: int, frame_index: int) -> list[tuple[int, int]]:
        """Half-open frame ranges whose masks follow from a prompt on frame_index: up to the next prompted frame, and
        whatever else was tracked from it."""
        prompted = [f for frames in AnnotationStore._prompted(db, object_id) for f in frames.get(object_id, ()) if f != frame_index]
        before, after = [f for f in prompted if f < frame_index], [f for f in prompted if f > frame_index]
        spans = [(frame_index + 1, min(after, default=1 << 40)), (frame_index if before else 0, frame_index)]
        # masks know what they were tracked from: elsewhere those of this frame, and just before it those from further on
        low = max(before, default=-1)
        for frame, source in db.execute("""SELECT frame, json_extract(data, '$.by') FROM frames WHERE object_id=?1 AND json_extract(data, '$.by') IS NOT NULL
                UNION SELECT frame, json_extract(data, '$.by') FROM outside WHERE object_id=?1 AND json_extract(data, '$.by') IS NOT NULL ORDER BY 1""", (object_id,)).fetchall():
            if source != frame_index and not (low < frame < frame_index < source) or any(a <= frame < b for a, b in spans[:2]):
                continue
            if len(spans) > 2 and spans[-1][1] == frame:
                spans[-1] = (spans[-1][0], frame + 1)
            else:
                spans.append((frame, frame + 1))
        return spans

    @staticmethod
    def _keep_out_of_date(db, object_id: int, frame_index: int) -> None:
        """The clicks on frame_index change. Masks made out of date by clicks on other frames may come from these, so
        taking those other clicks back must not make them count as good again."""
        db.execute('UPDATE track_state SET origin=NULL WHERE object_id=? AND state=? AND origin<>?', (object_id, STALE, frame_index))

    def follows(self, project_id: str, object_id: int, frame_index: int, source: int, video_id: str | None = None) -> bool:
        """Whether a mask tracked on frame_index comes from the prompt on source."""
        with self._database(project_id, video_id) as db:
            return any(low <= frame_index < high for low, high in self._tracked_from(db, object_id, source))

    @serialized
    def forget_click(self, project_id: str, object_id: int, frame_index: int, video_id: str | None = None) -> None:
        """Take back the clicks on one frame. Masks they made out of date are good again; masks tracked from them are not."""
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT data FROM frames WHERE object_id=? AND frame=?', (object_id, frame_index)).fetchone()
            self._keep_out_of_date(db, object_id, frame_index)
            protected = self._protected(db, object_id)
            for low, high in self._tracked_from(db, object_id, frame_index):
                stale = {f for (f,) in db.execute('SELECT frame FROM track_state WHERE object_id=? AND state=?', (object_id, STALE))}
                redone = [f for (f,) in db.execute(f'SELECT frame FROM ({ALL_MASKS}) WHERE object_id=? AND frame>=? AND frame<?', (object_id, low, high))
                          if f not in stale and f not in protected]
                db.execute('DELETE FROM track_state WHERE object_id=? AND frame>=? AND frame<? AND (origin=? OR state=?)', (object_id, low, high, frame_index, EMPTY))
                db.executemany('INSERT OR REPLACE INTO track_state VALUES (?,?,?,NULL)', [(object_id, f, STALE) for f in redone])
            # what was tracked back from this click goes with it: still lost where nothing was found, out of date where it was
            db.execute('''UPDATE track_state SET origin=NULL, state=CASE WHEN EXISTS (SELECT 1 FROM frames f WHERE f.object_id=track_state.object_id
                AND f.frame=track_state.frame) THEN ? ELSE ? END WHERE object_id=? AND origin=? AND state IN (?,?)''',
                       (STALE, EMPTY, object_id, frame_index, LOST, REFILLED))
            for table in ('frames', 'keyframes', 'track_state'):
                db.execute(f'DELETE FROM {table} WHERE object_id=? AND frame=?', (object_id, frame_index))
            for prompt_id, text in db.execute('SELECT id,data FROM prompts').fetchall():
                prompt = json.loads(text)
                if prompt.get('object_id') == object_id and prompt.get('frame_index') == frame_index:
                    db.execute('DELETE FROM prompts WHERE id=?', (prompt_id,))
            self._undo_back_in_picture(db, object_id, frame_index)
        if row:
            self._delete_mask_file(project_id, json.loads(row[0]))

    def set_by_hand(self, project_id: str, frame_index: int, video_id: str | None = None) -> set[int]:
        """Objects whose mask on this frame was clicked, drawn or locked, perhaps since the running propagation was planned."""
        with self._database(project_id, video_id) as db:
            return {o for (o,) in db.execute('''SELECT f.object_id FROM frames f LEFT JOIN keyframes k ON k.frame=f.frame AND k.object_id=f.object_id
                WHERE f.frame=? AND (k.frame IS NOT NULL OR f.data LIKE '%"locked":true%')''', (frame_index,))}

    @serialized
    def save_tracked_frame(self, project_id: str, frame_index: int, annotations: list[dict[str, Any]], absent: list[int],
                           video_id: str | None = None, back: bool = False) -> None:
        """Store one propagated frame: masks for the objects found, 'not here' for the others. back: tracked backward."""
        removed = []
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            known = {k for (k,) in db.execute('SELECT id FROM objects')}  # an object may be deleted while SAM runs
            prompted = self._prompted(db) if annotations else ({}, {})
            for annotation in annotations:
                object_id = int(annotation['object_id'])
                if object_id in known:
                    db.execute('INSERT OR REPLACE INTO frames VALUES (?,?,?)', (frame_index, object_id, database.dump({**annotation, 'locked': False, 'by': self._source(prompted, object_id, frame_index, back)})))
                    db.execute('DELETE FROM track_state WHERE object_id=? AND frame=? AND state<>?', (object_id, frame_index, LOST))
                    db.execute('UPDATE track_state SET state=? WHERE object_id=? AND frame=?', (REFILLED, object_id, frame_index))
            for object_id in absent:
                if object_id not in known:
                    continue
                row = db.execute('SELECT data FROM frames WHERE frame=? AND object_id=?', (frame_index, object_id)).fetchone()
                if row:
                    removed.append(json.loads(row[0]))
                    db.execute('DELETE FROM frames WHERE frame=? AND object_id=?', (frame_index, object_id))
                db.execute('INSERT OR REPLACE INTO track_state VALUES (?,?,?,NULL)', (object_id, frame_index, EMPTY))
        for annotation in removed:
            self._delete_mask_file(project_id, annotation)

    @serialized
    def _forget_track_state(self, project_id: str, video_id: str | None, object_ids: list[int] | None = None,
                            start: int = 0, end: int = 1 << 40) -> None:
        with self._database(project_id, video_id) as db:
            if object_ids is None:
                db.execute('DELETE FROM track_state WHERE frame BETWEEN ? AND ?', (start, end))
            for object_id in object_ids or []:
                db.execute('DELETE FROM track_state WHERE object_id=? AND frame BETWEEN ? AND ?', (object_id, start, end))
            gone = [object_id for object_id in object_ids or [] if not db.execute('SELECT 1 FROM objects WHERE id=?', (object_id,)).fetchone()]
            aside = [json.loads(data) for object_id in gone for (data,) in db.execute('SELECT data FROM outside WHERE object_id=?', (object_id,))]
            db.executemany('DELETE FROM outside WHERE object_id=?', [(object_id,) for object_id in gone])
        for annotation in aside:
            self._delete_mask_file(project_id, annotation)

    @serialized
    def update_frame_object(self, project_id: str, frame_index: int, object_id: int, patch: dict[str, Any], video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT data FROM frames WHERE frame=? AND object_id=?', (frame_index, object_id)).fetchone()
            if not row:
                raise KeyError((frame_index, object_id))
            obj = json.loads(row[0])
            if patch.get('locked') is not None:
                obj['locked'] = patch['locked']
            db.execute('UPDATE frames SET data=? WHERE frame=? AND object_id=?', (database.dump(obj), frame_index, object_id))
            return obj

    @serialized
    def delete_frame_object(self, project_id: str, frame_index: int, object_id: int, video_id: str | None = None) -> bool:
        data = self.load(project_id, video_id)
        frame_key = str(frame_index)
        object_key = str(object_id)
        frame = data.get("frames", {}).get(frame_key)
        if not frame or object_key not in frame.get("objects", {}):
            return False
        annotation = frame["objects"].pop(object_key, None)
        if not frame.get("objects"):
            data.get("frames", {}).pop(frame_key, None)
        data["keyframes"] = [
            keyframe
            for keyframe in data.get("keyframes", [])
            if keyframe["frame_index"] != frame_index or keyframe["object_id"] != object_id
        ]
        self.save(project_id, data, video_id)
        self._forget_track_state(project_id, video_id, [object_id], frame_index, frame_index)
        self._delete_mask_file(project_id, annotation)
        return True

    @serialized
    def delete_object_if_unreferenced(self, project_id: str, object_id: int, video_id: str | None = None) -> bool:
        data = self.load(project_id, video_id)
        key = str(object_id)
        for frame in data.get("frames", {}).values():
            if key in frame.get("objects", {}):
                return False
        if key not in data.get("objects", {}):
            return False
        data["objects"].pop(key, None)
        data["keyframes"] = [k for k in data.get("keyframes", []) if k["object_id"] != object_id]
        data["prompts"] = [p for p in data.get("prompts", []) if p.get("object_id") != object_id]
        self.save(project_id, data, video_id)
        self._forget_track_state(project_id, video_id, [object_id])
        return True

    @serialized
    def batch_delete(
        self,
        project_id: str,
        start_frame: int,
        end_frame: int,
        object_ids: list[int] | None = None,
        delete_annotations: bool = True,
        delete_prompts: bool = True,
        video_id: str | None = None,
    ) -> dict[str, Any]:
        data = self.load(project_id, video_id)
        lower = min(start_frame, end_frame)
        upper = max(start_frame, end_frame)
        selected_ids = {int(object_id) for object_id in object_ids} if object_ids else None
        deleted_annotations: list[dict[str, Any]] = []
        deleted_annotation_count = 0
        affected_frames: set[int] = set()

        if delete_annotations:
            for frame_key in list(data.get("frames", {}).keys()):
                try:
                    frame_index = int(frame_key)
                except ValueError:
                    continue
                if frame_index < lower or frame_index > upper:
                    continue
                frame = data.get("frames", {}).get(frame_key, {})
                objects = frame.get("objects", {})
                for object_key in list(objects.keys()):
                    try:
                        object_id = int(object_key)
                    except ValueError:
                        continue
                    if selected_ids is not None and object_id not in selected_ids:
                        continue
                    annotation = objects.pop(object_key, None)
                    if annotation:
                        deleted_annotations.append(annotation)
                        deleted_annotation_count += 1
                        affected_frames.add(frame_index)
                if not objects:
                    data.get("frames", {}).pop(frame_key, None)

            data["keyframes"] = [
                keyframe
                for keyframe in data.get("keyframes", [])
                if not (
                    lower <= int(keyframe["frame_index"]) <= upper
                    and (selected_ids is None or int(keyframe["object_id"]) in selected_ids)
                )
            ]

        deleted_prompt_count = 0
        if delete_prompts:
            kept_prompts = []
            for prompt in data.get("prompts", []):
                frame_index = self._optional_int(prompt.get("frame_index"))
                if frame_index is None:
                    kept_prompts.append(prompt)
                    continue
                object_id = self._optional_int(prompt.get("object_id"))
                prompt_matches = lower <= frame_index <= upper and (
                    selected_ids is None or (object_id is not None and object_id in selected_ids)
                )
                if prompt_matches:
                    deleted_prompt_count += 1
                    affected_frames.add(frame_index)
                else:
                    kept_prompts.append(prompt)
            data["prompts"] = kept_prompts

        deleted_object_ids = self._drop_unreferenced_objects(data)
        self.save(project_id, data, video_id)
        if delete_annotations:
            self._forget_track_state(project_id, video_id, sorted(selected_ids) if selected_ids else None, lower, upper)
        if deleted_object_ids:
            self._forget_track_state(project_id, video_id, deleted_object_ids)
        for annotation in deleted_annotations:
            self._delete_mask_file(project_id, annotation)
        return {
            "deleted_annotations": deleted_annotation_count,
            "deleted_prompts": deleted_prompt_count,
            "deleted_object_ids": deleted_object_ids,
            "affected_frames": sorted(affected_frames),
        }

    def frame_annotations(self, project_id: str, frame_index: int, video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            objects = {str(k): json.loads(v) for k, v in db.execute('SELECT object_id,data FROM frames WHERE frame=?', (frame_index,))}
        return {'frame_index': frame_index, 'objects': objects}

    @serialized
    def update_object(self, project_id: str, object_id: int, patch: dict[str, Any], video_id: str | None = None) -> dict[str, Any]:
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()
            if not row:
                raise KeyError(object_id)
            obj = json.loads(row[0])
            for field in ['category', 'visible', 'locked', 'color']:
                if patch.get(field) is not None:
                    obj[field] = patch[field]
            db.execute('UPDATE objects SET data=? WHERE id=?', (database.dump(obj), object_id))
            return obj

    @serialized
    def delete_object(self, project_id: str, object_id: int, video_id: str | None = None) -> None:
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            masks = [json.loads(data) for (data,) in db.execute('SELECT data FROM frames WHERE object_id=?1 UNION ALL SELECT data FROM outside WHERE object_id=?1', (object_id,))]
            db.execute('DELETE FROM objects WHERE id=?', (object_id,))
            for table in ('frames', 'keyframes', 'track_state', 'outside'):
                db.execute(f'DELETE FROM {table} WHERE object_id=?', (object_id,))
            for prompt_id, text in db.execute('SELECT id,data FROM prompts').fetchall():
                if json.loads(text).get('object_id') == object_id:
                    db.execute('DELETE FROM prompts WHERE id=?', (prompt_id,))
        for annotation in masks:
            self._delete_mask_file(project_id, annotation)

    # ---- label_ui_kit: what the user looked at and calls good ----
    @serialized
    def accept_masks(self, project_id: str, object_id: int, low: int, high: int, video_id: str | None = None) -> list[tuple[int, int, int | None]]:
        """Out-of-date masks from low to high are good as they are. Returns what is needed to take that back."""
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute(f'''SELECT t.frame,t.state,t.origin FROM track_state t JOIN frames f ON f.object_id=t.object_id AND f.frame=t.frame
                WHERE t.object_id=? AND t.frame BETWEEN ? AND ? AND t.state IN ({STALE},{LOST}) ORDER BY t.frame''', (object_id, low, high)).fetchall()
            db.executemany('DELETE FROM track_state WHERE object_id=? AND frame=?', [(object_id, frame) for frame, _, _ in rows])
        return rows

    @serialized
    def unaccept_masks(self, project_id: str, object_id: int, rows: list[tuple[int, int, int | None]], video_id: str | None = None) -> None:
        with self._database(project_id, video_id) as db:
            db.executemany('''INSERT OR IGNORE INTO track_state SELECT object_id,frame,?,? FROM frames WHERE object_id=? AND frame=?''',
                           [(state, origin, object_id, frame) for frame, state, origin in rows if state in (STALE, LOST)])

    @serialized
    def set_finished(self, project_id: str, object_id: int, finished: bool, video_id: str | None = None) -> dict[str, Any]:
        """A finished object is left alone by Propagate until it is opened again."""
        with self._database(project_id, video_id) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()
            if not row:
                raise KeyError(object_id)
            obj = {**json.loads(row[0]), 'finished': finished}
            db.execute('UPDATE objects SET data=? WHERE id=?', (database.dump(obj), object_id))
        return obj

    @serialized
    def put_modality_fixes(self, project_id: str, fixes: list[tuple[int, int, str]], video_id: str | None = None) -> None:
        with self._database(project_id, video_id) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('modality_fixes',?)", (database.dump(sorted(map(list, fixes))),))

    @serialized
    def nearest_object_mask(self, project_id: str, object_id: int, start_frame: int, video_id: str | None = None) -> tuple[int, dict[str, Any]] | None:
        with self._database(project_id, video_id) as db:
            before = db.execute('SELECT frame,data FROM frames WHERE object_id=? AND frame<=? ORDER BY frame DESC LIMIT 1', (object_id, start_frame)).fetchone()
            after = db.execute('SELECT frame,data FROM frames WHERE object_id=? AND frame>? ORDER BY frame LIMIT 1', (object_id, start_frame)).fetchone()
            rows = [r for r in (before, after) if r]
            if not rows:
                return None
            frame, value = min(rows, key=lambda r: abs(r[0] - start_frame))
            return frame, json.loads(value)

    @serialized
    def _default_annotations(self, project_id: str, video_id: str | None = None) -> dict[str, Any]:
        return {"project_id": project_id, "video_id": video_id, "objects": {}, "frames": {}, "prompts": [], "keyframes": []}

    @serialized
    def _normalize(self, data: dict[str, Any], project_id: str, video_id: str | None = None) -> dict[str, Any]:
        normalized = self._default_annotations(project_id, video_id)
        if isinstance(data, dict):
            normalized.update(data)
        normalized["project_id"] = normalized.get("project_id") or project_id
        normalized["video_id"] = normalized.get("video_id") or video_id
        for key, default in self._default_annotations(project_id).items():
            if key not in normalized or normalized[key] is None:
                normalized[key] = default
        if not isinstance(normalized["objects"], dict):
            normalized["objects"] = {}
        if not isinstance(normalized["frames"], dict):
            normalized["frames"] = {}
        if not isinstance(normalized["prompts"], list):
            normalized["prompts"] = []
        if not isinstance(normalized["keyframes"], list):
            normalized["keyframes"] = []
        return normalized

    @serialized
    def _active_video_id(self, project_id: str) -> str | None:
        project_file = self.project_dir(project_id) / "project.json"
        if not project_file.exists():
            return None
        project = json.loads(project_file.read_text(encoding="utf-8"))
        return project.get("active_video_id")

    @serialized
    def _drop_unreferenced_objects(self, data: dict[str, Any]) -> list[int]:
        referenced: set[str] = set()
        for frame in data.get("frames", {}).values():
            referenced.update(frame.get("objects", {}).keys())
        deleted: list[int] = []
        for object_key in list(data.get("objects", {}).keys()):
            if object_key in referenced:
                continue
            data.get("objects", {}).pop(object_key, None)
            try:
                deleted.append(int(object_key))
            except ValueError:
                continue
        if deleted:
            deleted_set = set(deleted)
            data["keyframes"] = [k for k in data.get("keyframes", []) if int(k.get("object_id", -1)) not in deleted_set]
            data["prompts"] = [p for p in data.get("prompts", []) if self._optional_int(p.get("object_id")) not in deleted_set]
        return deleted

    @serialized
    def _optional_int(self, value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @serialized
    def _delete_mask_file(self, project_id: str, annotation: dict[str, Any] | None) -> None:
        if not annotation:
            return
        mask = annotation.get("mask_path")
        if not isinstance(mask, str) or not mask:
            return
        root = self.project_dir(project_id).resolve()
        path = (root / mask).resolve()
        if root not in path.parents and path != root:
            return
        path.unlink(missing_ok=True)
