"""label_ui_kit: take back edits that remove or replace masks (deleting, drawing by hand, finding by text).

Before such an edit, cut() keeps the rows it touches in memory and their mask files in <clip>/undo/<token>/. swap() puts
them back and keeps what was there instead under a new token, so that redo is the same thing once more. Tokens live as
long as the labeler runs; the oldest are given up first.

Clicks and start/end frames change what Propagate has to do for the whole object, so all its rows are kept, and the swap is
only done if nothing else happened to it since (seal). Otherwise the page takes the click back in the way that keeps newer
masks (AnnotationStore.forget_click).
"""
import hashlib
import json
import os
import shutil
import sys
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from app.services import annotation_database as database
from app.services.annotation_store import AnnotationStore
from app.utils.color import color_for_object

KEPT = 300
TABLES = {'frames': 'frame,data', 'outside': 'frame,data,keyframe', 'keyframes': 'frame', 'track_state': 'frame,state,origin'}
END = 1 << 40


class CannotUndo(RuntimeError):
    pass


class ChangedSince(CannotUndo):
    pass


@dataclass
class Saved:
    """One object before an edit. row None: it did not exist."""
    object_id: int
    folder: Path  # where its mask files are kept
    start: int
    end: int
    row: dict | None
    rows: dict[str, list[tuple]]
    prompts: list[dict]
    extra: object = None  # what the API keeps about it
    gone: bool = False  # the edit deleted it, so an object with its number now is another one
    files: set[int] | None = None  # frames whose mask files the edit touches; None: all
    after: str | None = None  # how the object was right after the edit

    @property
    def whole(self) -> bool:
        return self.start == 0 and self.end == END


@dataclass
class Cut:
    project_id: str
    video_id: str | None
    folder: Path
    objects: list[Saved] = field(default_factory=list)


class UndoStore:
    def __init__(self, store: AnnotationStore):
        self.store = store
        self._cuts: OrderedDict[str, Cut] = OrderedDict()
        self._lock = threading.RLock()
        self._cleaned: set[Path] = set()

    def cut(self, project_id: str, video_id: str | None, object_ids: Iterable[int], frames: dict[int, tuple[int, int]] | None = None,
            files: dict[int, set[int] | None] | None = None) -> str:
        """Keep these objects as they are now. frames: only this range of them, for objects that the edit does not delete.
        files: mask files of these frames only, where the edit leaves the others as they are."""
        token = uuid.uuid4().hex
        with self._lock, self.store._lock:
            home = self.store.annotations_path(project_id, video_id).parent / 'undo'
            if home not in self._cleaned:  # left by an earlier run of the labeler: nothing knows them any more
                self._cleaned.add(home)
                shutil.rmtree(home, ignore_errors=True)
            cut = Cut(project_id, video_id, home / token)
            with self.store._database(project_id, video_id) as db:
                cut.objects = [self._read(db, object_id, cut.folder / str(object_id), *(frames or {}).get(object_id, (0, END))) for object_id in object_ids]
            for item in cut.objects:
                item.files = (files or {}).get(item.object_id)
                self._keep_files(cut, item)
            self._cuts[token] = cut
            while len(self._cuts) > KEPT:
                shutil.rmtree(self._cuts.popitem(last=False)[1].folder, ignore_errors=True)
        return token

    def objects(self, token: str) -> list[Saved]:
        with self._lock:
            return self._cuts[token].objects if token in self._cuts else []

    def about(self, token: str, project_id: str, video_id: str | None) -> Cut:
        with self._lock:
            cut = self._cuts.get(token)
        if cut is None or (cut.project_id, cut.video_id) != (project_id, video_id):
            raise CannotUndo('This can no longer be undone: the labeler was restarted since.')
        return cut

    def seal(self, token: str) -> str:
        """The edit is done: remember how it left the objects."""
        with self._lock, self.store._lock:
            cut = self._cuts[token]
            with self.store._database(cut.project_id, cut.video_id) as db:
                for item in cut.objects:
                    item.after = _digest(self._read(db, item.object_id, item.folder, 0, END))
        return token

    def swap(self, token: str, project_id: str, video_id: str | None) -> tuple[str, dict[int, int], list[int]]:
        """Bring back what cut() kept. Returns the token to reverse that, new numbers of objects whose own is taken, and
        the objects that are gone now."""
        with self._lock, self.store._lock:
            cut = self.about(token, project_id, video_id)
            with self.store._database(project_id, video_id) as db:
                known = {k for (k,) in db.execute('SELECT id FROM objects')}
                sealed = any(item.after for item in cut.objects)
                if any(item.after and item.after != _digest(self._read(db, item.object_id, item.folder, 0, END)) for item in cut.objects):
                    raise ChangedSince('The object was changed since.')
            moved: dict[int, int] = {}
            for item in cut.objects:
                if item.gone and item.object_id in known:
                    moved[item.object_id] = max([*known, *moved.values(), *(other.object_id for other in cut.objects)]) + 1
                elif not item.whole and item.object_id not in known:
                    raise CannotUndo(f'#{item.object_id} was deleted since.')
            number = {item.object_id: moved.get(item.object_id, item.object_id) for item in cut.objects}
            back = self.cut(project_id, video_id, number.values(), {number[item.object_id]: (item.start, item.end) for item in cut.objects}, {number[item.object_id]: item.files for item in cut.objects})
            for before, item in zip(self._cuts[back].objects, cut.objects):
                before.gone = item.row is None
            with self.store._database(project_id, video_id) as db:
                db.execute('BEGIN IMMEDIATE')
                taken = {self.store._folder(json.loads(data)) for (data,) in db.execute('SELECT data FROM objects')}
                for item in cut.objects:
                    if item.object_id in moved:
                        renumber(item, moved[item.object_id])
                    self._write(db, item, taken)
            for item in cut.objects:
                self._return_files(cut, item)
            self._cuts.pop(token, None)
            shutil.rmtree(cut.folder, ignore_errors=True)
            if sealed:
                self.seal(back)
            return back, moved, [item.object_id for item in cut.objects if item.row is None]

    def put_back(self, token: str, project_id: str, object_id: int, frame: int, video_id: str | None) -> None:
        """The clicks on this frame were forgotten: a mask drawn or found there before them returns. (A tracked one does by itself.)"""
        with self._lock, self.store._lock:
            cut = self.about(token, project_id, video_id)
            for item in cut.objects:
                rows = {table: [row for row in item.rows[table] if row[0] == frame] for table in TABLES}
                if item.object_id != object_id or not rows['frames'] or not rows['keyframes']:
                    continue
                part = Saved(object_id, item.folder, frame, frame, item.row, rows, [p for p in item.prompts if p.get('frame_index') == frame], files={frame})
                with self.store._database(project_id, video_id) as db:
                    db.execute('BEGIN IMMEDIATE')
                    self._write(db, part, set())
                self._return_files(cut, part)
            self._cuts.pop(token, None)
            shutil.rmtree(cut.folder, ignore_errors=True)

    def deleted(self, token: str, object_ids: Iterable[int]) -> None:
        """The edit that cut() was for deleted these."""
        for item in self.objects(token):
            item.gone = item.object_id in set(object_ids)

    def renumbered(self, project_id: str, video_id: str | None, numbers: dict[int, int]) -> None:
        """The objects got other numbers. Those deleted earlier keep theirs until they come back."""
        with self._lock:
            for cut in self._cuts.values():
                if (cut.project_id, cut.video_id) == (project_id, video_id):
                    for item in cut.objects:
                        if not item.gone and item.object_id in numbers:
                            renumber(item, numbers[item.object_id])

    # ---- rows ----
    @staticmethod
    def _read(db, object_id: int, folder: Path, start: int, end: int) -> Saved:
        row = db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()
        prompts = [json.loads(data) for (data,) in db.execute('SELECT data FROM prompts ORDER BY id')]
        return Saved(object_id, folder, start, end, json.loads(row[0]) if row else None,
                     {table: [tuple(sys.intern(value) if isinstance(value, str) else value for value in row)  # the same in many cuts
                              for row in db.execute(f'SELECT {fields} FROM {table} WHERE object_id=? AND frame BETWEEN ? AND ? ORDER BY frame', (object_id, start, end))]
                      for table, fields in TABLES.items()},
                     [p for p in prompts if p.get('object_id') == object_id and start <= int(p.get('frame_index') or 0) <= end])

    def _write(self, db, item: Saved, taken: set[str]) -> None:
        object_id = item.object_id
        for table in TABLES:
            db.execute(f'DELETE FROM {table} WHERE object_id=? AND frame BETWEEN ? AND ?', (object_id, item.start, item.end))
        for prompt_id, data in db.execute('SELECT id,data FROM prompts').fetchall():
            prompt = json.loads(data)
            if prompt.get('object_id') == object_id and item.start <= int(prompt.get('frame_index') or 0) <= item.end:
                db.execute('DELETE FROM prompts WHERE id=?', (prompt_id,))
        if item.row is None:
            db.execute('DELETE FROM objects WHERE id=?', (object_id,))
            return
        if item.whole:
            folder, copy = self.store._folder(item.row), 1
            own = db.execute('SELECT 1 FROM objects WHERE id=?', (object_id,)).fetchone()
            free = folder
            while free in taken and not own:
                copy += 1
                free = f'object_{object_id}_{copy}'
            if free != folder:
                for table in ('frames', 'outside'):
                    item.rows[table] = [(frame, data.replace(f'/{folder}/', f'/{free}/'), *rest) for frame, data, *rest in item.rows[table]]
            taken.add(free)
            item.row['folder'] = free
            if own:  # showing or hiding it is no edit
                item.row['visible'] = json.loads(db.execute('SELECT data FROM objects WHERE id=?', (object_id,)).fetchone()[0]).get('visible', True)
            db.execute('INSERT OR REPLACE INTO objects VALUES (?,?)', (object_id, database.dump(item.row)))
        for table, fields in TABLES.items():
            names = fields.split(',')
            db.executemany(f"INSERT OR REPLACE INTO {table}(object_id,{fields}) VALUES (?{',?' * len(names)})", [(object_id, *row) for row in item.rows[table]])
        db.executemany('INSERT INTO prompts(data) VALUES (?)', [(database.dump(prompt),) for prompt in item.prompts])

    # ---- mask files ----
    def _masks(self, cut: Cut, item: Saved) -> list[tuple[Path, Path]]:
        """(where the labels expect it, where it is kept)"""
        root = self.store.project_dir(cut.project_id)
        paths = [json.loads(row[1]).get('mask_path') for table in ('frames', 'outside') for row in item.rows[table] if item.files is None or row[0] in item.files]
        return [(root / path, item.folder / Path(path).name) for path in paths if path]

    def _keep_files(self, cut: Cut, item: Saved) -> None:
        for source, kept in self._masks(cut, item):
            kept.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, kept)  # no copying; masks are never changed in place (save_mask_png)
            except FileNotFoundError:
                continue
            except OSError:
                shutil.copyfile(source, kept)

    def _return_files(self, cut: Cut, item: Saved) -> None:
        for target, kept in self._masks(cut, item):
            if kept.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(kept, target)


def _digest(item: Saved) -> str:
    prompts = [{key: value for key, value in prompt.items() if key != 'object_id'} for prompt in sorted(item.prompts, key=lambda prompt: int(prompt.get('frame_index') or 0))]
    row = item.row and {key: value for key, value in item.row.items() if value and key not in ('visible', 'category', 'color', 'object_id', 'track_id')}
    rows = {**item.rows, **{table: [(frame, {**json.loads(data), 'object_id': None, 'track_id': None}, *rest) for frame, data, *rest in item.rows[table]] for table in ('frames', 'outside')}}
    return hashlib.sha1(json.dumps([row, rows, prompts], sort_keys=True, default=str).encode()).hexdigest()


def renumber(item: Saved, number: int) -> None:
    old, item.object_id = item.object_id, number
    item.prompts = [{**prompt, 'object_id': number} for prompt in item.prompts]
    for table in ('frames', 'outside'):
        item.rows[table] = [(frame, database.dump({**json.loads(data), 'object_id': number, 'track_id': number}), *rest) for frame, data, *rest in item.rows[table]]
    if item.row is not None:
        folder = AnnotationStore._folder(item.row)
        item.row = {**item.row, 'object_id': number, 'track_id': number, 'folder': folder}
        if tuple(item.row.get('color') or ()) == color_for_object(old):
            item.row['color'] = color_for_object(number)
        if item.row.get('category') == f'object {old}':
            item.row['category'] = f'object {number}'
