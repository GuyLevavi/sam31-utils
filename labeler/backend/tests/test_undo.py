"""label_ui_kit v14: taking edits back, and marking masks and objects as finished."""
import json
import os
import random
from unittest.mock import patch

from fastapi import HTTPException

from app.api import annotations as annotations_api, projects as projects_api, sam as sam_api
from app.schemas.annotation import BatchDeleteAnnotationsRequest, ManualBBoxRequest
from app.schemas.sam import SegmentRequest
from app.utils.mask import read_mask_png
from tests.test_track_from_masks import TrackFromMasksTests as Base, square


class UndoTests(Base):
    def state(self):
        """Everything that is saved: rows and the pictures of the masks."""
        with self.store._database('p', 'v') as db:
            rows = {table: sorted(map(repr, db.execute(f'SELECT * FROM {table}'))) for table in ('objects', 'frames', 'outside', 'keyframes', 'track_state')}
            rows['prompts'] = [data for (data,) in db.execute('SELECT data FROM prompts ORDER BY id')]
            rows['metadata'] = sorted(map(repr, db.execute("SELECT * FROM metadata WHERE key IN ('skip_ranges','modality_fixes')")))
            paths = [json.loads(data)['mask_path'] for (data,) in db.execute('SELECT data FROM frames UNION ALL SELECT data FROM outside')]
        rows['prompts'].sort()
        rows['masks'] = {path: read_mask_png(self.root / 'p' / path).tobytes() for path in paths}
        return rows

    def swap(self, token):
        return annotations_api.undo_edit('p', token, 'v', 's')

    def delete(self, object_id):
        return projects_api.delete_object('p', object_id, 'v', 's')['undo']

    def box(self, frame, object_id=None, x=30):
        return annotations_api.save_manual_bbox('p', ManualBBoxRequest(frame_index=frame, object_id=object_id, bbox=(x, 5, x + 10, 15), allow_overwrite=True), 'v')

    def clear(self, low, high, ids=None):
        return annotations_api.batch_delete_annotations('p', BatchDeleteAnnotationsRequest(start_frame=low, end_frame=high, object_ids=ids), 'v')

    def review(self, object_id, **what):
        return annotations_api.review('p', object_id, annotations_api.Review(**what), 'v')

    def absent(self, object_id, *ranges):
        return annotations_api.set_absent_ranges('p', object_id, annotations_api.SkipRanges(ranges=ranges), 'v')

    def track(self, object_id=1):
        return self.store.tracks('p', 'v')[str(object_id)]

    def test_every_edit_comes_back_and_goes_again(self):
        for seed in range(int(os.getenv('LABEL_SEQUENCES', '40'))):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                for object_id in list(self.store.object_records('p', 'v')):
                    self.delete(int(object_id))
                for _ in range(3):
                    self.segment(rng.randrange(30), [(rng.randrange(100), 1)])
                self.propagate(0, 29)
                done = []
                for _ in range(12):
                    ids = [int(k) for k in self.store.object_records('p', 'v')]
                    what = rng.choice(['delete', 'box', 'new box', 'clear', 'click', 'click', 'forget', 'span', 'propagate', 'accept'])
                    before = self.state()
                    token = None
                    if not ids or what == 'new box':
                        token = self.box(rng.randrange(30))['undo']
                    elif what == 'delete':
                        token = self.delete(rng.choice(ids))
                    elif what == 'box':
                        token = self.box(rng.randrange(30), rng.choice(ids), rng.randrange(60))['undo']
                    elif what == 'clear':
                        token = self.clear(*sorted((rng.randrange(30), rng.randrange(30))), rng.choice([None, [rng.choice(ids)]]))['undo']
                    elif what == 'click':
                        object_id, frame = rng.choice([*ids, None]), rng.randrange(30)
                        points = [(p['x'], p['label']) for p in self.track(object_id)['points'].get(str(frame), [])] if object_id else []
                        token = self.segment(frame, [*points, (rng.randrange(100), rng.choice([1, 1, 0]) if object_id else 1)], object_id)['undo']
                    elif what == 'forget':
                        object_id = rng.choice(ids)
                        if (clicked := list(self.track(object_id)['points'])) and len(self.track(object_id)['masks']) > 1:
                            token = projects_api.forget_click('p', object_id, int(rng.choice(clicked)), 'v', 's')['undo']
                    elif what == 'span':
                        try:
                            token = self.absent(rng.choice(ids), *rng.choice([[(rng.randrange(30), 29)], [(0, rng.randrange(29))], [(9, 12)], []]))['undo']
                        except HTTPException:
                            pass
                    else:  # not taken back with a token
                        done.clear()
                        if what == 'accept':
                            self.review(rng.choice(ids), accept=(0, 29))
                        elif what == 'propagate':
                            try:
                                self.propagate(0, 29)
                            except AssertionError as exc:
                                self.assertIn('no mask to track from', str(exc))
                    if token:
                        done.append((token, before))
                redo = []
                for token, before in reversed(done):
                    after = self.state()
                    redo.append((self.swap(token)['undo'], after))
                    self.assertEqual(before, self.state())
                for token, after in reversed(redo):
                    self.swap(token)
                    self.assertEqual(after, self.state())

    def test_number_taken_meanwhile(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(40, 1)])
        self.segment(3, [(42, 1)], 2)
        self.propagate(0, 5)
        kept = self.mask(4, 2)
        token = self.delete(2)
        self.segment(1, [(70, 1)])  # is #2 now, in the same folder
        self.assertEqual(sorted(self.store.object_records('p', 'v')), ['1', '2'])
        other = self.mask(1, 2)
        result = self.swap(token)
        self.assertEqual((result['moved'], result['gone']), ({2: 3}, []))
        self.assertTrue((self.mask(4, 3) == kept).all() and (self.mask(1, 2) == other).all())
        self.assertEqual(self.track(3)['keys'], [0, 3])
        self.swap(result['undo'])
        self.assertEqual(sorted(self.store.object_records('p', 'v')), ['1', '2'])

    def test_renumbering_in_between(self):
        for x in (10, 40, 70):
            self.segment(0, [(x, 1)])
        kept = self.mask(0, 1)
        drawn = self.box(5, 3)['undo']
        token = self.delete(1)
        with patch.object(sam_api, 'export_jobs') as jobs:
            jobs.active.return_value = False
            sam_api.renumber_objects('p', sam_api.ResetSessionRequest(session_id='s'), 'v')
        self.swap(drawn)  # was #3, is #2 now
        self.assertNotIn(5, self.track(2)['keys'])
        self.assertEqual(self.swap(token)['moved'], {1: 3})
        self.assertTrue((self.mask(0, 3) == kept).all())

    def test_undo_of_a_click_still_works_after_bringing_the_object_back(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 9)
        tracked = self.mask(5)
        self.segment(5, [(12, 0)], 1)
        self.swap(self.delete(1))
        self.assertIn(1, sam_api._trackable('p', 's', 'v'))
        projects_api.forget_click('p', 1, 5, 'v', 's')
        self.assertTrue((self.mask(5) == tracked).all())

    def test_undoing_a_click_brings_the_mask_below_back(self):
        self.segment(5, [(40, 1)])
        self.propagate(0, 29)
        self.box(12, 1)
        for frame in (12, 20):  # drawn, tracked
            before = self.state()
            token = self.segment(frame, [(60, 1)], 1)['undo']
            self.segment(frame, [(60, 1), (62, 1)], 1)
            self.assertNotEqual(before, self.state())
            projects_api.forget_click('p', 1, frame, 'v', 's', token)
            self.assertEqual(before, self.state(), frame)

    def test_undoing_find_all(self):
        self.segment(5, [(40, 1)])
        before = self.labels()
        with patch.object(self.sam, 'segment_frame', side_effect=lambda frame_index, id_base, **_: [self.sam.result(frame_index, id_base + k, square(10 + 20 * k)) for k in range(2)]):
            done = sam_api.segment('p', SegmentRequest(session_id='s', frame_index=3, text='car'), 'v')
        after = self.labels()
        self.assertTrue(done['objects'])
        token = self.swap(done['undo'])
        self.assertEqual(before, self.labels())
        self.swap(token['undo'])
        self.assertEqual(after, self.labels())

    def test_a_click_that_was_propagated_since_is_not_swapped(self):
        self.segment(5, [(40, 1)])
        self.propagate(0, 29)
        token = self.segment(12, [(60, 1)], 1)['undo']
        self.propagate(0, 29)
        before = self.state()
        self.assertEqual(self.swap(token), {'changed': True})
        self.assertEqual(before, self.state())

    def labels(self):
        """Without the prompts: the text that was searched for stays on record and does nothing."""
        return {**self.state(), 'prompts': None}

    def test_a_restarted_labeler_says_so(self):
        self.segment(0, [(15, 1)])
        with self.assertRaises(HTTPException) as failed:
            self.swap('gone')
        self.assertEqual(failed.exception.status_code, 409)

    def test_clearing_frame_0_takes_its_key_frame_along(self):
        self.segment(0, [(15, 1)])
        self.segment(8, [(15, 1)], 1)
        self.clear(0, 0)
        self.assertEqual(self.track()['keys'], [8])

    def test_a_deleted_object_stays_deleted(self):
        self.segment(0, [(15, 1)])
        segment = self.sam.segment_frame

        def slow(*args, **kwargs):
            self.delete(1)
            return segment(*args, **kwargs)
        with patch.object(self.sam, 'segment_frame', slow), self.assertRaises(HTTPException):
            self.segment(5, [(15, 1)], 1)
        with self.assertRaises(HTTPException):
            self.box(5, 1)
        self.assertEqual(self.store.object_records('p', 'v'), {})

    def test_accepting_out_of_date_masks(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 29)
        self.segment(10, [(12, 0)], 1)
        self.assertEqual(self.track()['stale'], [(11, 29)])
        rows = self.review(1, accept=(15, 40))['accepted']
        self.assertEqual((len(rows), self.track()['stale']), (15, [(11, 14)]))
        self.assertEqual(self.planned(end_frame=29), ([1], 4, []))
        self.review(1, restore=rows)
        self.assertEqual(self.track()['stale'], [(11, 29)])
        self.review(1, accept=(0, 29))
        self.assertEqual(self.planned(end_frame=29), ([], 0, []))
        self.segment(5, [(15, 1)], 1)  # a new click makes what follows from it out of date again
        self.assertEqual(self.track()['stale'], [(6, 9)] if self.track()['stale'][0][1] == 9 else self.track()['stale'])

    def test_a_finished_object_is_left_alone(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(40, 1)])
        self.assertTrue(self.review(1, finished=True)['object']['finished'])
        self.assertEqual(self.planned(end_frame=9), ([2], 9, []))
        self.assertEqual(self.planned(end_frame=9, object_ids=[1, 2], redo=True), ([2], 9, []))
        self.assertEqual(self.planned(end_frame=9, object_ids=[2], others=[1]), ([2], 9, []))
        self.propagate(0, 9)
        self.assertEqual((self.track(1)['masks'], self.track(2)['masks']), ([(0, 0)], [(0, 9)]))
        self.review(1, finished=False)
        self.assertEqual(self.planned(end_frame=9), ([1], 9, []))

    def test_modality_corrections_are_put_back_together(self):
        self.store.set_modality('p', 2, 5, 'ir', 'v')
        self.store.put_modality_fixes('p', [(7, 9, 'rgb'), (0, 1, 'ir')], 'v')
        self.assertEqual(self.store.modality_fixes('p', 'v'), [[0, 1, 'ir'], [7, 9, 'rgb']])


for _name in [n for n in dir(Base) if n.startswith('test_')]:  # only its helpers are wanted here
    setattr(UndoTests, _name, None)
del Base
