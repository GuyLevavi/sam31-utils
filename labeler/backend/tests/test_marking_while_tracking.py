"""label_ui_kit v12: clicks, undo, start/end, drawing and deleting while a propagation runs."""
import os
import random
import threading
import time
from concurrent.futures import Future
from threading import RLock

import numpy as np
from fastapi import HTTPException

from app.api import annotations as annotations_api, projects as projects_api, sam as sam_api
from app.schemas.annotation import ManualPolygonRequest
from app.services.guest_calls import GuestCalls
from app.utils.mask import read_mask_png
from tests.test_track_from_masks import FakeSam, TrackFromMasksTests as Base

SEQUENCES = int(os.getenv('MARK_SEQUENCES', '12'))
FIRST = int(os.getenv('MARK_SEQUENCES_FROM', '0'))


class LiveSam(FakeSam):
    """Holds one lock like the real service. `during` is called on each frame, before the frame is saved."""

    def __init__(self):
        super().__init__()
        self.lock = RLock()
        self.guests = GuestCalls(self.lock)
        self.during = lambda frame: None
        self.pace = 0

    def marks_while_tracking(self): return True

    def segment_frame(self, frame_index, object_id, points, prior=None, **_):
        return self.guests.call(lambda: super(LiveSam, self).segment_frame(frame_index, object_id, points, prior))

    def track_from_masks(self, project_id, session_id, groups, start, end, on_frame, should_cancel):
        assert self.lock.acquire(timeout=10)
        try:
            with self.guests:
                self.passes.append(([(frame, sorted(masks)) for frame, masks in groups], start, end))
                masks = {o: read_mask_png(path) for _, seeds in groups for o, path in seeds.items()}
                step = 1 if end >= start else -1
                for frame in range(start, end + step, step):
                    self.during(frame)
                    time.sleep(self.pace)
                    self.guests.serve()
                    if should_cancel():
                        return
                    on_frame({'frame_index': frame, 'objects': [self.result(frame, o, mask) for o, mask in masks.items()]})
        finally:
            self.lock.release()


class MarkingTests(Base):
    def new_session(self):
        super().new_session()
        self.sam = LiveSam()
        for api in (sam_api, projects_api):
            api.sam_service = self.sam  # already patched; put back by the patch
        self.errors = []

    def at(self, frame, *actions, wait=False):
        """Do these on another thread once tracking reaches the frame, as a browser would."""
        left = list(actions)

        def during(now):
            if now == frame and left:
                action = left.pop(0)

                def run():
                    try:
                        action()
                    except Exception as exc:
                        self.errors.append(exc)
                thread = threading.Thread(target=run)
                thread.start()
                if wait:
                    thread.join(5)
                else:
                    time.sleep(0.05)  # let it get in line
        self.sam.during = during

    def tearDown(self):
        self.assertEqual(self.errors, [])
        super().tearDown()

    def left(self, frame, object_id=1):
        return int(np.nonzero(self.mask(frame, object_id).any(0))[0][0])

    def tracked(self, object_id):
        track = self.store.tracks('p', 'v')[str(object_id)]
        return track['masks'], track['stale']

    def draw(self, frame, object_id=None):
        return annotations_api.save_manual_polygon('p', ManualPolygonRequest(frame_index=frame, object_id=object_id,
                                                                             polygons=[[(80, 20), (95, 20), (95, 40), (80, 40)]], allow_overwrite=True), 'v')

    def test_a_new_object_joins(self):
        self.segment(0, [(15, 1)])
        self.at(30, lambda: self.segment(20, [(15, 1)] * 3))
        self.propagate(0, 99, 'forward')
        self.assertEqual((self.tracked(1), self.tracked(2)), (([(0, 99)], []), ([(20, 99)], [])))
        self.assertEqual([(p[0], p[1], p[2]) for p in self.sam.passes], [([(0, [1])], 1, 99), ([(20, [2])], 21, 99)])

    def test_correcting_behind_what_is_tracked_now(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(15, 1)] * 2)
        self.at(50, lambda: self.segment(20, [(15, 1)] * 5, 1))
        self.propagate(0, 99, 'forward')
        self.assertEqual([self.left(f) for f in (19, 20, 21, 49, 50, 51, 99)], [11, 16, 16, 16, 16, 16, 16])
        self.assertEqual({self.left(f, 2) for f in range(100)}, {12})
        self.assertEqual((self.tracked(1), self.tracked(2)), (([(0, 99)], []),) * 2)
        self.assertEqual([p[1:] for p in self.sam.passes], [(1, 99), (21, 99)])  # the other object was not done twice

    def test_correcting_ahead_of_what_is_tracked_now(self):
        self.segment(0, [(15, 1)])
        self.at(20, lambda: self.segment(60, [(15, 1)] * 5, 1))
        self.propagate(0, 99, 'forward')
        self.assertEqual([self.left(f) for f in (19, 20, 59, 60, 61, 99)], [11, 11, 11, 15, 15, 15])
        self.assertEqual(self.tracked(1), ([(0, 99)], []))

    def test_a_click_as_the_run_ends_is_still_tracked(self):
        self.segment(0, [(15, 1)])
        self.at(99, lambda: self.segment(40, [(15, 1)] * 5, 1))
        self.propagate(0, 99, 'forward')
        self.assertEqual((self.left(99), self.tracked(1)), (16, ([(0, 99)], [])))

    def test_undo_during_the_run(self):
        self.segment(0, [(15, 1)])
        self.segment(30, [(15, 1)] * 5, 1)
        self.at(60, lambda: projects_api.forget_click('p', 1, 30, 'v', 's'), wait=True)
        self.propagate(0, 99, 'forward')
        self.assertEqual({self.left(f) for f in range(100)}, {11})
        self.assertEqual(self.tracked(1), ([(0, 99)], []))

    def test_end_frame_during_the_run(self):
        self.segment(0, [(15, 1)])
        self.at(60, lambda: self.absent((41, 99)), wait=True)
        self.propagate(0, 99, 'forward')
        self.assertEqual((self.frames('masks'), self.frames('absent')), ([(0, 40)], [[41, 99]]))

    def test_deleting_and_using_the_number_again(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(15, 1)] * 2)

        def replace():
            projects_api.delete_object('p', 2, 'v', 's')
            self.segment(50, [(15, 1)] * 9)
        self.at(30, replace)
        self.propagate(0, 99, 'forward')
        self.assertEqual((self.tracked(1), self.tracked(2)), (([(0, 99)], []), ([(50, 99)], [])))
        self.assertEqual({self.left(f, 2) for f in range(50, 100)}, {19})

    def test_unlinking_and_drawing(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(15, 1)] * 2)

        def act():
            projects_api.remove_object_from_session('p', 2, 's', 'v')
            self.draw(70, 1)
            self.draw(80)
        self.at(30, act, wait=True)
        self.propagate(0, 99, 'forward')
        self.assertEqual(self.tracked(2), ([(0, 29)], []))
        self.assertEqual((self.left(70), self.left(69), self.tracked(1)), (80, 11, ([(0, 99)], [])))
        self.assertEqual(self.tracked(3), ([(80, 99)], []))

    def test_redo_goes_on_after_a_correction(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 99)
        self.sam.passes.clear()
        self.at(50, lambda: self.segment(20, [(15, 1)] * 5, 1))
        self.propagate(0, 99, 'forward', redo=True)
        self.assertEqual([p[1:] for p in self.sam.passes], [(1, 99), (21, 99)])
        self.sam.passes.clear()
        self.at(50, lambda: self.segment(70, [(15, 1)] * 2, 1))
        self.propagate(0, 99, 'forward', redo=True)
        self.assertEqual(self.tracked(1), ([(0, 99)], []))
        # 50 to 69 were not done again when it was touched, so they still are
        self.assertEqual([p[1:] for p in self.sam.passes], [(1, 19), (21, 99), (50, 69), (71, 99)])

    def test_text_search_waits(self):
        from app.schemas.sam import SegmentRequest
        self.segment(0, [(15, 1)])

        def search():
            with self.assertRaises(HTTPException) as caught:
                sam_api.segment('p', SegmentRequest(session_id='s', frame_index=0, text='car', points=[]), 'v')
            self.assertEqual(caught.exception.status_code, 409)
        self.at(30, search, wait=True)
        self.propagate(0, 99, 'forward')

    def test_anything_in_any_order_leaves_consistent_labels(self):
        """Tracking repeats the mask it starts from, so every tracked mask must equal that of the last frame set by hand
        before it (or the first one, for frames before that), whatever happened while it ran."""
        for seed in range(FIRST, FIRST + SEQUENCES):
            with self.subTest(seed=seed):
                self.new_session()
                for object_id in list(self.store.object_records('p', 'v')):
                    self.store.delete_object('p', int(object_id), 'v')
                rng = random.Random(seed)
                for _ in range(4):
                    self.segment(rng.randrange(100), [(15, 1)] * rng.randint(1, 6))
                self.sam.pace = 0.001
                running = Future()

                def user():
                    clicked, tokens, gone = [], [], []
                    try:
                        for _ in range(14):
                            time.sleep(rng.random() * 0.03)
                            ids = [int(k) for k in self.store.object_records('p', 'v')]
                            object_id, frame = rng.choice(ids), rng.randrange(100)
                            what = rng.choice(['click', 'click', 'click', 'new', 'undo', 'token', 'finish', 'span', 'delete', 'restore'])
                            if what == 'click':
                                answer = self.segment(frame, [(rng.randint(0, 99), 1)] * rng.randint(1, 6), object_id)
                                tokens.append(answer['undo'])
                                clicked.append((object_id, frame))
                            elif what == 'new':
                                self.segment(frame, [(rng.randint(0, 99), 1)] * rng.randint(1, 6))
                            elif what == 'undo' and clicked:
                                object_id, frame = clicked.pop(rng.randrange(len(clicked)))  # not only the last one
                                keys = self.store.tracks('p', 'v').get(str(object_id), {}).get('keys', [])
                                if frame in keys and len(keys) > 1:
                                    projects_api.forget_click('p', object_id, frame, 'v', 's')
                            elif what == 'finish':
                                annotations_api.review('p', object_id, annotations_api.Review(finished=True), 'v')
                                time.sleep(rng.random() * 0.02)
                                annotations_api.review('p', object_id, annotations_api.Review(finished=False), 'v')
                            elif what in ('token', 'restore') and (tokens if what == 'token' else gone):
                                try:
                                    annotations_api.undo_edit('p', (tokens if what == 'token' else gone).pop(), 'v', 's')
                                except HTTPException as exc:
                                    self.assertEqual(exc.status_code, 409)  # the object was deleted since
                            elif what == 'span':
                                low = rng.randrange(100)
                                try:
                                    annotations_api.set_absent_ranges('p', object_id, annotations_api.SkipRanges(ranges=[(low, 99)]), 'v')
                                except HTTPException:
                                    pass  # would leave no mask
                            elif what == 'delete' and len(ids) > 2:
                                gone.append(projects_api.delete_object('p', object_id, 'v', 's')['undo'])
                                clicked = [item for item in clicked if item[0] != object_id]
                        running.set_result(None)
                    except BaseException as exc:
                        running.set_exception(exc)
                thread = threading.Thread(target=user)
                thread.start()
                self.propagate(0, 99, 'bidirectional')
                thread.join(30)
                running.result(0)
                self.propagate(0, 99, 'bidirectional')  # for what was marked after the run had ended
                for key, track in self.store.tracks('p', 'v').items():
                    self.assertEqual(track['stale'], [], key)
                    absent = {f for a, b in track['absent'] for f in range(a, b + 1)}
                    masks = {f for a, b in track['masks'] for f in range(a, b + 1)}
                    self.assertEqual(masks, set(range(100)) - absent, key)
                    keys = track['keys']
                    for frame in sorted(masks) if keys else []:
                        source = max((k for k in keys if k <= frame), default=keys[0])
                        self.assertEqual(self.left(frame, int(key)), self.left(source, int(key)), (key, frame, source, keys, track['absent']))


for _name in [n for n in dir(Base) if n.startswith('test_')]:  # only its helpers are wanted here
    setattr(MarkingTests, _name, None)
del Base
