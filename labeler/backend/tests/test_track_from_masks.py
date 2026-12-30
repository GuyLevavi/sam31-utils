"""label_ui_kit v10: clicks and propagation that work from the saved masks."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from app.api import annotations as annotations_api, projects as projects_api, sam as sam_api
from app.schemas.annotation import ManualPolygonRequest
from app.schemas.sam import PropagateRequest, SegmentRequest
from app.services.annotation_store import AnnotationStore
from app.services.undo import UndoStore
from app.services.performance import PerformanceMonitor
from app.services.sam_tracker import _inner_point, _without_specks
from app.utils.mask import read_mask_png
from tests.test_yolo_labeling import HEIGHT, WIDTH, ProjectCase


def square(x):
    mask = np.zeros((HEIGHT, WIDTH), bool)
    mask[20:40, x:x + 20] = True
    return mask


class FakeSam:
    """Clicks shift the mask they correct by 1 px per click; tracking repeats the seed masks."""

    def __init__(self):
        self.priors, self.passes = [], []

    def check_video_session(self, *args): pass
    def tracks_from_masks(self): return True
    def backend_name(self): return 'fake'

    def result(self, frame, object_id, mask):
        return {'object_id': object_id, 'track_id': object_id, 'frame_index': frame, 'mask': mask, 'bbox': [0, 0, 1, 1], 'area': int(mask.sum()), 'score': 1.0, 'source': 'fake'}

    def segment_frame(self, frame_index, object_id, points, prior=None, **_):
        self.priors.append(prior)
        return [self.result(frame_index, object_id, np.roll(square(10) if prior is None else prior, len(points), axis=1))]

    def track_from_masks(self, project_id, session_id, groups, start, end, on_frame, should_cancel):
        self.passes.append(([(frame, sorted(masks)) for frame, masks in groups], start, end))
        masks = {o: read_mask_png(path) for _, seeds in groups for o, path in seeds.items()}
        for frame in range(start, end + (1 if end >= start else -1), 1 if end >= start else -1):
            on_frame({'frame_index': frame, 'objects': [self.result(frame, o, mask) for o, mask in masks.items()]})


class TrackFromMasksTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.clip('v')
        self.new_session()
        self.addCleanup(sam_api._unlinked.clear)
        self.addCleanup(sam_api._corrections.clear)

    def new_session(self):
        """What a restarted server knows: only the files."""
        for memory in (sam_api._unlinked, sam_api._corrections, sam_api._prompted):
            memory.clear()
        self.sam, self.store = FakeSam(), AnnotationStore(self.root)
        videos = SimpleNamespace(active_video_id=lambda p, v: v, video_path=lambda p, v: self.root / 'p/videos' / v, video_info=lambda p, v: self.project['videos'][0])
        self.undo = UndoStore(self.store)
        for api in (sam_api, projects_api, annotations_api):
            patcher = patch.object(api, 'undo_store', self.undo)
            patcher.start()
            self.addCleanup(patcher.stop)
        for api in (sam_api, projects_api):
            patcher = patch.multiple(api, sam_service=self.sam, annotation_store=self.store, video_service=videos, settings=SimpleNamespace(projects_dir=self.root))
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(sam_api, 'performance', PerformanceMonitor(self.root / 'performance.csv'))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.multiple(annotations_api, annotation_store=self.store, video_service=videos, settings=SimpleNamespace(projects_dir=self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def segment(self, frame, points, object_id=None):
        points = [{'x': x, 'y': 25, 'label': label} for x, label in points]
        return sam_api.segment('p', SegmentRequest(session_id='s', frame_index=frame, object_id=object_id, points=points), 'v')

    def propagate(self, start, end, direction='bidirectional', **extra):
        before = len(self.sam.passes)
        response = sam_api.propagate('p', PropagateRequest(session_id='s', start_frame=start, end_frame=end, direction=direction, **extra),
                                     SimpleNamespace(is_disconnected=self.connected), 'v')
        import asyncio

        async def read():
            return [line async for line in response.body_iterator]
        self.events = asyncio.run(read())
        self.assertIn('"done"', self.events[-1])
        return self.sam.passes[before:]

    @staticmethod
    async def connected(): return False

    def mask(self, frame, object_id=1):
        return read_mask_png(self.root / 'p' / self.store.frame_annotations('p', frame, 'v')['objects'][str(object_id)]['mask_path'])

    def test_more_than_16_objects_share_one_pass(self):
        for x in range(20):
            self.segment(0, [(x, 1)])
        self.assertEqual(self.propagate(0, 9), [([(0, list(range(1, 21)))], 1, 9)])

    def test_correcting_a_tracked_frame_starts_from_its_mask(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 9)
        tracked = self.mask(5)
        self.segment(5, [(12, 0)], 1)
        np.testing.assert_array_equal(self.sam.priors[-1], tracked)
        self.segment(5, [(12, 0), (13, 0)], 1)  # more clicks still apply to the tracked mask, not to the first result
        np.testing.assert_array_equal(self.sam.priors[-1], tracked)
        self.assertEqual(self.propagate(0, 9), [([(5, [1])], 6, 9)])
        self.assertTrue(projects_api.forget_click('p', 1, 5, 'v', 's')['tracked'])
        np.testing.assert_array_equal(self.mask(5), tracked)
        self.assertEqual(self.store.tracks('p', 'v')['1']['keys'], [0])

    def test_a_new_session_continues_where_the_last_one_stopped(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(16, 1)])
        self.propagate(0, 20)
        self.new_session()
        self.assertEqual(sam_api._trackable('p', 's', 'v'), {1: [0], 2: [0]})
        self.assertEqual(self.propagate(0, 30, 'forward'), [([(14, [1, 2])], 21, 30)])
        self.segment(25, [(12, 0)], 1)  # a cut needs no fresh positive click first
        self.assertIsNotNone(self.sam.priors[-1])

    def planned(self, **extra):
        plan = sam_api.propagation_plan('p', PropagateRequest(**{'session_id': 's', 'start_frame': 0, 'end_frame': 99, 'direction': 'forward', **extra}), 'v')
        return plan['object_ids'], plan['total'], plan['untracked']

    def test_the_plan_counts_only_objects_with_work(self):
        self.segment(0, [(15, 1)])
        self.segment(50, [(15, 1)])
        self.assertEqual(self.planned()[0], [1, 2])
        self.propagate(0, 99, 'forward')
        self.assertEqual(self.planned(), ([], 0, []))  # a finished run leaves nothing
        self.assertEqual(self.planned(redo=True)[0], [1, 2])
        self.assertEqual(self.planned(redo=True, end_frame=40)[0], [1])
        self.assertEqual(self.planned(direction='bidirectional')[0], [2])  # the frames before its click
        self.segment(30, [(15, 1)], 1)
        self.assertEqual(self.planned()[:2], ([1], 69))
        self.assertEqual(self.planned(object_ids=[2], others=[1, 2]), ([], 0, [1]))
        self.assertEqual(self.planned(object_ids=[1], others=[2]), ([1], 69, []))
        self.assertEqual([p[0] for p in self.propagate(0, 99, 'forward')], [[(30, [1])]])

    def test_a_mask_drawn_during_the_run_is_kept(self):
        self.segment(0, [(15, 1)])
        advance = self.sam.result

        def draw(frame, object_id, mask):
            if frame == 5:
                annotations_api.save_manual_polygon('p', ManualPolygonRequest(frame_index=5, object_id=1, polygons=[[(60, 20), (80, 20), (80, 40), (60, 40)]], allow_overwrite=True), 'v')
            return advance(frame, object_id, mask)
        with patch.object(self.sam, 'result', draw):
            self.propagate(0, 9)
        self.assertGreater(int(np.nonzero(self.mask(5).any(0))[0][0]), 50)
        self.assertLess(int(np.nonzero(self.mask(6).any(0))[0][0]), 50)

    def test_an_outdated_mask_comes_back_outdated(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 9)
        self.segment(3, [(15, 1)], 1)
        self.segment(6, [(15, 1)], 1)
        projects_api.forget_click('p', 1, 6, 'v', 's')
        self.assertEqual(self.frames('stale'), [(4, 9)])

    def test_masks_follow_the_clicks_that_are_left(self):
        """Tracking repeats the mask it starts from, so after another Propagate every mask equals the one on the last clicked frame before it."""
        for name, steps in {
            'first click corrected, a later one exists': [(0, 1), (6, 2), 'run', (0, 4)],
            'click before the first one, taken back': [(9, 1), (4, 3), 'run', -4],
            'frame corrected twice, then taken back': [(0, 1), (6, 2), 'run', (6, 4), -6],
            'mask that comes back followed older clicks': [(0, 1), 'run', (6, 2), (0, 4), -6],
        }.items():
            with self.subTest(name):
                self.new_session()
                if self.store.object_records('p', 'v'):
                    self.store.delete_object('p', 1, 'v')
                for step in steps:
                    if step == 'run':
                        self.propagate(0, 14)
                    elif isinstance(step, int):
                        projects_api.forget_click('p', 1, -step, 'v', 's')
                    else:
                        self.segment(step[0], [(15, 1)] * step[1], 1 if self.store.object_records('p', 'v') else None)
                self.propagate(0, 14)
                keys = self.store.tracks('p', 'v')['1']['keys']
                for frame in range(15):
                    source = max((k for k in keys if k <= frame), default=keys[0])
                    np.testing.assert_array_equal(self.mask(frame), self.mask(source), f'{frame} from {source}')

    def test_unlinked_objects_stay_out_until_clicked(self):
        self.segment(0, [(15, 1)])
        self.segment(0, [(16, 1)])
        sam_api.forget_prompts('s', 1)
        self.assertEqual(self.propagate(0, 3), [([(0, [2])], 1, 3)])
        self.segment(0, [(15, 1)], 1)
        self.assertEqual(self.propagate(0, 3), [([(0, [1])], 1, 3)])

    def test_out_of_date_masks_are_no_start(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 9)
        self.segment(0, [(15, 1), (12, 0)], 1)
        self.assertEqual(self.propagate(5, 9), [([(0, [1])], 5, 9)])

    def test_masks_without_a_click_can_be_continued(self):
        self.store.ensure_object('p', 7, 'car', 3, 'v')
        for frame in (3, 4):
            self.store.save_frame_object('p', frame, self.annotation('v', 7, frame), False, 'v')
        self.assertEqual(self.propagate(0, 9), [([(3, [7])], 5, 9), ([(9, [7])], 2, 0)])  # backwards it gets the frames just tracked as lead-in

    def frames(self, name):
        return self.store.tracks('p', 'v')['1'][name]

    def absent(self, *ranges):
        return annotations_api.set_absent_ranges('p', 1, annotations_api.SkipRanges(ranges=list(ranges)), 'v')['absent']

    def test_nothing_is_tracked_outside_start_and_end(self):
        self.segment(20, [(15, 1)])
        self.assertEqual(self.absent((0, 9), (41, 500)), [[0, 9], [41, 99]])
        self.assertEqual(self.propagate(0, 99), [([(20, [1])], 21, 40), ([(20, [1])], 19, 10)])
        self.assertEqual(self.frames('masks'), [(10, 40)])
        self.assertEqual(self.propagate(0, 99, redo=True)[-1][1:], (19, 10))
        self.assertEqual(self.frames('masks'), [(10, 40)])

    def test_masks_past_the_end_go_and_come_back_with_it(self):
        self.segment(0, [(15, 1)])
        self.segment(60, [(15, 1)], 1)
        self.propagate(0, 99)
        self.absent((41, 99))
        self.assertEqual((self.frames('masks'), self.frames('keys'), self.frames('points')), ([(0, 40)], [0], {'0': [{'x': 15.0, 'y': 25.0, 'label': 1}]}))
        self.assertEqual(self.store.frame_annotations('p', 50, 'v')['objects'], {})
        self.segment(20, [(12, 0)], 1)  # also makes 41 to 59 out of date, though they are put aside
        self.propagate(0, 99)
        self.absent()
        self.assertEqual((self.frames('masks'), self.frames('keys'), self.frames('stale')), ([(0, 99)], [0, 20, 60], [(41, 59)]))

    def test_a_removed_mask_stays_removed(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 9)
        self.absent((5, 5))
        self.assertEqual(self.propagate(0, 9), [])
        self.assertEqual(self.frames('masks'), [(0, 4), (6, 9)])

    def test_a_click_past_the_end_brings_the_object_back(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 99)
        self.absent((41, 99))
        self.segment(70, [(15, 1)], 1)
        self.assertIsNone(self.sam.priors[-1])
        self.assertEqual((self.frames('absent'), self.frames('stale')), ([[41, 69]], [(71, 99)]))
        projects_api.forget_click('p', 1, 70, 'v', 's')
        self.assertEqual((self.frames('absent'), self.frames('masks'), self.frames('stale')), ([[41, 99]], [(0, 40)], []))
        self.segment(70, [(15, 1)], 1)
        self.assertEqual(self.propagate(0, 99), [([(70, [1])], 71, 99)])

    def test_an_object_keeps_a_mask_and_leaves_nothing_behind(self):
        self.segment(0, [(15, 1)])
        self.propagate(0, 9)
        with self.assertRaises(HTTPException):
            self.absent((0, 99))
        self.absent((5, 99))
        self.assertTrue((self.root / 'p/videos/v/masks/object_1/000007.png').exists())
        self.store.delete_object('p', 1, 'v')
        self.assertFalse(list((self.root / 'p/videos/v/masks').rglob('*.png')))
        self.segment(0, [(15, 1)])  # gets number 1 again
        self.assertEqual((self.frames('masks'), self.frames('absent')), ([(0, 0)], []))


class MaskTests(ProjectCase):
    def test_specks_go_and_real_parts_stay(self):
        mask = square(10)
        mask[25:35, 50:60] = True
        clean = mask.copy()
        mask[70, 100] = True
        np.testing.assert_array_equal(_without_specks(mask), clean)
        np.testing.assert_array_equal(_without_specks(square(10)), square(10))
        self.assertFalse(_without_specks(np.zeros((9, 9), bool)).any())

    def test_inner_point_avoids_the_cut(self):
        point = _inner_point(square(10) | square(60), [{'x': 70, 'y': 30, 'label': 0}])
        self.assertTrue(square(10)[int(point['y']), int(point['x'])])
        full = _inner_point(np.ones((9, 9), bool), [])
        self.assertEqual((full['x'], full['y']), (4, 4))
