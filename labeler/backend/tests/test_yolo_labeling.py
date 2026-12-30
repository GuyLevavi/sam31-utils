"""label_ui_kit v9: objects lost at an RGB/IR switch, skipped ranges and the YOLO export."""
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.api import sam as sam_api
from app.schemas.sam import SegmentRequest
from app.services.undo import UndoStore
from app.services.annotation_store import AnnotationStore
from app.services.export_jobs import ExportJobs
from app.services.propagation_plan import Pass, build_plan
from app.services.yolo_export import export_yolo
from app.utils.mask import main_bbox, save_mask_png

WIDTH, HEIGHT = 120, 80


class ProjectCase(unittest.TestCase):
    """One project; clips are frame folders of 100 frames."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'p').mkdir()
        self.project = {'project_id': 'p', 'name': 'p', 'videos': [], 'active_video_id': None}
        self.write_project()
        self.store = AnnotationStore(self.root)

    def write_project(self):
        (self.root / 'p/project.json').write_text(json.dumps(self.project))

    def clip(self, video_id, count=100, **extra):
        storage = f'videos/{video_id}'
        frames = self.root / 'p' / storage / 'frames'
        frames.mkdir(parents=True)
        image = cv2.imencode('.jpg', np.full((HEIGHT, WIDTH, 3), 90, np.uint8))[1].tobytes()
        for frame in range(count):
            (frames / f'{frame:06d}.jpg').write_bytes(image)
        self.project['videos'].append({'video_id': video_id, 'name': f'{video_id}.mp4', 'storage_dir': storage, 'frames_dir': f'{storage}/frames',
                                       'video_path': f'{storage}/x.mp4', 'width': WIDTH, 'height': HEIGHT, 'frame_count': count, **extra})
        self.write_project()
        return video_id

    def annotation(self, video, object_id, frame, box=(10, 20, 30, 40), specks=()):
        mask = np.zeros((HEIGHT, WIDTH), bool)
        for x1, y1, x2, y2 in (box, *specks):
            mask[y1:y2, x1:x2] = True
        relative = f'videos/{video}/masks/object_{object_id}/{frame:06d}.png'
        save_mask_png(mask, self.root / 'p' / relative)
        return {'object_id': object_id, 'track_id': object_id, 'frame_index': frame, 'mask_path': relative, 'bbox': list(box), 'area': 400}

    def click(self, video, object_id, frame):
        self.store.save_frame_object('p', frame, self.annotation(video, object_id, frame), True, video)
        self.store.mark_corrected('p', object_id, frame, video)

    def track(self, video, object_id, frames, found=True):
        for frame in frames:
            self.store.save_tracked_frame('p', frame, [self.annotation(video, object_id, frame)] if found else [], [] if found else [object_id], video)

    def plan(self, video, seeds, direction='forward'):
        ids = list(seeds)
        return build_plan(self.store.frames_to_track('p', ids, 0, 99, False, video), seeds, direction, self.store.frames_to_refill('p', ids, video))


class LostObjectTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.clip('v')
        self.store.ensure_object('p', 1, 'car', 0, 'v')
        self.click('v', 1, 0)
        self.track('v', 1, range(1, 50))
        self.track('v', 1, range(50, 100), found=False)

    def track_state(self):
        return self.store.tracks('p', 'v')['1']

    def test_late_click_fills_the_frames_before_it(self):
        self.assertTrue(self.store.is_lost('p', 1, 60, 'v'))
        self.assertFalse(self.store.is_lost('p', 1, 10, 'v'))
        self.click('v', 1, 60)
        self.assertFalse(self.store.is_lost('p', 1, 60, 'v'))
        wanted = [Pass((1,), 61, 99, 'forward'), Pass((1,), 59, 50, 'backward')]
        for direction in ('forward', 'bidirectional'):
            self.assertEqual(self.plan('v', {1: [60]}, direction), wanted)
            self.assertEqual(self.plan('v', {1: [0, 60]}, direction), wanted)
        self.assertEqual(self.plan('v', {1: [60]}, 'backward'), wanted[1:])
        self.track('v', 1, range(61, 100))
        self.track('v', 1, range(59, 52, -1))
        self.track('v', 1, range(52, 49, -1), found=False)  # really not there yet
        self.assertEqual(self.plan('v', {1: [60]}), [])
        self.assertEqual(self.track_state()['masks'], [(0, 49), (53, 99)])
        self.assertEqual(self.track_state()['empty'], [(50, 52)])

    def test_refining_the_click_redoes_what_came_from_it_but_nothing_earlier(self):
        self.click('v', 1, 60)
        self.track('v', 1, range(61, 100))
        self.track('v', 1, range(59, 49, -1))
        self.click('v', 1, 60)
        self.assertEqual(self.plan('v', {1: [60]}), [Pass((1,), 61, 99, 'forward'), Pass((1,), 59, 50, 'backward')])
        self.assertEqual(self.track_state()['stale'], [(50, 59), (61, 99)])

    def test_undoing_the_click_does_not_leave_its_masks_as_good(self):
        self.click('v', 1, 60)
        self.track('v', 1, range(59, 54, -1))
        self.store.forget_click('p', 1, 60, 'v')
        state = self.track_state()
        self.assertEqual(state['masks'], [(0, 49), (55, 59)])
        self.assertEqual(state['stale'], [(55, 59)])
        self.assertEqual(state['empty'], [(50, 54)])

    def test_earlier_click_takes_over_the_gap(self):
        self.click('v', 1, 60)
        self.click('v', 1, 54)
        self.assertEqual(self.plan('v', {1: [54, 60]}), [Pass((1,), 55, 99, 'forward'), Pass((1,), 53, 50, 'backward')])

    def test_hand_drawn_masks_in_the_gap_are_kept(self):
        self.store.save_frame_object('p', 55, {**self.annotation('v', 1, 55), 'source': 'manual'}, True, 'v')
        self.click('v', 1, 60)
        self.assertEqual(self.plan('v', {1: [60]})[1:], [Pass((1,), 59, 56, 'backward')])


class RestartTests(LostObjectTests):
    """The endpoint gives an object a fresh tracker only when it was lost on the clicked frame."""

    class FakeSam:
        def __init__(self): self.calls = []
        def check_video_session(self, *args): pass
        def tracks_from_masks(self): return False
        def remove_object(self, project, session, object_id): self.calls.append(('remove', object_id))
        def segment_frame(self, **kwargs):
            self.calls.append(('segment', kwargs['object_id'], kwargs['frame_index']))
            mask = np.zeros((HEIGHT, WIDTH), bool); mask[20:40, 10:30] = True
            return [{'object_id': kwargs['object_id'], 'track_id': 1, 'frame_index': kwargs['frame_index'], 'mask': mask, 'bbox': [10, 20, 30, 40], 'area': 400, 'score': 1.0, 'source': 'x'}]

    def segment(self, frame):
        from types import SimpleNamespace
        fake = self.FakeSam()
        videos = SimpleNamespace(active_video_id=lambda p, v: v, video_path=lambda p, v: self.root / 'p/videos' / v, video_info=lambda p, v: self.project['videos'][0])
        with patch.multiple(sam_api, sam_service=fake, annotation_store=self.store, undo_store=UndoStore(self.store), video_service=videos, settings=SimpleNamespace(projects_dir=self.root)):
            sam_api.segment('p', SegmentRequest(session_id='s', frame_index=frame, object_id=1, points=[{'x': 15, 'y': 25, 'label': 1}]), 'v')
        return fake.calls

    def test_restart_only_where_lost(self):
        self.addCleanup(sam_api._prompted.clear)
        sam_api._prompted['s'] = {1: {0}, 2: {5}}
        self.assertEqual(self.segment(20), [('segment', 1, 20)])
        self.assertEqual(sam_api._prompted['s'][1], {0, 20})
        self.track('v', 1, range(21, 50))
        self.track('v', 1, range(50, 100), found=False)
        self.assertEqual(self.segment(60), [('remove', 1), ('segment', 1, 60)])
        self.assertEqual(sam_api._prompted['s'], {1: {60}, 2: {5}})
        self.assertEqual(self.segment(60), [('segment', 1, 60)])  # a second click there refines
        self.assertEqual(self.track_state()['keys'], [0, 20, 60])


class SkipTests(ProjectCase):
    def test_ranges_are_merged_clamped_and_survive_other_edits(self):
        self.clip('v')
        self.store.ensure_object('p', 1, 'car', 0, 'v')
        self.click('v', 1, 0)
        self.assertEqual(self.store.set_skip_ranges('p', [(30, 20), (31, 40), (90, 500), (200, 300)], 100, 'v'), [[20, 40], [90, 99]])
        self.store.delete_object('p', 1, 'v')  # rewrites the whole database
        self.assertEqual(self.store.skip_ranges('p', 'v'), [[20, 40], [90, 99]])


class ExportTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.clip('busy', label_status='done')
        self.clip('empty', label_status='done', split='val')
        self.clip('unfinished')
        self.store.ensure_object('p', 1, 'car', 0, 'busy')
        self.click('busy', 1, 10)
        self.track('busy', 1, range(11, 70))
        self.track('busy', 1, range(70, 100), found=False)
        self.store.set_skip_ranges('p', [(20, 29)], 100, 'busy')

    def labels(self, out, split, clip):
        return {int(p.stem[-6:]): p.read_text() for p in sorted((out / 'labels' / split).glob(f'{clip}_*.txt'))}

    def test_dataset(self):
        out, summary = export_yolo(self.root, self.project, 5)
        busy = self.labels(out, 'train', 'busy')
        self.assertEqual(sorted(busy), [f for f in range(0, 100, 5) if f not in (20, 25)])
        self.assertEqual({f for f, text in busy.items() if text}, {f for f in range(10, 70, 5) if f not in (20, 25)})
        self.assertEqual(busy[10], f'1 {20 / WIDTH:.6f} {30 / HEIGHT:.6f} {20 / WIDTH:.6f} {20 / HEIGHT:.6f}\n')
        empty = self.labels(out, 'val', 'empty')
        self.assertEqual((len(empty), set(empty.values())), (20, {''}))
        self.assertFalse(list(out.rglob('unfinished*')))
        self.assertEqual({p.stem for p in out.glob('images/*/*')}, {p.stem for p in out.glob('labels/*/*')})
        self.assertIn('18 train and 20 val', summary)
        self.assertIn('2 skipped by you', summary)
        self.assertIn('  1: "car"', (out / 'data.yaml').read_text())
        self.assertFalse(list(out.parent.glob('*.partial')))

    def test_untrusted_frames_are_left_out(self):
        self.store.ensure_object('p', 2, 'person', 40, 'busy')
        self.click('busy', 2, 40)
        self.track('busy', 2, range(41, 61))   # stopped at 60
        self.click('busy', 1, 50)              # object 1 is out of date from 51 on
        out, summary = export_yolo(self.root, self.project, 5)
        self.assertEqual(sorted(self.labels(out, 'train', 'busy')), [0, 5, 10, 15, 30, 35, 40, 45, 50])
        self.assertIn('3 out of date', summary)

    def test_frames_without_the_object_are_usable(self):
        self.store.ensure_object('p', 2, 'person', 40, 'busy')
        self.click('busy', 2, 40)
        self.track('busy', 2, range(41, 61))
        self.store.set_absent('p', 2, [(51, 99)], 100, 'busy')
        out, _ = export_yolo(self.root, self.project, 5)
        frames = self.labels(out, 'train', 'busy')
        self.assertIn(60, frames)
        self.assertIn(95, frames)

    def test_objects_need_a_class(self):
        self.store.ensure_object('p', 2, None, 40, 'busy')
        self.click('busy', 2, 40)
        with self.assertRaisesRegex(ValueError, r'busy\.mp4: #2 \(object 2\)'):
            export_yolo(self.root, self.project, 5)
        self.assertFalse((self.root / 'p/exports').exists())

    def test_nothing_done(self):
        for video in self.project['videos']:
            video.pop('label_status', None)
        with self.assertRaisesRegex(ValueError, 'marked Done'):
            export_yolo(self.root, self.project, 5)

    def test_background_job(self):
        self.project['active_video_id'] = 'busy'
        self.write_project()
        jobs = ExportJobs(self.root)
        self.addCleanup(jobs.shutdown)
        job = jobs.submit('p', 'yolo', stride=10)
        deadline = time.monotonic() + 30
        while job['status'] not in ('completed', 'failed') and time.monotonic() < deadline:
            time.sleep(0.1)
            job = jobs.get('p', job['job_id'])
        self.assertEqual((job['status'], job['error'], job['download_url']), ('completed', None, None))
        self.assertTrue((Path(job['pod_path']) / 'data.yaml').is_file())
        self.assertIn('2 clips', job['summary'])


class BoxTests(unittest.TestCase):
    def box(self, *parts):
        mask = np.zeros((HEIGHT, WIDTH), bool)
        for x1, y1, x2, y2 in parts:
            mask[y1:y2, x1:x2] = True
        return main_bbox(mask)

    def test_specks_are_dropped_and_split_objects_kept(self):
        self.assertIsNone(self.box())
        self.assertEqual(self.box((10, 20, 30, 40)), [10, 20, 30, 40])
        self.assertEqual(self.box((10, 20, 30, 40), (100, 70, 102, 72)), [10, 20, 30, 40])
        self.assertEqual(self.box((10, 20, 16, 26), (100, 70, 102, 72)), [10, 20, 16, 26])  # tiny target: the speck is 11% of it
        self.assertEqual(self.box((10, 20, 30, 40), (33, 20, 40, 40)), [10, 20, 40, 40])


if __name__ == '__main__':
    unittest.main()
