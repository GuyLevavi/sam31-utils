"""label_ui_kit v13: RGB/IR stretches, their corrections and exports, and the check for wrong video frames."""
import csv
import json
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException

from app.api import annotations as api
from app.services import pod_import, video_source
from app.services.export_service import ExportService
from app.services.modality import ModalityService, runs, switches, tags_from_color
from app.services.yolo_export import export_yolo
from tests.test_yolo_labeling import ProjectCase


class StretchTests(unittest.TestCase):
    def test_clean_switch(self):
        self.assertEqual(switches(runs(['rgb'] * 50 + ['ir'] * 50), 10), ([50], []))

    def test_messy_switch_is_one_switch(self):
        tags = ['rgb'] * 40 + ['ir', 'rgb', 'unsure', 'unsure'] + ['ir'] * 56
        self.assertEqual(switches(runs(tags), 10), ([40], [[40, 43]]))

    def test_glitch_inside_a_stretch(self):
        self.assertEqual(switches(runs(['ir'] * 40 + ['rgb'] * 2 + ['ir'] * 58), 10), ([40], [[40, 41]]))

    def test_short_stretch_at_the_ends_counts(self):
        self.assertEqual(switches(runs(['rgb'] * 2 + ['ir'] * 98), 10), ([2], []))

    def test_flicker_through_the_whole_clip_suggests_nothing(self):
        self.assertEqual(switches(runs(['ir', 'rgb'] * 50), 10)[1], [])

    def test_one_tag(self):
        self.assertEqual(switches(runs(['ir'] * 9), 10), ([], []))

    def test_color(self):
        self.assertEqual(runs(tags_from_color([1] * 20 + [5] * 2 + [1] * 20 + [6] * 10 + [30] * 9, 10)),
                         [(0, 41, 'ir'), (42, 51, 'unsure'), (52, 60, 'rgb')])


class ClipTests(ProjectCase):
    def setUp(self):
        super().setUp()
        self.service = ModalityService(self.root, self.store)
        self.addCleanup(self.service._pool.shutdown)

    def video(self, video_id):
        return next(v for v in self.project['videos'] if v['video_id'] == video_id)

    def colored(self, video_id, frames):
        image = np.zeros((80, 120, 3), np.uint8)
        image[:] = (20, 90, 200)
        for frame in frames:
            cv2.imwrite(str(self.root / f'p/videos/{video_id}/frames/{frame:06d}.jpg'), image)

    def view(self, video_id):
        deadline = time.monotonic() + 20
        while (found := self.service.view('p', self.video(video_id)))['state'] == 'looking':
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.02)
        return found

    def test_color_of_a_clip_without_json(self):
        self.clip('a', fps=10)
        self.colored('a', range(60, 100))
        found = self.view('a')
        self.assertEqual((found['origin'], found['runs'], found['switches']), ('gray', [(0, 59, 'ir'), (60, 99, 'rgb')], [60]))

    def test_corrections_win_and_can_be_taken_back(self):
        self.clip('a', fps=10)
        self.store.set_modality('p', 10, 59, 'rgb', 'a')
        self.assertEqual(self.store.set_modality('p', 30, 39, 'unsure', 'a'), [[10, 29, 'rgb'], [30, 39, 'unsure'], [40, 59, 'rgb']])
        self.assertEqual(self.view('a')['runs'][1:4], [(10, 29, 'rgb'), (30, 39, 'unsure'), (40, 59, 'rgb')])
        self.assertEqual(self.store.set_modality('p', 0, 45, None, 'a'), [[46, 59, 'rgb']])
        self.assertEqual(self.view('a')['runs'], [(0, 45, 'ir'), (46, 59, 'rgb'), (60, 99, 'ir')])

    def test_json_of_the_prepared_clip(self):
        source = self.root / 'flight.mp4'
        about = source.with_suffix('.json')
        self.clip('a', fps=10, source_path=str(source))
        about.write_text(json.dumps({'version': 1, 'modality': ['rgb'] * 30 + ['ir'] * 70}))
        before = about.read_bytes()
        self.store.set_modality('p', 0, 4, 'ir', 'a')
        found = self.view('a')
        self.assertEqual((found['origin'], found['runs']), ('clip.json', [(0, 4, 'ir'), (5, 29, 'rgb'), (30, 99, 'ir')]))
        self.assertEqual(about.read_bytes(), before)
        for other in ({'version': 1, 'modality': ['rgb'] * 99}, {'version': 2, 'modality': ['rgb'] * 100}, {'version': 1, 'modality': [1] * 100}, []):
            about.write_text(json.dumps(other))
            self.assertEqual(self.view('a')['origin'], 'gray', other)

    def test_unreadable_clip(self):
        self.clip('a', count=5, label_status='done')
        self.video('a')['frame_count'] = 9
        self.assertEqual((self.view('a')['state'], self.service.tags('p', self.video('a'))), ('failed', ['unsure'] * 9))

    def test_yolo_export(self):
        self.clip('a', fps=10, label_status='done', split='val')
        self.clip('b', fps=10, label_status='done')
        self.colored('a', range(60, 100))
        out, summary = export_yolo(self.root, self.project, 10)
        rows = list(csv.DictReader((out / 'frames.csv').open()))
        self.assertEqual(len(rows), 20)
        for row in rows:
            self.assertTrue((out / row['image']).is_file())
            self.assertEqual(row['modality'], 'rgb' if row['clip'].startswith('a') and int(row['frame']) >= 60 else 'ir')
        chosen = (out / 'val_rgb.txt').read_text().split()
        self.assertEqual([Path(line).stem[-2:] for line in chosen], ['60', '70', '80', '90'])
        self.assertTrue(all(line.startswith('./images/val/') for line in chosen))
        self.assertIn('val: val_rgb.txt\n', (out / 'data_rgb.yaml').read_text())
        self.assertIn('val: images/val\n', (out / 'data.yaml').read_text())
        self.assertIn('Train: 10 IR. Val: 4 RGB, 6 IR.', summary)

    def test_coco_export_follows_corrections(self):
        self.clip('a', fps=10)
        self.project['active_video_id'] = 'a'
        self.write_project()

        def exported():
            with zipfile.ZipFile(ExportService(self.root).export('p', 'coco_video_json')) as archive:
                return json.loads(archive.read('coco_video.json'))['videos'][0]['modality']
        self.assertEqual(exported(), [[0, 99, 'ir']])
        self.store.set_modality('p', 50, 99, 'rgb', 'a')
        self.assertEqual(exported(), [[0, 49, 'ir'], [50, 99, 'rgb']])

    def test_api(self):
        self.clip('a', fps=10)
        videos = SimpleNamespace(active_video_id=lambda _p, v=None: v or 'a', video_info=lambda _p, v: self.video(v) if v == 'a' else None)
        with patch.multiple(api, annotation_store=self.store, modality_service=self.service, video_service=videos):
            found = api.set_modality('p', api.ModalityFix(start=300, end=90, tag='rgb'), 'a')
            self.view('a')
            self.assertEqual(api.get_modality('p', 'a')['runs'], [(0, 89, 'ir'), (90, 99, 'rgb')], found)
            for bad in (lambda: api.set_modality('p', api.ModalityFix(start=100, end=120, tag='ir'), 'a'), lambda: api.get_modality('p', 'x')):
                self.assertRaises(HTTPException, bad)


class WrongFrameTests(ProjectCase):
    """A stand-in for torchcodec that is off by some frames, on a real video read with OpenCV."""

    def setUp(self):
        super().setUp()
        self.path = self.root / 'v.mp4'
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 96))
        self.frames = []
        for frame in range(60):
            image = np.full((96, 160, 3), 40, np.uint8)
            image[30:60, 2 * frame:2 * frame + 30] = 220
            self.frames.append(image)
            writer.write(image)
        writer.release()

    def check(self, shown):
        decoder = SimpleNamespace(metadata=SimpleNamespace(num_frames=60, average_fps=10, width=160, height=96), get_frame_at=lambda index: None)
        with patch.object(video_source, 'open_decoder', lambda _path: decoder), \
                patch.object(video_source, 'rgb_frame', lambda _decoder, index: self.frames[shown(index)]):
            return video_source.wrong_frames(self.path)

    def test_right_and_wrong(self):
        self.assertIsNone(self.check(lambda index: index))
        self.assertIn('frame 1 as frame 0', self.check(lambda index: max(1, index)))
        self.assertIsNotNone(self.check(lambda index: min(59, index + 1)))

    def test_file_types_that_go_wrong(self):
        for head in (b'RIFF1234AVI ', b'\x00\x00\x01\xba' + bytes(20), (b'\x47' + bytes(187)) * 3, (bytes(4) + b'\x47' + bytes(187)) * 3):
            path = self.root / 'renamed.mp4'
            path.write_bytes(head)
            self.assertIn('.ts', video_source.wrong_frames(path))

    def test_import_falls_back_to_jpeg_frames(self):
        folder = self.root / 'clip'
        (folder / 'frames').mkdir(parents=True)
        status = {}
        with patch.object(video_source, 'decoder_status', lambda: {'mode': 'video', 'reason': None}), \
                patch.object(video_source, 'wrong_frames', lambda _path: 'torchcodec returns frame 9 as frame 0'):
            info = pod_import._decode_video(self.path, folder, status)
        self.assertEqual((info['frame_count'], 'frame_source' in info, len(list((folder / 'frames').iterdir()))), (60, False, 60))
        self.assertIn('frame 9 as frame 0', status['import_note'])


if __name__ == '__main__':
    unittest.main()
