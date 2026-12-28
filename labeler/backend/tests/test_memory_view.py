"""label_ui_kit v12: which clip and frames SAM holds, and releasing it."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from app.api import sam as sam_api
from app.config import get_settings
from app.services.annotation_store import AnnotationStore
from app.services.sam_pool import SAMPool
from app.utils.mask import save_mask_png
from dataclasses import replace


class MemoryViewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sam = SAMPool(replace(get_settings(), sam_backend='mock', sam_gpu_pool=False, projects_dir=self.root), AnnotationStore(self.root))
        videos = SimpleNamespace(load_project=lambda p: {'name': 'demo', 'videos': [{'video_id': 'a', 'name': 'a.mp4'}, {'video_id': 'b', 'name': 'b.mp4'}]},
                                 video_path=lambda p, v: self.root / p / v)
        accounts = SimpleNamespace(owner=lambda p: 'guy')
        for name, value in (('sam_service', self.sam), ('video_service', videos), ('account_store', accounts)):
            patcher = patch.object(sam_api, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, user='guy', admin=False):
        return SimpleNamespace(state=SimpleNamespace(user={'id': user, 'admin': admin}))

    def start(self, video):
        return self.sam.start_video_session('p', '', str(self.root / 'p' / video / 'frames'), owner_id='guy')

    def test_names_the_one_clip_and_releases_it(self):
        self.assertFalse(sam_api.memory(self.request())['loaded'])
        self.start('a')
        self.start('b')
        self.assertEqual([c['video_id'] for c in sam_api.memory(self.request())['clips']], ['b'])
        sam_api.release_memory(self.request())
        seen = sam_api.memory(self.request())
        self.assertEqual((seen['loaded'], seen['clips']), (False, []))

    def test_other_accounts_see_no_names_and_cannot_release(self):
        self.start('a')
        seen = sam_api.memory(self.request('dana'))
        self.assertEqual((seen['clips'], seen['others']), ([], 1))
        with self.assertRaises(HTTPException) as caught:
            sam_api.release_memory(self.request('dana'))
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(len(sam_api.memory(self.request('dana', admin=True))['clips']), 1)

    def test_frames_kept_while_tracking_and_no_release_then(self):
        session = self.start('a')
        path = self.root / 'mask.png'
        save_mask_png(np.ones((4, 4), bool), path)
        for start, end, seed, last in ((1, 40, 0, [[0, 0], [25, 40]]), (39, 0, 40, [[0, 15], [40, 40]])):
            held = {}

            def on_frame(result):
                held[result['frame_index']] = result['held']
                self.assertTrue(self.sam.loaded()[1][0]['busy'])
            self.sam.track_from_masks('p', session, [(seed, {1: str(path)})], start, end, on_frame)
            self.assertEqual(held[end], last)
        self.assertFalse(self.sam.loaded()[1][0]['busy'])
        import threading
        failed = []

        def release(_):
            def other():
                try:
                    sam_api.release_memory(self.request())
                except HTTPException as exc:
                    failed.append(exc.status_code)
            thread = threading.Thread(target=other)
            thread.start()
            thread.join()
        self.sam.track_from_masks('p', session, [(0, {1: str(path)})], 1, 2, release)
        self.assertEqual(failed, [409, 409])
