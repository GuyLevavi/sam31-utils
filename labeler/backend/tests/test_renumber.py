"""label_ui_kit v12: closing gaps in the object numbers."""
import zipfile
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from app.api import numbers, projects as projects_api, sam as sam_api
from app.api.sam import ResetSessionRequest
from app.services.export_service import ExportService
from app.utils.mask import read_mask_png
from tests.test_track_from_masks import TrackFromMasksTests as Base


class RenumberTests(Base):
    def setUp(self):
        super().setUp()
        patcher = patch.object(sam_api, 'export_jobs')
        self.exports = patcher.start()
        self.exports.active.return_value = False
        self.addCleanup(patcher.stop)
        for x in (15, 16, 17, 18):  # objects 1 to 4, told apart by the number of clicks
            self.segment(0, [(15, 1)] * (x - 14))
        self.propagate(0, 9)

    def renumber(self):
        return sam_api.renumber_objects('p', ResetSessionRequest(session_id='s'), 'v')

    def delete(self, object_id):
        with patch.object(projects_api, 'forget_prompts', create=True):
            projects_api.delete_object('p', object_id, video_id='v', session_id=None)

    def left(self, frame, object_id):
        return int(np.nonzero(self.mask(frame, object_id).any(0))[0][0])

    def test_everything_moves_with_the_object(self):
        self.store.set_absent('p', 4, [(6, 99)], 100, 'v')
        self.segment(5, [(15, 1)], 3)
        before = self.store.tracks('p', 'v')
        self.delete(2)
        result = self.renumber()
        self.assertEqual(result['moved'], {3: 2, 4: 3})
        self.assertEqual([(o['object_id'], o['track_id'], o['category']) for o in result['objects']], [(n, n, f'object {n}') for n in (1, 2, 3)])
        after = self.store.tracks('p', 'v')
        self.assertEqual([after[k] for k in '123'], [before[k] for k in '134'])
        self.assertEqual([self.left(0, k) for k in (1, 2, 3)], [11, 13, 14])
        self.assertEqual(self.renumber()['moved'], {})
        self.store.set_absent('p', 3, [], 100, 'v')  # masks put aside come back
        self.assertEqual(self.left(9, 3), 14)

    def test_a_new_object_never_writes_over_another(self):
        self.delete(2)
        self.renumber()
        self.segment(0, [(15, 1)] * 7)  # number 4 again, whose folder is still in use by number 3
        self.propagate(0, 9)
        self.assertEqual([self.left(f, k) for f in (0, 9) for k in (1, 2, 3, 4)], [11, 13, 14, 17] * 2)
        self.delete(3)
        self.assertEqual([self.left(9, k) for k in (1, 2, 4)], [11, 13, 17])
        self.renumber()
        self.segment(0, [(15, 1)] * 8)
        self.assertEqual([self.left(0, k) for k in (1, 2, 3, 4)], [11, 13, 17, 18])

    def test_undo_still_brings_the_tracked_mask_back(self):
        self.segment(5, [(15, 1), (16, 1)], 4)
        self.delete(1)
        self.renumber()
        self.assertEqual(self.left(5, 3), 16)
        projects_api.forget_click('p', 3, 5, 'v', 's')
        self.assertEqual(self.left(5, 3), 14)
        self.assertEqual(self.store.frame_annotations('p', 5, 'v')['objects']['3']['object_id'], 3)

    def test_unlinked_objects_stay_unlinked(self):
        self.delete(1)
        sam_api._unlinked['s'] = {1, 4}
        self.renumber()
        self.assertEqual(sam_api._unlinked['s'], {3})

    def test_nothing_of_a_deleted_object_reaches_the_next_one(self):
        self.segment(5, [(15, 1)], 2)
        self.delete(2)
        self.renumber()
        projects_api.forget_click('p', 2, 5, 'v', 's')
        self.assertNotIn('2', self.store.frame_annotations('p', 5, 'v')['objects'])  # not the mask of the deleted object

    def test_refused_while_numbers_are_in_use(self):
        self.delete(1)
        refused = lambda: self.assertRaises(HTTPException, self.renumber)
        self.exports.active.return_value = True
        refused()
        self.exports.active.return_value = False
        numbers.keeps_numbers(lambda project_id: refused())('p')
        run = sam_api.PropagationRun()
        with patch.dict(sam_api._runs, {'p:v:other': run}):
            refused()
        with patch.object(self.sam, 'tracks_from_masks', return_value=False, create=True):
            refused()
        self.assertEqual(sorted(self.store.tracks('p', 'v')), ['2', '3', '4'])
        self.assertEqual(self.renumber()['moved'], {2: 1, 3: 2, 4: 3})

    def test_a_failure_changes_nothing(self):
        self.delete(1)
        before = self.store.load('p', 'v')
        with patch('app.services.annotation_store.color_for_object', side_effect=[(0, 0, 0), RuntimeError]), self.assertRaises(RuntimeError):
            self.renumber()
        self.assertEqual(self.store.load('p', 'v'), before)

    def test_exported_masks_are_named_by_number(self):
        self.delete(2)
        self.renumber()
        self.project['active_video_id'] = 'v'
        self.write_project()
        with zipfile.ZipFile(ExportService(self.root).export('p', 'mask_png')) as archive:
            names = [name for name in archive.namelist() if name.endswith('000000.png')]
            (self.root / 'x.png').write_bytes(archive.read('videos/v/masks/object_3/000000.png'))
        self.assertEqual(sorted(names), [f'videos/v/masks/object_{n}/000000.png' for n in (1, 2, 3)])
        self.assertEqual(int(np.nonzero(read_mask_png(self.root / 'x.png').any(0))[0][0]), 14)


for _name in [n for n in dir(Base) if n.startswith('test_')]:  # only its helpers are wanted here
    setattr(RenumberTests, _name, None)
del Base
