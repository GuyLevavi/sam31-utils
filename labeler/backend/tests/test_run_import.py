import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from app.services.annotation_store import AnnotationStore
from app.services.export_service import ExportService
from app.services.run_import import ImportOptions, import_run
from app.utils.mask import read_mask_png
from app.utils.rle import decode_rle, encode_rle

W, H = 40, 30


def compressed(mask: np.ndarray) -> dict:
    """pycocotools-style compressed RLE string, written without pycocotools."""
    counts = encode_rle(mask)['counts']
    out = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return {'size': [mask.shape[0], mask.shape[1]], 'counts': ''.join(out)}


class RunImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        project = self.root / 'p'
        (project / 'videos' / 'v1').mkdir(parents=True)
        video = {'video_id': 'v1', 'name': 'clip', 'storage_dir': 'videos/v1', 'width': W, 'height': H,
                 'frame_count': 10, 'fps': 30}
        (project / 'project.json').write_text(json.dumps(
            {'project_id': 'p', 'name': 't', 'videos': [video], 'active_video_id': 'v1'}))
        self.store = AnnotationStore(self.root)
        self.store.ensure_object('p', 3, 'existing', 0, 'v1')   # imported ids must start after 3

        self.person = np.zeros((H, W), dtype=bool)
        self.person[5:15, 10:20] = True
        recs = []
        for f in range(12):   # frames 10, 11 are past the labeler video's end
            recs.append({'f': f, 'ids': [7, 8], 'cls': ['person', 'car'], 'p': [0.9, 0.3 if f % 2 else 0.8],
                         'box': [[10 / W, 5 / H, 10 / W, 10 / H], [0.5, 0.5, 0.25, 0.25]],
                         'suspect': [f == 4, False], 'shot': 0, 'mod': 'ir',
                         'rle': [compressed(self.person), None]})
        self.run = self.root / 'run'
        self.run.mkdir()
        (self.run / 'frames.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n')

    def test_compressed_rle_roundtrip(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            m = rng.random((7, 9)) < rng.random()
            self.assertTrue((decode_rle(compressed(m)) == m).all())

    def test_import_filters_and_maps_ids(self):
        res = import_run(self.root, self.store, 'p', self.run, options=ImportOptions(min_score=0.5))
        self.assertEqual(res.objects['person:7']['object_id'], 4)
        self.assertEqual(res.objects['car:8']['object_id'], 5)
        self.assertEqual(res.objects['person:7']['frames'], 9)   # 0..9 minus suspect frame 4
        self.assertEqual(res.objects['car:8']['frames'], 5)      # even frames only (score 0.8)
        self.assertEqual(res.skipped['suspect'], 1)
        self.assertEqual(res.skipped['out_of_range'], 4)
        data = self.store.load('p', 'v1')
        self.assertEqual(data['objects']['4']['category'], 'person')
        ann = data['frames']['2']['objects']['4']
        self.assertEqual(ann['source'], 'sam31_pseudo')
        self.assertEqual(ann['bbox'], [10.0, 5.0, 20.0, 15.0])
        self.assertTrue((read_mask_png(self.root / 'p' / ann['mask_path']) == self.person).all())
        box = data['frames']['2']['objects']['5']                  # no RLE -> filled box
        self.assertEqual(box['bbox'], [20.0, 15.0, 30.0, 22.0])
        self.assertNotIn('4', data['frames']['4']['objects'])
        self.assertEqual(data['prompts'][-1]['type'], 'pseudo_import')

    def test_class_stride_offset_modality(self):
        res = import_run(self.root, self.store, 'p', self.run, 'v1',
                         ImportOptions(classes=['person'], stride=2, frame_offset=2, skip_suspect=False))
        frames = sorted(int(f) for f in self.store.load('p', 'v1')['frames'])
        self.assertEqual(frames, [0, 2, 4, 6, 8])   # run frames 2,4,..,10 shifted by 2; run frame 0 -> -2 skipped
        self.assertNotIn('car:8', res.objects)
        res = import_run(self.root, self.store, 'p', self.run, 'v1', ImportOptions(modalities=['rgb']))
        self.assertEqual(res.annotations, 0)

    def test_coco_export_carries_category(self):
        import_run(self.root, self.store, 'p', self.run, options=ImportOptions(min_score=0.5))
        out = ExportService(self.root, self.store).export('p', 'coco_video_json')
        coco = json.loads(zipfile.ZipFile(out).read('coco_video.json'))
        cats = {a['category'] for a in coco['annotations']}
        self.assertEqual(cats, {'person', 'car'})
        self.assertTrue(all(a['bbox_format'] == 'xyxy' and a['source'] == 'sam31_pseudo' for a in coco['annotations']))


if __name__ == '__main__':
    unittest.main()
