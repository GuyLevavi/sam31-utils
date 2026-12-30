"""label_ui_kit v14: RGB/IR per clip, the numbers of the dataset window, the suggested split, and classes left out."""
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from app.api import dataset as dataset_api
from app.classes import yolo_classes
from app.services.dataset import DatasetPlanner, flight_of, modality_summary, suggest_split
from app.services.export_jobs import ExportJobs
from app.services.modality import ModalityService
from app.services.yolo_export import export_yolo
from tests.test_yolo_labeling import ExportTests as Base


def clip(name, flight=None, images=100, rgb=0, split='train', done=True, empty=0, **objects):
    return {'video_id': name, 'flight': flight or name, 'images': images, 'modality': {'rgb': rgb, 'ir': images - rgb}, 'split': split, 'done': done,
            'without_objects': empty, 'objects': objects, 'boxes': {k: v * 50 for k, v in objects.items()}}


class SplitTests(Base):
    def share(self, clips, split, value):
        return sum(value(c) for c in clips if split[c['video_id']] == 'val') / max(1e-9, sum(value(c) for c in clips))

    def test_like_the_plan_of_30_clips(self):
        """24 IR and 6 with RGB, some empty, rare buses; three clips to a flight at times."""
        for seed in range(8):
            rng = random.Random(seed)
            clips = [clip(f'c{i}', f'f{i // 2}' if i < 12 else None, images=180, rgb=rng.choice([60, 180]) if i % 5 == 0 else 0, empty=180 if i % 10 == 9 else 0,
                          car=0 if i % 10 == 9 else rng.randint(1, 12), **({'bus': 1} if i in (3, 13, 23) else {})) for i in range(30)]
            split = suggest_split(clips, 0.33)
            for flight in {c['flight'] for c in clips}:
                self.assertEqual(len({split[c['video_id']] for c in clips if c['flight'] == flight}), 1)
            for value in (lambda c: c['images'], lambda c: c['modality']['rgb'], lambda c: c['objects'].get('car', 0)):
                self.assertAlmostEqual(self.share(clips, split, value), 0.33, delta=0.09)
            self.assertAlmostEqual(self.share(clips, split, lambda c: c['objects'].get('bus', 0)), 0.33, delta=0.01)
            self.assertAlmostEqual(self.share(clips, split, lambda c: c['without_objects']), 0.33, delta=0.01)
            self.assertEqual(split, suggest_split(clips, 0.33))

    def test_search_finds_what_trying_everything_finds(self):
        """The same clips, once below and once above the number up to which every choice is tried."""
        rng = random.Random(5)
        clips = [clip(f'c{i}', images=rng.randint(50, 200), car=rng.randint(0, 9), truck=rng.randint(0, 2)) for i in range(14)]
        more = clips + [clip(f'nothing{i}', images=0) for i in range(2)]
        exact, found = suggest_split(clips, 0.3), suggest_split(more, 0.3)
        images = lambda split: self.share(clips, split, lambda c: c['images'])  # noqa: E731
        self.assertAlmostEqual(images(exact), images(found), delta=0.05)

    def test_what_only_one_flight_has_is_for_training(self):
        clips = [clip('a', bus=1, car=2), clip('b', car=2), clip('c', car=2)]
        self.assertEqual(suggest_split(clips, 0.33)['a'], 'train')

    def test_both_sides_get_something(self):
        self.assertEqual(sorted(suggest_split([clip('a', images=1000), clip('b', images=1)], 0.1).values()), ['train', 'val'])
        with self.assertRaisesRegex(ValueError, 'one flight'):
            suggest_split([clip('a', 'f'), clip('b', 'f')], 0.3)

    def test_val_is_kept(self):
        clips = [clip(f'c{i}', car=1, split='val' if i == 4 else 'train') for i in range(9)]
        split = suggest_split(clips, 0.33, keep_val=True)
        self.assertEqual((split['c4'], list(split.values()).count('val')), ('val', 3))
        with self.assertRaisesRegex(ValueError, 'in val already'):
            suggest_split([clip('a', split='val'), clip('b', split='val')], 0.3, keep_val=True)


class DatasetTests(Base):
    def setUp(self):
        super().setUp()
        self.modality = ModalityService(self.root, self.store)
        self.planner = DatasetPlanner(self.store, self.modality)
        service = SimpleNamespace(load_project=lambda _p: json.loads((self.root / 'p/project.json').read_text()), save_project=self.save_project)
        patcher = patch.multiple(dataset_api, video_service=service, annotation_store=self.store, modality_service=self.modality, dataset_planner=self.planner)
        patcher.start()
        self.addCleanup(patcher.stop)

    def save_project(self, _project_id, project):
        self.project = project
        self.write_project()

    def tagged(self):
        end = time.monotonic() + 20
        while None in (found := dataset_api.clip_modality('p')['videos']).values():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.02)
        return found

    def add_person(self):
        self.store.ensure_object('p', 2, 'person', 40, 'busy')
        self.click('busy', 2, 40)
        self.track('busy', 2, range(41, 61))  # stopped at 60: later frames are held back for it

    def test_tags_come_one_clip_after_the_other(self):
        first = dataset_api.clip_modality('p')['videos']
        self.assertEqual(set(first), {'busy', 'empty', 'unfinished'})
        self.assertIn(None, first.values())
        self.assertLessEqual(len(self.modality._looking), 1)
        self.assertEqual({tuple(v['has']) for v in self.tagged().values()}, {('ir',)})
        self.store.put_modality_fixes('p', [[0, 49, 'rgb']], 'busy')
        self.assertEqual(self.tagged()['busy'], {'rgb': 50, 'ir': 50, 'unsure': 0, 'has': ['rgb', 'ir']})

    def test_a_flicker_is_not_a_modality(self):
        self.assertEqual(modality_summary(['ir'] * 50 + ['rgb'] * 4 + ['ir'] * 50, 10)['has'], ['ir'])
        self.assertEqual(modality_summary(['ir'] * 50 + ['rgb'] * 5, 10)['has'], ['rgb', 'ir'])
        self.assertEqual(modality_summary(['rgb'], 10)['has'], ['rgb'])

    def test_numbers_are_those_of_the_export(self):
        self.add_person()
        self.tagged()
        for left in ([], ['person'], ['car']):
            with self.subTest(left=left):
                shown = {c['video_id']: c for c in dataset_api.dataset('p', 5, left)['clips'] if c['done']}
                out, _ = export_yolo(self.root, self.project, 5, leave_out=left)
                report = {c['name'][:-4]: c for c in json.loads((out / 'report.json').read_text())['clips']}
                for name, row in report.items():
                    for key in ('images', 'without_objects', 'objects', 'boxes', 'modality', 'left_out', 'split', 'flight'):
                        self.assertEqual(shown[name][key], row[key], (name, key))
                time.sleep(1.1)  # the folder is named by the second

    def test_leaving_a_class_out(self):
        self.add_person()
        before = len(self.labels(export_yolo(self.root, self.project, 5)[0], 'train', 'busy'))
        time.sleep(1.1)
        out, summary = export_yolo(self.root, self.project, 5, leave_out=['person'])
        labels = self.labels(out, 'train', 'busy')
        self.assertEqual((before, len(labels)), (11, 18))  # a person tracked halfway holds nothing back
        self.assertEqual({line.split()[0] for text in labels.values() for line in text.splitlines()}, {'0'})
        self.assertIn('names:\n  0: "car"\n  1: "truck"\n', (out / 'data.yaml').read_text())
        self.assertIn('Classes left out: person.', summary)
        self.assertEqual(self.store.object_records('p', 'busy')['2']['category'], 'person')  # still labeled
        with self.assertRaisesRegex(ValueError, 'at least one'):
            export_yolo(self.root, self.project, 5, leave_out=yolo_classes())
        with self.assertRaises(HTTPException):
            dataset_api.dataset('p', 5, yolo_classes())

    def test_settings_split_and_flights_are_kept(self):
        dataset_api.save('p', dataset_api.SaveRequest(stride=10, leave_out=['person'], split={'busy': 'val', 'empty': 'train'}, flight={'busy': ' north  1 '}))
        found = dataset_api.dataset('p', None, None)
        self.assertEqual((found['stride'], found['leave_out']), (10, ['person']))
        self.assertEqual({c['video_id']: (c['split'], c['flight']) for c in found['clips']},
                         {'busy': ('val', 'north 1'), 'empty': ('train', 'empty'), 'unfinished': ('train', 'unfinished')})
        dataset_api.save('p', dataset_api.SaveRequest(flight={'busy': ''}))
        self.assertEqual(flight_of(self.project['videos'][0]), 'busy')
        with self.assertRaises(HTTPException):
            dataset_api.save('p', dataset_api.SaveRequest(split={'busy': 'test'}))

    def test_suggestion_uses_what_is_in_the_window(self):
        ask = lambda **extra: dataset_api.suggest('p', dataset_api.SuggestRequest(share=0.5, **extra))['split']  # noqa: E731
        self.assertEqual(set(ask()), {'busy', 'empty'})
        self.assertEqual(set(ask(all_clips=True)), {'busy', 'empty', 'unfinished'})
        with self.assertRaisesRegex(HTTPException, 'one flight'):
            ask(flight={'busy': 'x', 'empty': 'x'})

    def test_flights(self):
        (self.root / 'raw.json').write_text(json.dumps({'version': 1, 'source': '/data/raw/flight7.ts'}))
        self.assertEqual(flight_of({'name': 'raw.mp4', 'source_path': str(self.root / 'raw.mp4')}), 'flight7')
        self.assertEqual(flight_of({'name': 'flight7_12-102.5s.mp4'}), 'flight7')
        self.assertEqual(flight_of({'name': 'flight7_a.mp4'}), 'flight7_a')

    def test_the_job_leaves_out_what_the_project_says(self):
        dataset_api.save('p', dataset_api.SaveRequest(leave_out=['person']))
        jobs = ExportJobs(self.root)
        self.addCleanup(jobs.shutdown)
        job = jobs.submit('p', 'yolo', stride=50)
        end = time.monotonic() + 30
        while job['status'] not in ('completed', 'failed') and time.monotonic() < end:
            time.sleep(0.1)
            job = jobs.get('p', job['job_id'])
        self.assertEqual(job['error'], None)
        self.assertEqual(json.loads((Path(job['pod_path']) / 'report.json').read_text())['classes_left_out'], ['person'])


for _case in (SplitTests, DatasetTests):  # only the helpers of the base are wanted here
    for _name in [n for n in dir(Base) if n.startswith('test_')]:
        setattr(_case, _name, None)
del Base, _case
