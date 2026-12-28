"""label_ui_kit v12: whatever is clicked, taken back and propagated in whatever order, no mask of an old click is left unmarked."""
import os
import random

import numpy as np

from app.api import annotations as annotations_api, projects as projects_api
from fastapi import HTTPException
from app.utils.mask import read_mask_png
from tests.test_track_from_masks import TrackFromMasksTests as Base

FRAMES = 15
SEQUENCES = int(os.getenv('LABEL_SEQUENCES', '60'))
FIRST = int(os.getenv('LABEL_SEQUENCES_FROM', '0'))


class LabelsFollowClicksTests(Base):
    def run_again(self, *args, **extra):
        """False if a start or end frame hides every clicked frame and all other masks are out of date: the user is asked to click."""
        try:
            self.propagate(*args, **extra)
            return True
        except AssertionError as exc:
            if 'no mask to track from' not in str(exc):
                raise
            return False

    def test_random_sequences(self):
        for seed in range(FIRST, FIRST + SEQUENCES):
            rng, steps = random.Random(seed), []
            self.new_session()
            if self.store.object_records('p', 'v'):
                self.store.delete_object('p', 1, 'v')
            self.segment(rng.randrange(FRAMES), [(15, 1)])
            for _ in range(rng.randint(3, 9)):
                keys = self.store.tracks('p', 'v')['1']['keys']
                what = rng.choice(['click', 'click', 'again', 'undo', 'undo', 'run', 'run', 'span'])
                if what == 'click' or what == 'again':
                    frame = rng.randrange(FRAMES) if what == 'click' or not keys else rng.choice(keys)
                    self.segment(frame, [(rng.randrange(100), 1)] * rng.randint(1, 9), 1)
                    steps.append((what, frame))
                elif what == 'undo' and len(keys) > 1:
                    frame = rng.choice(keys)
                    projects_api.forget_click('p', 1, frame, 'v', 's')
                    steps.append((what, frame))
                elif what == 'run':
                    low, high = sorted(rng.sample(range(FRAMES), 2)) if rng.random() < .4 else (0, FRAMES - 1)
                    way = rng.choice(['forward', 'backward', 'bidirectional'])
                    self.run_again(low, high, way, redo=rng.random() < .15)
                    steps.append((what, low, high, way))
                elif what == 'span':
                    ranges = rng.choice([[], [(rng.randrange(1, FRAMES), FRAMES - 1)], [(0, rng.randrange(FRAMES - 1))]])
                    try:
                        annotations_api.set_absent_ranges('p', 1, annotations_api.SkipRanges(ranges=ranges), 'v')
                        steps.append((what, ranges))
                    except HTTPException:
                        pass  # would leave no mask
            if not self.run_again(0, FRAMES - 1):
                continue
            track = self.store.tracks('p', 'v')['1']
            self.assertEqual(track['stale'], [], (seed, steps))
            with self.store._database('p', 'v') as db:  # a start or end frame hides clicks, but what was tracked from them stays
                hidden = [f for (f,) in db.execute('SELECT frame FROM outside WHERE keyframe AND object_id=1')]
            keys = track['keys']
            for frame in [f for low, high in track['masks'] for f in range(low, high + 1)] if keys else []:
                # from the click before it, or after a backward run from the one behind it
                around = {k for some in (keys, hidden) if some for k in (max((k for k in some if k <= frame), default=some[0]), min((k for k in some if k >= frame), default=some[-1]))}
                self.assertTrue(any(np.array_equal(self.mask(frame), read_mask_png(self.store.mask_files('p', k, 'v')[1])) for k in around), f'{frame} is not from {around}: seed {seed}, {steps}')


for _name in [n for n in dir(Base) if n.startswith('test_')]:  # only its helpers are wanted here
    setattr(LabelsFollowClicksTests, _name, None)
del Base
