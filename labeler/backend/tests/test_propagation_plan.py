"""label_ui_kit: planning of propagation passes, and trimming of SAM's tracking memory."""
import unittest
from types import SimpleNamespace

from app.services.propagation_plan import Pass, build_plan, seed_groups
from app.services.sam_service import SAMService


class PlanTests(unittest.TestCase):
    def test_new_object_runs_alone_and_then_joins(self):
        need = {1: set(range(50, 101)), 2: set(range(20, 101))}
        self.assertEqual(build_plan(need, {1: [0], 2: [20]}, 'forward'),
                         [Pass((2,), 20, 49, 'forward'), Pass((1, 2), 50, 100, 'forward')])

    def test_directions_split_at_the_first_prompt(self):
        need = {1: set(range(0, 30)) - {10}}
        self.assertEqual(build_plan(need, {1: [10]}, 'forward'), [Pass((1,), 11, 29, 'forward')])
        self.assertEqual(build_plan(need, {1: [10]}, 'backward'), [Pass((1,), 9, 0, 'backward')])
        self.assertEqual(build_plan(need, {1: [10]}, 'bidirectional'), [Pass((1,), 11, 29, 'forward'), Pass((1,), 9, 0, 'backward')])

    def test_nothing_missing_or_not_prompted(self):
        self.assertEqual(build_plan({1: set()}, {1: [0]}, 'forward'), [])
        self.assertEqual(build_plan({1: {5}}, {}, 'forward'), [])

    def test_short_holes_do_not_split_a_pass(self):
        self.assertEqual(build_plan({1: {1, 2, 5, 6, 40}}, {1: [0]}, 'forward'), [Pass((1,), 1, 6, 'forward'), Pass((1,), 40, 40, 'forward')])


    def test_from_masks_a_pass_starts_after_each_prompted_frame(self):
        need = {1: {1, 2, 4, 5}}
        self.assertEqual(build_plan(need, {1: [0, 3]}, 'forward', from_masks=True), [Pass((1,), 1, 2, 'forward'), Pass((1,), 4, 5, 'forward')])

    def test_objects_start_together_where_they_can(self):
        seeds = {1: {9: 'a9', 8: 'a8', 7: 'a7'}, 2: {9: 'b9', 8: 'b8'}, 3: {2: 'c2'}}
        self.assertEqual(seed_groups(seeds, 1), [(8, {1: 'a8', 2: 'b8'}), (2, {3: 'c2'})])
        self.assertEqual(seed_groups({1: {11: 'a', 12: 'b'}}, -1), [(12, {1: 'b'})])


class TrimTests(unittest.TestCase):
    KEYS = ('maskmem_features', 'image_features', 'image_pos_enc')

    def run_pass(self, obj_ids, frames, backward=False, prompted=(0,)):
        def output():
            return {**{key: object() for key in self.KEYS}, 'pred_masks': object(), 'obj_ptr': object()}
        outputs = {}
        state = {'obj_ids': obj_ids, 'output_dict': {'cond_frame_outputs': {f: output() for f in prompted}, 'non_cond_frame_outputs': outputs}}
        service = SAMService.__new__(SAMService)
        service.config = SimpleNamespace(sam_trim_tracker_memory=True)
        service._active_backend = 'sam3_multiplex_video'
        service._model = SimpleNamespace(_all_inference_states={'s': {'state': {'sam2_inference_states': [state]}}})
        for frame in frames:
            outputs[frame] = output()
            service._trim_tracker_memory('s', frame, backward)
            # SAM reads the six frames before the one it tracks
            for near in range(1, 7):
                neighbour = outputs.get(frame + near if backward else frame - near)
                self.assertTrue(neighbour is None or neighbour['maskmem_features'] is not None)
        self.assertTrue(all(o['pred_masks'] and o['obj_ptr'] for o in outputs.values()))
        self.assertTrue(all(o[key] is not None for o in state['output_dict']['cond_frame_outputs'].values() for key in self.KEYS))
        return sorted(f for f, o in outputs.items() if o['maskmem_features'] is not None and o['image_features'] is not None)

    def test_memory_stays_bounded(self):
        self.assertLessEqual(len(self.run_pass([7], range(1, 400))), 16)
        self.assertLessEqual(len(self.run_pass([7], range(399, -1, -1), backward=True, prompted=(400,))), 16)

    def test_shared_state_is_left_alone(self):
        self.assertEqual(len(self.run_pass([1, 2], range(1, 100))), 99)


if __name__ == '__main__':
    unittest.main()
