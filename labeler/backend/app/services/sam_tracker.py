"""label_ui_kit: click segmentation and propagation on the SAM 3.1 multiplex model, driven by masks instead of a session.

SAM's own session gives every clicked object a tracker of its own: 16 objects are 16 tracking runs per frame, a 17th is
refused, nothing survives the session, and a click on a tracked frame throws the tracked mask away and starts over from
that click alone. Here
- a click is one run of SAM's interactive head on the points of that frame, plus the mask being corrected, if any;
- a propagation starts from saved masks. Objects that start on the same frame share one tracker, which SAM works through
  in buckets of 16, and the trackers are dropped afterwards.
"""
from typing import Any, Iterator

import cv2
import numpy as np

MEMORY_FRAMES = 16   # SAM looks back over 6 mask memories and 15 object pointers
SPECK_SHARE = 0.05   # parts of a mask smaller than this share of its largest part are noise


class MultiplexTracker:
    def __init__(self, model: Any, state: dict):
        self.model = model          # Sam3MultiplexTrackingWithInteractivity
        self.tracker = model.tracker
        self.state = state          # its inference state; only the frames and the video size are used
        self.features: dict[int, tuple] = {}  # of the last frame; every tracker reads this same dict
        self.held: list[int] = []   # frames whose memory the running propagation keeps on the GPU
        self.interactive = False    # whether they include what clicks and seed masks need

    def _load(self, frame: int, interactive: bool) -> None:
        """Image features of one frame, without the text detector that SAM's session runs on every frame."""
        if frame in self.features and (self.interactive or not interactive):
            return
        import torch
        image = self.state['input_batch'].img_batch.tensors[frame].unsqueeze(0).to(device=self.model.device, dtype=torch.float32)
        out = self.model.detector.backbone.forward_image(image, need_sam3_out=False, need_interactive_out=interactive, need_propagation_out=True)
        heads = {'sam2_backbone_out': self.tracker.sam_mask_decoder}
        if interactive:
            heads['interactive'] = self.tracker.interactive_sam_mask_decoder
        for name, head in heads.items():
            levels = out[name]['backbone_fpn']
            levels[0].tensors = head.conv_s0(levels[0].tensors)
            levels[1].tensors = head.conv_s1(levels[1].tensors)
        self.features.clear()
        # SAM looks 'interactive' up on every frame but only uses it where there are clicks or seed masks
        self.features[frame] = (image, {'interactive': out['sam2_backbone_out'], **{name: out[name] for name in heads}})
        self.interactive = interactive

    def segment(self, frame: int, points: list[dict], prior: np.ndarray | None = None) -> np.ndarray:
        """Mask for the points ({x, y, label} in video pixels). prior: the mask they correct."""
        import torch
        import torch.nn.functional as F
        self._load(frame, interactive=True)
        tracker, device, logits = self.tracker, self.model.device, None
        if prior is not None and prior.any():
            if not any(p['label'] for p in points):
                points = [_inner_point(prior, points), *points]  # with only negative points SAM tends to drop the object
            size = (tracker.low_res_mask_size,) * 2
            logits = F.interpolate(torch.from_numpy(prior.astype(np.float32))[None, None].to(device), size=size,
                                   mode='bilinear', align_corners=False, antialias=True) * 20 - 10
        scale_x, scale_y = tracker.image_size / self.state['orig_width'], tracker.image_size / self.state['orig_height']
        inputs = {'point_coords': torch.tensor([[[p['x'] * scale_x, p['y'] * scale_y] for p in points]], dtype=torch.float32, device=device),
                  'point_labels': torch.tensor([[int(p['label']) for p in points]], dtype=torch.int32, device=device)}
        found = tracker._prepare_backbone_features(self.features[frame][1])['interactive']
        out = tracker._forward_sam_heads(
            backbone_features=tracker._get_interactive_pix_mem(found['vision_feats'], found['feat_sizes']),
            point_inputs=inputs, mask_inputs=logits,
            interactive_high_res_features=[x.permute(1, 2, 0).view(x.size(1), x.size(2), *size)
                                           for x, size in zip(found['vision_feats'][:-1], found['feat_sizes'][:-1])],
            multimask_output=logits is None and len(points) == 1, objects_to_interact=[0],
            multiplex_state=tracker.multiplex_controller.get_state(num_valid_entries=1, device=device, dtype=torch.float32,
                                                                   random=False, object_ids=[0]))
        return self._masks(out['low_res_masks'])[0]

    def track(self, groups: list[tuple[int, dict[int, np.ndarray]]], start: int, end: int) -> Iterator[tuple[int, dict[int, np.ndarray] | None]]:
        """Follow objects from their seed masks to `end` (start > end: backwards). groups: (seed frame, object id -> mask).

        Yields the masks found on each frame from start on, and None for the frames that only lead up to it."""
        step = 1 if end >= start else -1
        trackers = [(seed, self._seeded(seed, masks)) for seed, masks in groups]
        self.held = sorted(seed for seed, _ in trackers)
        first = min((seed * step for seed, _ in trackers)) * step + step
        try:
            for frame in range(first, end + step, step):
                self._load(frame, interactive=False)
                found: dict[int, np.ndarray] = {}
                for seed, state in trackers:
                    if (frame - seed) * step > 0:
                        found.update(self._advance(state, frame, step))
                self.held = sorted({f for _, state in trackers for kept in state['output_dict'].values() for f in kept})
                yield frame, found if (frame - start) * step >= 0 else None
        finally:
            self.held = []

    def _seeded(self, frame: int, masks: dict[int, np.ndarray]) -> dict:
        import torch
        self._load(frame, interactive=True)
        state = self.tracker.init_state(cached_features=self.features, video_height=self.state['orig_height'],
                                        video_width=self.state['orig_width'], num_frames=self.state['num_frames'],
                                        offload_state_to_cpu=False)  # stays small, see _advance
        self.tracker.add_new_masks(state, frame, list(masks), torch.from_numpy(np.stack(list(masks.values()))))
        self.tracker.propagate_in_video_preflight(state, run_mem_encoder=True)
        return state

    def _advance(self, state: dict, frame: int, step: int) -> dict[int, np.ndarray]:
        for _, ids, low_res, _, _ in self.tracker.propagate_in_video(
                state, start_frame_idx=frame, max_frame_num_to_track=0, reverse=step < 0, tqdm_disable=True, run_mem_encoder=True):
            masks = {int(i): mask for i, mask in zip(ids, self._masks(low_res)) if mask.any()}
        for outputs in (state['output_dict'], *state['output_dict_per_obj'].values()):
            outputs['non_cond_frame_outputs'].pop(frame - step * MEMORY_FRAMES, None)
        return masks

    def _masks(self, low_res: Any) -> list[np.ndarray]:
        import torch.nn.functional as F
        size = (self.state['orig_height'], self.state['orig_width'])
        return [_without_specks(mask) for part in low_res.to(self.model.device).split(16)
                for mask in F.interpolate(part.float(), size=size, mode='bilinear', align_corners=False)[:, 0].gt(0).cpu().numpy()]


def _inner_point(mask: np.ndarray, away_from: list[dict]) -> dict:
    """The point deepest inside the mask, with the given points taken as its outside."""
    inside = np.pad(mask.astype(np.uint8), 1)
    for p in away_from:
        cv2.circle(inside, (int(p['x']) + 1, int(p['y']) + 1), 2, 0, -1)
    y, x = np.unravel_index(int(cv2.distanceTransform(inside, cv2.DIST_L2, 5).argmax()), inside.shape)
    return {'x': float(x) - 1, 'y': float(y) - 1, 'label': 1}


def _without_specks(mask: np.ndarray) -> np.ndarray:
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return mask
    keep = stats[:, cv2.CC_STAT_AREA] >= SPECK_SHARE * stats[1:, cv2.CC_STAT_AREA].max()
    keep[0] = False
    return keep[parts]
