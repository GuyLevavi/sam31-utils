"""
sam31_multitext.py - several text concepts in ONE SAM 3.1 video session.

The official SAM 3.1 video model tracks one text concept per session. Its image
detector can already score several prompts per frame, and the 3.1 tracker doesn't
care what class an object is, but the video glue assumes one prompt. This module
patches ONE predictor instance at runtime (no fork, official weights and
heuristics unchanged) so that:

  1. Detection: each frame is queried with all P prompts in one batched detector
     pass. The image backbone runs once per frame (unique image ids), NMS stays
     per prompt, and the outputs are flattened to (1, P*200) detections.
  2. Every detection carries its prompt index ("cls").
  3. Det<->track association is class-aware. Hotstart duplicate removal,
     reconditioning and masklet confirmation all derive from that association,
     so they only ever pair objects of the same class.
  4. The pixel-wise "area shrinkage" suppression before memory encoding and the
     occlusion-based overlap suppression run per class, so nested objects of
     different classes (person / backpack, car / wheel) don't kill each other.
  5. tracker_metadata["obj_id_to_cls"] maps each object id to its prompt index.

All objects of all classes share the 3.1 multiplex buckets (16 per bucket).

Usage
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    import sam31_multitext as mt

    pred = build_sam3_multiplex_video_predictor(max_num_objects=64)
    mt.enable_multitext(pred)                       # once per predictor
    sid = pred.handle_request(dict(type="start_session", resource_path=...))["session_id"]
    mt.set_text_prompts(pred, sid, ["person", "dog", "bicycle"])   # instead of add_prompt
    for r in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
        classes = mt.object_classes(pred, sid)      # {obj_id: prompt_index}

Limits
  - Text prompts only (no exemplar boxes / clicks in multi-text mode).
  - Detector activations grow with P: frames per detector batch default to
    max(1, 16 // P) (see enable_multitext(frames_per_det_batch=...)).
  - max_num_objects is shared across all classes.
  - Built against facebookresearch/sam3 main of 2026-11-17. The patch checks the
    functions it wraps and raises if they are missing.
"""

import dataclasses
import inspect

import numpy as np
import torch

import sam3.model.sam3_multiplex_base as _mb
from sam3.model.sam3_multiplex_detector_utils import nms_masks
from sam3.perflib.masks_ops import mask_iou
from sam3.train.masks_ops import mask_iom

# per-call context: set by the planning wrapper, read by the association function
_CTX = {"det_cls": None, "trk_cls": None}
_ORIG_ASSOC = _mb._associate_det_trk_compilable

# number of fixed entries the official input batch keeps in find_text_batch:
# ["<text>", "visual", "geometric"]; extra prompts are appended after them
_FIXED_TEXTS = 3


# --------------------------------------------------------------------------- association
def _class_aware_associate(det_masks, det_scores, det_keep, trk_masks, new_det_thresh,
                           iou_threshold_trk, iou_threshold, HIGH_CONF_THRESH,
                           use_iom_recondition, o2o_matching_masklets_enable,
                           iom_thresh_recondition, iou_thresh_recondition):
    """Same as sam3_video_base._associate_det_trk_compilable, except that IoU/IoM between
    a detection and a track of a different class is forced to 0."""
    det_cls, trk_cls = _CTX["det_cls"], _CTX["trk_cls"]
    if det_cls is None or trk_cls is None or det_cls.numel() != det_masks.size(0):
        return _ORIG_ASSOC(det_masks, det_scores, det_keep, trk_masks, new_det_thresh,
                           iou_threshold_trk, iou_threshold, HIGH_CONF_THRESH,
                           use_iom_recondition, o2o_matching_masklets_enable,
                           iom_thresh_recondition, iou_thresh_recondition)
    assert not o2o_matching_masklets_enable, "o2o matching is disabled upstream too"

    M = trk_masks.size(0)  # padded to max_num_objects upstream
    trk_cls = trk_cls.to(det_cls.device)
    if trk_cls.numel() < M:
        pad = torch.full((M - trk_cls.numel(),), -1, dtype=trk_cls.dtype, device=trk_cls.device)
        trk_cls = torch.cat([trk_cls, pad])
    same_cls = det_cls[:, None] == trk_cls[None, :M]

    det_masks_binary = det_masks > 0
    det_masks_binary[~det_keep] = 0
    trk_masks_binary = trk_masks > 0
    if use_iom_recondition:
        metric = mask_iom(det_masks_binary, trk_masks_binary)
    else:
        metric = mask_iou(det_masks_binary, trk_masks_binary)
    metric = torch.where(same_cls, metric, torch.zeros_like(metric))   # <- the only change

    trk_is_matched = (metric >= iou_threshold_trk).any(dim=0)
    trk_is_nonempty = trk_masks_binary.any(dim=(1, 2))
    trk_is_unmatched = torch.logical_and(trk_is_nonempty, ~trk_is_matched)
    is_new_det = torch.logical_and(
        torch.logical_and(det_scores >= new_det_thresh, det_keep),
        torch.logical_not(torch.any(metric >= iou_threshold, dim=1)))
    thr = iom_thresh_recondition if use_iom_recondition else iou_thresh_recondition
    det_many = (metric >= thr).sum(dim=1) > 1
    trk_many = (metric >= thr).sum(dim=0) > 1
    metric = torch.where(trk_many.unsqueeze(0), torch.zeros_like(metric), metric)
    metric = torch.where(det_many.unsqueeze(1), torch.zeros_like(metric), metric)
    det_to_max_iou_trk_idx = torch.argmax(metric, dim=1)
    det_is_high_conf = ((det_scores >= HIGH_CONF_THRESH) & det_keep) & ~is_new_det
    det_is_high_iou = torch.amax(metric, dim=1) >= thr
    im_mask = metric >= iou_threshold
    return (trk_is_unmatched, trk_is_nonempty, is_new_det, det_to_max_iou_trk_idx,
            det_is_high_conf, det_is_high_iou, det_keep, im_mask)


# --------------------------------------------------------------------------- helpers
def _cls_vector(obj_ids, cls_map, device):
    ids = np.asarray(obj_ids).reshape(-1).tolist()
    return torch.tensor([cls_map.get(int(o), -1) for o in ids], dtype=torch.long, device=device)


def _per_class(fn, cls, n, masks, *aligned, **kw):
    """Run `fn(masks[idx], *[a[idx]], **kw)` per class and stitch the results back."""
    out = None
    for c in torch.unique(cls).tolist():
        idx = (cls == c).nonzero(as_tuple=True)[0]
        args = [a[idx.cpu().numpy()] if isinstance(a, np.ndarray) else a[idx] for a in aligned]
        res = fn(masks[idx], *args, **kw)
        if out is None:
            out = torch.empty((n,) + tuple(res.shape[1:]), dtype=res.dtype, device=res.device)
        out[idx] = res
    return out


def _bind(fn, args, kwargs):
    b = inspect.signature(fn).bind(*args, **kwargs)
    b.apply_defaults()
    return b.arguments


# --------------------------------------------------------------------------- patch
def enable_multitext(pred, frames_per_det_batch=None):
    """Patch the predictor's model in place. Safe to call once; single-prompt sessions
    keep working (P=1 takes the original code paths)."""
    model = pred.model
    det = model.detector
    if getattr(model, "_mt_enabled", False):
        return pred
    for obj, name in [(det, "_process_grounding_chunk_batched"), (det, "_batch_find_inputs"),
                      (det, "_batch_geometric_prompts_from_list"), (det, "forward_grounding"),
                      (model, "run_backbone_and_detection"), (model, "run_tracker_update_planning_phase"),
                      (model, "_tracker_update_memories"),
                      (model, "_get_objects_to_suppress_based_on_most_recently_occluded")]:
        if not hasattr(obj, name):
            raise RuntimeError(f"sam3 version mismatch: {type(obj).__name__}.{name} not found")
    if not getattr(model, "use_batched_grounding", False):
        raise RuntimeError("multi-text needs use_batched_grounding=True (the 3.1 builder default)")

    model._mt_P, model._mt_text_ids = 1, [0]
    model._mt_base_batch = model.batched_grounding_batch_size
    model._mt_frames_per_batch = frames_per_det_batch

    # 1) detector: P prompts per frame in one forward_grounding call
    orig_chunk = det._process_grounding_chunk_batched

    def chunk_multi(backbone_out, find_inputs, chunk_start, chunk_end, run_nms, nms_prob_thresh,
                    nms_iou_thresh, nms_use_iom, feature_cache, return_sam2_backbone_feats):
        P, tids = model._mt_P, model._mt_text_ids
        if P == 1:
            return orig_chunk(backbone_out=backbone_out, find_inputs=find_inputs,
                              chunk_start=chunk_start, chunk_end=chunk_end, run_nms=run_nms,
                              nms_prob_thresh=nms_prob_thresh, nms_iou_thresh=nms_iou_thresh,
                              nms_use_iom=nms_use_iom, feature_cache=feature_cache,
                              return_sam2_backbone_feats=return_sam2_backbone_feats)
        n = chunk_end - chunk_start
        base = det._batch_find_inputs(find_inputs, chunk_start, chunk_end)   # n queries

        def tile(x):
            return None if x is None else torch.cat([x] * P, dim=0)

        fi = dataclasses.replace(
            base,
            img_ids=tile(base.img_ids),                                       # prompt-major
            img_ids_np=np.concatenate([base.img_ids_np] * P, axis=0),
            text_ids=torch.cat([torch.full_like(base.text_ids, t) for t in tids], dim=0),
            input_boxes=tile(base.input_boxes), input_boxes_mask=tile(base.input_boxes_mask),
            input_boxes_label=tile(base.input_boxes_label),
            input_points=tile(base.input_points), input_points_mask=tile(base.input_points_mask),
            input_boxes_before_embed=tile(base.input_boxes_before_embed),
            input_points_before_embed=tile(base.input_points_before_embed),
        )
        geo = [det._get_geo_prompt_from_find_input(find_inputs[i % len(find_inputs)])
               for i in range(chunk_start, chunk_end)]
        geo = det._batch_geometric_prompts_from_list(geo * P)

        with torch.profiler.record_function("multitext.forward_grounding"):
            out = det.forward_grounding(backbone_out=backbone_out, find_input=fi, find_target=None,
                                        geometric_prompt=geo, feature_cache=feature_cache)
        if run_nms:   # per (prompt, frame) row, exactly like upstream
            probs = out["pred_logits"].squeeze(-1).sigmoid()
            keep = nms_masks(pred_probs=probs, pred_masks=out["pred_masks"],
                             prob_threshold=nms_prob_thresh, iou_threshold=nms_iou_thresh,
                             nms_use_iom=nms_use_iom,
                             do_compile=getattr(det, "compile_model", False),
                             running_in_prod=getattr(det, "running_in_prod", False))
            out["pred_logits"][:, :, 0] -= 1e4 * (~keep).float()
        if return_sam2_backbone_feats and "prev_encoder_out" in out:
            bb = out["prev_encoder_out"]["backbone_out"]          # per unique frame (n)
            if det.is_multiplex and "interactive" in bb:
                out["_interactive_backbone"] = bb["interactive"]
            if "sam2_backbone_out" in bb:
                out["_sam2_backbone"] = bb["sam2_backbone_out"]

        # (P*n, Q, ...) prompt-major -> (n, P*Q, ...) so each frame looks like one big query set
        skip = {"_interactive_backbone", "_sam2_backbone", "prev_encoder_out",
                "encoder_hidden_states", "aux_outputs"}
        for k, v in list(out.items()):
            if k in skip or not isinstance(v, torch.Tensor) or v.dim() == 0 or v.shape[0] != P * n:
                continue
            v = v.reshape(P, n, *v.shape[1:]).transpose(0, 1)
            out[k] = v.reshape(n, P * v.shape[2], *v.shape[3:]) if v.dim() >= 3 else v.reshape(n, P)
        out["_chunk_size"] = n
        return out

    det._process_grounding_chunk_batched = chunk_multi

    # 2) tag detections with their prompt index (det_out is re-sorted later; the tag follows)
    orig_rbd = model.run_backbone_and_detection

    def rbd_multi(*args, **kwargs):
        P = model._mt_P
        if P > 1:
            # upstream turns batched grounding off for add_prompt and _prepare_backbone_feats;
            # the multi-prompt detector lives on the batched path, so force it on
            a = _bind(orig_rbd, args, kwargs)
            a["use_batched_grounding"] = True
            a["batched_grounding_batch_size"] = model.batched_grounding_batch_size
            args, kwargs = (), dict(a)
        det_out, pos = orig_rbd(*args, **kwargs)
        if P > 1:
            PQ = det_out["scores"].shape[-1]
            assert PQ % P == 0, f"expected P*Q detections, got {PQ} for P={P}"
            cls = torch.arange(P, device=pos.device).repeat_interleave(PQ // P)
            det_out["cls"] = cls.expand(det_out["scores"].shape[0], -1)
        return det_out, pos

    model.run_backbone_and_detection = rbd_multi

    # 3) planning: class-aware association + record classes of new objects
    orig_plan = model.run_tracker_update_planning_phase

    def plan_multi(*args, **kwargs):
        a = _bind(orig_plan, args, kwargs)
        det_out, prev = a["det_out"], a["tracker_metadata_prev"]
        if "cls" not in det_out:
            return orig_plan(*args, **kwargs)
        cls_map = prev.get("obj_id_to_cls", {})
        _CTX["det_cls"] = det_out["cls"]
        _CTX["trk_cls"] = _cls_vector(prev["obj_ids_all_gpu"], cls_map, det_out["cls"].device)
        try:
            plan, meta_new = orig_plan(*args, **kwargs)
        finally:
            _CTX["det_cls"] = _CTX["trk_cls"] = None
        new_map = dict(cls_map)
        new_ids, fa = plan["new_det_obj_ids"], plan["new_det_fa_inds"]
        if len(new_ids):
            det_cls_np = det_out["cls"].cpu().numpy()
            new_map.update({int(o): int(det_cls_np[i]) for o, i in zip(new_ids, fa)})
        meta_new["obj_id_to_cls"] = new_map
        return plan, meta_new

    model.run_tracker_update_planning_phase = plan_multi
    _mb._associate_det_trk_compilable = _class_aware_associate

    # 4a) per-class pixel-wise area-shrinkage suppression before memory encoding
    tracker = model.tracker
    orig_shrink = tracker._suppress_object_pw_area_shrinkage
    shrink_ctx = {"cls": None}

    def shrink_multi(pred_masks):
        cls = shrink_ctx["cls"]
        if cls is None or cls.numel() != pred_masks.size(0) or torch.unique(cls).numel() <= 1:
            return orig_shrink(pred_masks)
        return _per_class(orig_shrink, cls.to(pred_masks.device), pred_masks.size(0), pred_masks)

    tracker._suppress_object_pw_area_shrinkage = shrink_multi
    orig_update_mem = model._tracker_update_memories

    def update_mem_multi(*args, **kwargs):
        a = _bind(orig_update_mem, args, kwargs)
        meta, masks = a["tracker_metadata"], a["low_res_masks"]
        cls_map = meta.get("obj_id_to_cls") if isinstance(meta, dict) else None
        if cls_map and masks is not None and len(meta["obj_ids_all_gpu"]) == masks.size(0):
            shrink_ctx["cls"] = _cls_vector(meta["obj_ids_all_gpu"], cls_map, masks.device)
        try:
            return orig_update_mem(*args, **kwargs)
        finally:
            shrink_ctx["cls"] = None

    model._tracker_update_memories = update_mem_multi

    # 4b) per-class occlusion-based overlap suppression
    orig_occl = model._get_objects_to_suppress_based_on_most_recently_occluded
    plan_ctx = {"cls_map": None}

    def occl_multi(binary_low_res_masks, last_occluded, obj_ids, frame_idx=None, reverse=False):
        cls_map = plan_ctx["cls_map"]
        if not cls_map or len(obj_ids) <= 1:
            return orig_occl(binary_low_res_masks, last_occluded, obj_ids, frame_idx, reverse)
        cls = _cls_vector(obj_ids, cls_map, binary_low_res_masks.device)
        if torch.unique(cls).numel() <= 1:
            return orig_occl(binary_low_res_masks, last_occluded, obj_ids, frame_idx, reverse)
        obj_ids = np.asarray(obj_ids)
        return _per_class(
            lambda m, lo, ids: orig_occl(m, lo, ids, frame_idx, reverse),
            cls, binary_low_res_masks.size(0), binary_low_res_masks, last_occluded, obj_ids)

    model._get_objects_to_suppress_based_on_most_recently_occluded = occl_multi

    # the occlusion step runs inside planning, after _CTX is set: expose the class map there too
    def plan_multi_outer(*args, **kwargs):
        a = _bind(orig_plan, args, kwargs)
        plan_ctx["cls_map"] = a["tracker_metadata_prev"].get("obj_id_to_cls")
        try:
            return plan_multi(*args, **kwargs)
        finally:
            plan_ctx["cls_map"] = None

    model.run_tracker_update_planning_phase = plan_multi_outer
    model._mt_enabled = True
    return pred


# --------------------------------------------------------------------------- session API
def set_text_prompts(pred, session_id, prompts, frame_index=0):
    """Replace add_prompt(text=...) for one or more prompts. Resets the session's tracking
    state (like any text prompt does) and runs detection on `frame_index`."""
    prompts = [p.strip() for p in prompts if p and p.strip()]
    if not prompts:
        raise ValueError("no prompts")
    if len(set(prompts)) != len(prompts):
        raise ValueError(f"duplicate prompts: {prompts}")
    model = pred.model
    if not getattr(model, "_mt_enabled", False):
        raise RuntimeError("call enable_multitext(pred) first")
    state = pred._all_inference_states[session_id]["state"]
    texts = state["input_batch"].find_text_batch
    del texts[_FIXED_TEXTS:]
    texts.extend(prompts[1:])
    P = len(prompts)
    model._mt_P = P
    model._mt_text_ids = [model.TEXT_ID_FOR_TEXT] + list(range(_FIXED_TEXTS, _FIXED_TEXTS + P - 1))
    fpb = model._mt_frames_per_batch or max(1, model._mt_base_batch // P)
    model.batched_grounding_batch_size = fpb if P > 1 else model._mt_base_batch
    state["mt_prompts"] = list(prompts)
    # text features for every entry of find_text_batch are computed inside add_prompt
    return pred.handle_request(dict(type="add_prompt", session_id=session_id,
                                    frame_index=frame_index, text=prompts[0]))


def object_classes(pred, session_id):
    """{obj_id: prompt_index} for every object the session has created so far."""
    state = pred._all_inference_states[session_id]["state"]
    return dict(state.get("tracker_metadata", {}).get("obj_id_to_cls", {}))


def prompt_names(pred, session_id):
    return list(pred._all_inference_states[session_id]["state"].get("mt_prompts", []))
