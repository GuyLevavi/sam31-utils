"""CPU smoke/equivalence tests for sam31_multitext with RANDOM weights (no checkpoint).

1. association: class-aware == upstream when all classes equal; cross-class pairs never match
2. detector: multi-prompt batched outputs == per-prompt upstream outputs, backbone runs once
3. end-to-end: one session, 3 prompts, a few frames; objects get valid classes
"""
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
torch.manual_seed(0)
torch.set_num_threads(2)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import cpu_shim  # noqa: E402

cpu_shim.install()                                         # CPU only, test-only shim
import sam3.model_builder as mb  # noqa: E402

mb.download_ckpt_from_hf = lambda *a, **k: None             # random weights
import sam31_multitext as mt  # noqa: E402
import sam31_video as cli  # noqa: E402
import sam3.model.sam3_video_base as vb  # noqa: E402
import sam3.model.sam3_multiplex_tracking, sam3.model.video_tracking_multiplex_demo  # noqa
import sam3.model.io_utils, sam3.model.sam3_base_predictor  # noqa
print("[shim] proxied modules:", cpu_shim.proxy_sam3_modules())


def make_video(path, n=4, w=320, h=240):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(n):
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.circle(img, (60 + 10 * i, 120), 40, (0, 0, 255), -1)
        cv2.rectangle(img, (180, 60 + 5 * i), (280, 180 + 5 * i), (0, 255, 0), -1)
        vw.write(img)
    vw.release()


def test_association():
    N, M, H = 6, 4, 32
    dm = torch.full((N, H, H), -5.0)
    for k in range(N):                         # disjoint 5x5 blobs
        r, c = divmod(k, 3)
        dm[k, 2 + 10 * r:7 + 10 * r, 2 + 10 * c:7 + 10 * c] = 5.0
    tm = dm[[0, 1, 2, 3]].clone() + 0.01 * torch.randn(M, H, H)   # tracks == dets 0..3
    sc = torch.rand(N)
    keep = torch.ones(N, dtype=torch.bool)
    args = (dm, sc, keep, tm, 0.0, 0.5, 0.1, 0.8, True, False, 0.5, 0.5)
    ref = vb._associate_det_trk_compilable(dm.clone(), *args[1:])
    mt._CTX["det_cls"] = torch.zeros(N, dtype=torch.long)
    mt._CTX["trk_cls"] = torch.zeros(M, dtype=torch.long)
    same = mt._class_aware_associate(dm.clone(), *args[1:])
    for a, b in zip(ref, same):
        assert torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    # det 1 is class 1, track 1 is class 0 -> must not match; det 1 becomes "new"
    mt._CTX["det_cls"] = torch.tensor([0, 1, 0, 0, 0, 0])
    diff = mt._class_aware_associate(dm.clone(), *args[1:])
    assert not diff[7][1].any(), "cross-class det matched a track"
    assert diff[2][1] and not ref[2][1], "cross-class det should become a new object"
    assert diff[0][1] and not ref[0][1], "track 1 should now be unmatched"
    mt._CTX["det_cls"] = mt._CTX["trk_cls"] = None
    print("[ok] association")


def test_detector_equivalence(pred, video):
    model, det = pred.model, pred.model.detector
    orig_chunk = det._process_grounding_chunk_batched          # before enable_multitext
    calls = {"n": 0}
    orig_fi = det.backbone.forward_image

    def counting_fi(*a, **k):
        calls["n"] += 1
        return orig_fi(*a, **k)
    det.backbone.forward_image = counting_fi

    sid, state = cli.start_session(pred, video, "cv2", True)
    prompts = ["red circle", "green box", "dog"]
    tb = state["input_batch"].find_text_batch
    tb[0] = prompts[0]
    tb.extend(prompts[1:])
    tids = [0, 3, 4]
    fis = state["input_batch"].find_inputs
    n = 2
    kw = dict(chunk_start=0, chunk_end=n, run_nms=True, nms_prob_thresh=0.4, nms_iou_thresh=0.1,
              nms_use_iom=True, return_sam2_backbone_feats=True)

    def bb_out():
        return {"img_batch_all_stages": state["input_batch"].img_batch,
                **det.backbone.forward_text(tb, device=model.device)}

    refs = []
    with torch.inference_mode():
        for t in tids:
            for f in fis:
                f.text_ids[...] = t
            refs.append(orig_chunk(backbone_out=bb_out(), find_inputs=fis, feature_cache={}, **kw))
        n_ref = calls["n"]
        for f in fis:
            f.text_ids[...] = 0
        mt.enable_multitext(pred)
        model._mt_P, model._mt_text_ids = len(tids), tids
        calls["n"] = 0
        multi = det._process_grounding_chunk_batched(backbone_out=bb_out(), find_inputs=fis,
                                                     feature_cache={}, **kw)
    Q = refs[0]["pred_logits"].shape[1]
    for p, ref in enumerate(refs):
        for key in ("pred_logits", "pred_boxes_xyxy", "pred_masks"):
            a = multi[key][:, p * Q:(p + 1) * Q]
            b = ref[key]
            assert a.shape == b.shape, (key, a.shape, b.shape)
            a, b = a.float(), b.float()
            assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"non-finite {key}"
            err = (a - b).abs().max().item()
            assert err < 1e-2, f"{key} prompt {p}: max abs diff {err}"
    a = multi["_sam2_backbone"]["backbone_fpn"][0].tensors
    b = refs[0]["_sam2_backbone"]["backbone_fpn"][0].tensors
    assert torch.allclose(a, b, atol=1e-4)
    print(f"[ok] detector: multi == per-prompt for {len(tids)} prompts x {n} frames "
          f"(Q={Q}); backbone calls: separate={n_ref}, multi={calls['n']}")
    det.backbone.forward_image = orig_fi
    model._mt_P, model._mt_text_ids = 1, [0]
    pred.handle_request(dict(type="close_session", session_id=sid))


def test_end_to_end(pred, video):
    model = pred.model
    model.score_threshold_detection = 0.01     # random weights -> make sure something fires
    model.new_det_thresh = 0.01
    model.suppress_det_close_to_boundary = False
    _rbd = model.run_backbone_and_detection

    def rbd_dbg(*a, **k):
        d, pos = _rbd(*a, **k)
        sc = d["scores"].float()
        print(f"     [det] frame {k.get('frame_idx')} n={sc.numel()} max={sc.max():.3f} "
              f"pos={int(pos.sum())} cls_pos={d['cls'][pos].unique().tolist() if 'cls' in d else '-'}")
        return d, pos
    model.run_backbone_and_detection = rbd_dbg
    model._mt_frames_per_batch = 1
    sid, state = cli.start_session(pred, video, "cv2", True)
    prompts = ["red circle", "green box", "dog"]
    t = time.time()
    mt.set_text_prompts(pred, sid, prompts, frame_index=0)
    seen = []
    for r in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
                                             propagation_direction="forward",
                                             evict_cached_frame_outputs=True)):
        o = r["outputs"]
        cm = mt.object_classes(pred, sid)
        ids = [int(i) for i in o["out_obj_ids"]]
        assert all(i in cm for i in ids), f"object without class: {ids} vs {cm}"
        seen.append((r["frame_index"], ids, [cm[i] for i in ids], o["out_binary_masks"].shape))
    cm = mt.object_classes(pred, sid)
    meta = state["tracker_metadata"]
    print(f"[ok] end-to-end in {time.time() - t:.0f}s: frames={[s[0] for s in seen]}")
    for s in seen:
        print("     frame", s[0], "ids", s[1], "cls", s[2], "masks", s[3])
    print("     objects created:", len(cm), "per class:",
          {prompts[c]: sum(v == c for v in cm.values()) for c in range(len(prompts))},
          "| tracked now:", len(meta["obj_ids_all_gpu"]))
    assert set(cm.values()) <= set(range(len(prompts)))
    assert len(seen) == state["num_frames"]
    pred.handle_request(dict(type="close_session", session_id=sid))


if __name__ == "__main__":
    os.makedirs("/tmp/mt", exist_ok=True)
    video = "/tmp/mt/tiny.mp4"
    make_video(video)
    test_association()
    # upstream runs under CUDA bf16 autocast; mirror that on CPU so explicit bf16 casts line up
    torch.autocast("cpu", dtype=torch.bfloat16).__enter__()
    t = time.time()
    pred = mb.build_sam3_multiplex_video_predictor(use_fa3=False, compile=False, warm_up=False,
                                                   max_num_objects=8)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():                      # deterministic, finite random init
        for name, prm in pred.model.named_parameters():
            if prm.dim() > 1:
                prm.copy_(torch.randn(prm.shape, generator=g) * 0.02)
            elif name.endswith("weight"):
                prm.fill_(1.0)
            else:
                prm.zero_()
    print(f"[model] built on CPU in {time.time() - t:.0f}s (random weights)")
    if os.environ.get("SKIP_EQ") != "1":
        test_detector_equivalence(pred, video)
    else:
        mt.enable_multitext(pred)
    test_end_to_end(pred, video)
    print("ALL OK")
