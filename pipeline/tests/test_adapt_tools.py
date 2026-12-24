"""CPU tests for gt_io, eval_pseudo, sam3_ft_prep and merge_detector_ckpt (no GPU, no SAM weights).

    python -m pytest pipeline/tests/test_adapt_tools.py      (or: python pipeline/tests/test_adapt_tools.py)
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_pseudo  # noqa: E402
import gt_io  # noqa: E402
import merge_detector_ckpt as mdc  # noqa: E402
import sam3_ft_prep  # noqa: E402

W, H = 320, 240


def write_run(d, video, recs):
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"args": {"video": str(video)}}))
    (d / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def nbox(x1, y1, x2, y2):
    return [x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H]


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        # GT: frames 0,10,20 labeled; frame 30 labeled empty; person 60x60 (medium), car 10x10 (tiny)
        rows = ["video,frame,cls,x1,y1,x2,y2"]
        for f in (0, 10, 20):
            rows += [f"/v/camA.mp4,{f},person,100,100,160,160", f"/v/camA.mp4,{f},car,10,10,20,20"]
        rows += ["/v/camA.mp4,30,,,,,"]
        (self.tmp / "gt.csv").write_text("\n".join(rows) + "\n")
        recs = []
        for f in range(0, 40):
            ids, cls, p, box, sus = [1], ["pedestrian"], [0.9], [nbox(102, 101, 161, 158)], [False]
            if f in (0, 10):                      # car found on two of three labeled frames
                ids.append(2); cls.append("car"); p.append(0.6); box.append(nbox(10, 10, 20, 21)); sus.append(False)
            if f == 30:                           # false positive on the empty labeled frame
                ids.append(3); cls.append("car"); p.append(0.95); box.append(nbox(200, 200, 230, 230)); sus.append(f == 30)
            recs.append(dict(f=f, ids=ids, cls=cls, p=p, box=box, suspect=sus, shot=0, mod="ir"))
        write_run(self.tmp / "run", "/v/camA.mp4", recs)

    def run_eval(self, *extra):
        return eval_pseudo.main(["--gt", str(self.tmp / "gt.csv"), "--runs", str(self.tmp / "run"),
                                 "--map", "pedestrian:person", "--size", f"{W}x{H}", *extra])

    def test_metrics(self):
        r = self.run_eval()
        self.assertEqual(r["frames_scored"], 4)
        person = r["classes"]["person"]["all"]
        self.assertEqual((person["n_gt"], person["n_pred"]), (3, 4))   # the person on empty frame 30 is an FP
        car = r["classes"]["car"]
        # preds: FP@0.95 (frame 30), TP@0.6 x2 -> P/R curve: (0,0) (0.5,1/3) (0.667,2/3)
        self.assertEqual(car["all"]["n_gt"], 3)
        self.assertAlmostEqual(car["all"]["ap50"], 2 / 3 * (2 / 3), places=4)
        self.assertEqual(car["all"]["recall@P0.9"], 0.0)
        self.assertEqual(car["size"]["tiny"]["n_gt"], 3)
        self.assertEqual(car["size"]["small"]["n_pred"], 1)       # the 30x30 FP lands in its own bucket
        self.assertEqual(car["modality"]["ir"]["n_gt"], 3)
        self.assertEqual(person["op"]["precision"], 0.75)

    def test_filters(self):
        car = self.run_eval("--skip-suspect")["classes"]["car"]["all"]
        self.assertAlmostEqual(car["ap50"], 2 / 3, places=4)       # FP removed
        car = self.run_eval("--min-track-len", "3")["classes"]["car"]["all"]
        self.assertEqual(car["n_pred"], 0)                          # car tracks are 2 and 1 frames long

    def test_labeler_export_gt(self):
        coco = {"videos": [{"id": "v1", "name": "camA", "file_name": "/v/camA.mp4", "width": W, "height": H}],
                "annotations": [{"video_id": "v1", "frame_index": 0, "category": "person", "bbox": [100, 100, 160, 160],
                                 "bbox_format": "xyxy"},
                                {"video_id": "v1", "frame_index": 10, "bbox": [100, 100, 160, 160]}]}
        (self.tmp / "coco_video.json").write_text(json.dumps(coco))
        recs, meta, labeled = gt_io.load_gt(self.tmp / "coco_video.json", "person")
        self.assertEqual(labeled["camA"], {0, 10})
        self.assertEqual(meta["camA"]["path"], "/v/camA.mp4")
        self.assertEqual({r["cls"] for r in recs}, {"person"})


class MergeTests(unittest.TestCase):
    def test_merge(self):
        z = lambda *s: np.zeros(s)  # noqa: E731
        base = {"detector.backbone.w": z(4, 4), "detector.transformer.w": z(2), "detector.extra": z(1), "tracker.w": z(3)}
        trained = {"backbone.w": np.ones((4, 4)), "transformer.w": np.ones(3), "new.head": np.ones(1)}
        merged, rep = mdc.merge(base, trained)
        self.assertEqual(rep["replaced"], 1)
        self.assertEqual(rep["missing_in_base"], ["new.head"])
        self.assertEqual(rep["shape_mismatch"][0][0], "transformer.w")
        self.assertTrue((merged["detector.backbone.w"] == 1).all())
        self.assertIs(merged["tracker.w"], base["tracker.w"])
        merged, rep = mdc.merge(base, trained, skip_prefixes=("backbone.",))
        self.assertEqual((rep["replaced"], rep["skipped_prefix"]), (0, 1))
        remapped, did = mdc.remap_base({"sam3_model.a": 1, "sam2_predictor.b": 2})
        self.assertTrue(did)
        self.assertEqual(set(remapped), {"detector.a", "tracker.b"})
        self.assertEqual(set(mdc.strip_prefix({"model": {"module.x": 1}})), {"x"})


TEMPLATE = """# @package _global_
paths:
  roboflow_vl_100_root: <YOUR_DATASET_DIR>
  experiment_log_dir: <YOUR EXPERIMENET LOG_DIR>
  bpe_path: <BPE_PATH> # comment
roboflow_train:
  num_images: 100 # Note
  supercategory: ${all_roboflow_supercategories.${string:${submitit.job_array.task_index}}}
scratch:
  num_train_workers: 10
  lr_vision_backbone: ${times:2.5e-4,${scratch.lr_scale}}
trainer:
  skip_saving_ckpts: true
  max_epochs: 20
  model:
    _target_: sam3.model_builder.build_sam3_image_model
    bpe_path: ${paths.bpe_path}
launcher:
  gpus_per_node: 2
submitit:
  use_cluster: True
"""


class FtPrepTests(unittest.TestCase):
    def test_config(self):
        opts = dict(root="/d", name="ir_v1", bpe="/b.gz", gpus=1, epochs=5, workers=4, checkpoint="/m/sam3.1.pt",
                    log_dir="/l", freeze_backbone=True)
        text, missing = sam3_ft_prep.make_config(TEMPLATE, opts)
        self.assertEqual(missing, [])
        for want in ("roboflow_vl_100_root: /d", "experiment_log_dir: /l", "bpe_path: /b.gz # comment",
                     "supercategory: ir_v1", "num_images: null", "skip_saving_ckpts: false", "max_epochs: 5",
                     "gpus_per_node: 1", "use_cluster: False", "lr_vision_backbone: 0.0",
                     "    checkpoint_path: /m/sam3.1.pt\n    load_from_HF: false\n", "num_train_workers: 4"):
            self.assertIn(want, text)
        _, missing = sam3_ft_prep.make_config("paths: {}\n", opts)
        self.assertTrue(missing)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_dataset(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for cam in ("camA", "camB"):
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate=10",
                            "-t", "3", "-pix_fmt", "yuv420p", str(tmp / f"{cam}.mp4")], check=True)
        rows = ["video,frame,cls,x1,y1,x2,y2"]
        for cam in ("camA", "camB"):
            for f in (0, 5, 10, 15):
                rows.append(f"{cam},{f},pedestrian,10,20,50,80")
            rows.append(f"{cam},20,,,,,")
        (tmp / "gt.csv").write_text("\n".join(rows) + "\n")
        sam3_ft_prep.main(["--gt", str(tmp / "gt.csv"), "--root", str(tmp / "ds"), "--name", "ir",
                           "--map", "pedestrian:person", "--video-dir", str(tmp), "--val-videos", "camB", "--stride", "2"])
        tr = json.loads((tmp / "ds/ir/train/_annotations.coco.json").read_text())
        va = json.loads((tmp / "ds/ir/valid/_annotations.coco.json").read_text())
        self.assertEqual([i["frame"] for i in tr["images"]], [0, 10, 20])     # stride 2 over 0,5,10,15,20
        self.assertEqual({i["video"] for i in va["images"]}, {"camB"})
        self.assertEqual(tr["categories"], [{"id": 1, "name": "person", "supercategory": "ir"}])
        self.assertEqual(tr["annotations"][0]["bbox"], [10.0, 20.0, 40.0, 60.0])
        self.assertEqual(len(tr["annotations"]), 2)                         # frame 20 is a negative image
        self.assertTrue((tmp / "ds/ir/train" / tr["images"][0]["file_name"]).exists())
        self.assertTrue((tmp / "ds/ir/test/_annotations.coco.json").is_symlink())


if __name__ == "__main__":
    unittest.main()
