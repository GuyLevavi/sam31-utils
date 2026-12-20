"""Opt-in CPU integration test against the real sam3 code (random weights, no checkpoint, no GPU).

    SAM3_INTEGRATION=1 python -m pytest -q pipeline/tests/test_sam3_integration.py

Needs: sam3 importable (pip install -e <sam3 checkout> or PYTHONPATH), torch (CPU is fine), triton, setuptools<81
(sam3 imports pkg_resources), hydra-core, submitit, fvcore, torchmetrics, opencv, ffmpeg; ~10 GB RAM and ~8 GB of
/tmp for two 3.5 GB checkpoints. It checks what the GPU pod would otherwise find out after hours:

1. sam3_ft_prep.py --config writes a config that sam3's hydra setup composes, with our dataset, checkpoint,
   1 GPU, checkpoints on and a frozen backbone, and the training dataset yields a Datapoint from our COCO folder;
2. the image model initialised from a 3.1 checkpoint misses only the 4th neck conv;
3. merge_detector_ckpt.py output loads into the 3.1 predictor: detector tensors follow training, tracker untouched.
Last run: sam3 @ 31cb7e6, torch 2.15 CPU, all three pass.
"""
import gc
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
RUN = os.environ.get("SAM3_INTEGRATION") == "1"


@unittest.skipUnless(RUN, "set SAM3_INTEGRATION=1")
class Sam3Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path[:0] = [str(HERE), str(PIPE)]
        import cpu_shim
        cpu_shim.install()
        import importlib
        import pkgutil
        import sam3
        for m in pkgutil.walk_packages(sam3.__path__, "sam3."):
            try:
                importlib.import_module(m.name)
            except Exception:
                pass
        cpu_shim.proxy_sam3_modules()
        import sam3.model_builder as mb
        mb.download_ckpt_from_hf = lambda *a, **k: None
        cls.mb = mb
        cls.tmp = Path(tempfile.mkdtemp())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_1_config_composes(self):
        import sam3_ft_prep
        t = self.tmp
        for cam in ("camA", "camB"):
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "1",
                            "-pix_fmt", "yuv420p", str(t / f"{cam}.mp4")], check=True)
        (t / "gt.csv").write_text("video,frame,cls,x1,y1,x2,y2\ncamA,0,person,10,10,60,80\n"
                                  "camA,5,person,12,10,62,80\ncamB,0,person,5,5,40,40\n")
        sam3_ft_prep.main(["--gt", str(t / "gt.csv"), "--root", str(t / "root"), "--name", "itest",
                           "--video-dir", str(t), "--val-videos", "camB", "--config",
                           "--checkpoint", str(t / "init.pt"), "--freeze-backbone"])
        from hydra import compose, initialize_config_module
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate
        GlobalHydra.instance().clear()
        initialize_config_module("sam3.train", version_base="1.2")
        cfg = compose(config_name="configs/custom/sam3_ft_itest.yaml")
        c = cfg.trainer
        self.assertEqual(c.model.checkpoint_path, str((t / "init.pt").resolve()))
        self.assertFalse(c.model.load_from_HF)
        self.assertEqual((cfg.launcher.gpus_per_node, cfg.submitit.use_cluster, c.skip_saving_ckpts), (1, False, False))
        self.assertEqual(float(cfg.scratch.lr_vision_backbone), 0.0)
        self.assertTrue(c.data.train.dataset.ann_file.endswith("itest/train/_annotations.coco.json"))
        ds = instantiate(c.data.train.dataset, _convert_="all")
        self.assertEqual(len(ds), 2)
        self.assertEqual(type(ds[0]).__name__, "Datapoint")
        (Path(sam3_ft_prep.find_template()).parent.parent / "custom" / "sam3_ft_itest.yaml").unlink()

    def test_2_init_and_merge_roundtrip(self):
        import torch
        mb, t = self.mb, self.tmp
        full = mb.build_sam3_multiplex_video_predictor(checkpoint_path=None, use_fa3=False).model
        sd = {k: v.clone() for k, v in full.state_dict().items()}
        del full
        gc.collect()
        torch.save({"model": sd}, t / "base.pt")
        tk = next(k for k in sd if k.startswith("tracker.") and k.endswith("weight"))
        tracker_ref = sd[tk].clone()
        del sd
        gc.collect()

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            img = mb.build_sam3_image_model(device="cpu", checkpoint_path=str(t / "base.pt"), load_from_HF=False)
        printed = buf.getvalue()
        self.assertIn("convs.3", printed)                      # the only missing keys: the 4th neck level
        self.assertNotIn("transformer.", printed)
        with torch.no_grad():
            for p in img.parameters():
                p.add_(1.0)
        isd = {k: v.clone() for k, v in img.state_dict().items()}
        dk = next(k for k in isd if k.startswith("transformer") and k.endswith("weight"))
        det_ref = isd[dk].clone()
        torch.save({"model": isd}, t / "trained.pt")
        del img, isd
        gc.collect()

        r = subprocess.run([sys.executable, str(PIPE / "merge_detector_ckpt.py"), "--base", str(t / "base.pt"),
                            "--trained", str(t / "trained.pt"), "--out", str(t / "merged.pt")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("replaced 1130", r.stdout)
        (t / "trained.pt").unlink()
        (t / "base.pt").unlink()
        fresh = mb.build_sam3_multiplex_video_predictor(checkpoint_path=str(t / "merged.pt"), use_fa3=False).model
        fsd = fresh.state_dict()
        self.assertTrue(torch.equal(fsd["detector." + dk], det_ref))
        self.assertTrue(torch.equal(fsd[tk], tracker_ref))


if __name__ == "__main__":
    unittest.main()
