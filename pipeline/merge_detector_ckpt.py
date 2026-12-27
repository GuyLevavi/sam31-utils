#!/usr/bin/env python3
"""
merge_detector_ckpt.py - put a fine-tuned SAM 3 image detector back into the SAM 3.1 multiplex checkpoint.

sam3_ft_prep.py + sam3/train/train.py fine-tune the *image* detector. Its state dict has no "detector." prefix
(backbone.*, transformer.*, ...). The SAM 3.1 video checkpoint keeps the same detector under "detector.*" next to
"tracker.*". This writes a new 3.1 checkpoint whose detector.* tensors come from the fine-tune and whose tracker
is untouched, for sam31_video.py --checkpoint / the labeler's SAM31_CHECKPOINT_PATH.

  python merge_detector_ckpt.py --base models/sam3.1_multiplex.pt \\
      --trained logs/ir_v1/checkpoints/checkpoint.pt --out models/sam3.1_ir_v1.pt

Checked on CPU against sam3 @ 31cb7e6 with random weights: 1130 of the image model's 1134 tensors land on a
same-shaped detector.* key of the 3.1 model. The other 4 (backbone.vision_backbone.convs.3, a neck level the video
detector does not have) are reported as "not in base" and dropped; the 3.1 model's extra RoPE buffers stay as they are.

It refuses to write when fewer than --min-match of the trained tensors find a same-shaped detector.* key
(wrong checkpoint pair), and lists what was skipped. Keys only in the base (e.g. multiplex-specific heads) stay.
If the vision backbone was trained (no --freeze-backbone), the tracker now sees different features: expect
to re-check tracking quality, or pass --skip-prefix backbone.vision_backbone to keep the original backbone.
"""
import argparse
import sys


def strip_prefix(sd):
    """Trainer checkpoints may wrap the model ('model' key) and/or carry a DDP 'module.' prefix."""
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


def remap_base(base):
    """Old internal naming -> OSS naming, as build_sam3_multiplex_video_predictor does."""
    if not any(k.startswith(("sam3_model.", "sam2_predictor.")) for k in base):
        return base, False
    out = {}
    for k, v in base.items():
        if k.startswith("sam3_model."):
            k = "detector." + k[len("sam3_model."):]
        elif k.startswith("sam2_predictor."):
            k = "tracker." + k[len("sam2_predictor."):]
        out[k] = v
    return out, True


def merge(base, trained, skip_prefixes=(), shape=lambda t: tuple(t.shape)):
    """-> (merged dict, report). Pure dict logic so it can be tested without torch."""
    merged = dict(base)
    rep = dict(replaced=0, skipped_prefix=0, missing_in_base=[], shape_mismatch=[], trained=len(trained))
    for k, v in trained.items():
        if k.startswith("detector."):
            k = k[len("detector."):]
        if any(k.startswith(p) for p in skip_prefixes):
            rep["skipped_prefix"] += 1
            continue
        bk = "detector." + k
        if bk not in base:
            rep["missing_in_base"].append(k)
            continue
        if shape(base[bk]) != shape(v):
            rep["shape_mismatch"].append((k, shape(base[bk]), shape(v)))
            continue
        merged[bk] = v
        rep["replaced"] += 1
    considered = rep["trained"] - rep["skipped_prefix"]
    rep["match_frac"] = rep["replaced"] / considered if considered else 0.0
    return merged, rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="SAM 3.1 multiplex checkpoint (.pt)")
    p.add_argument("--trained", help="fine-tuned image-model checkpoint from sam3/train")
    p.add_argument("--remap-only", action="store_true",
                   help="just write --base with OSS key names (detector./tracker.), e.g. as the fine-tune's init "
                        "checkpoint: the image model only loads detector.* keys and does no remapping itself")
    p.add_argument("--out", required=True)
    p.add_argument("--skip-prefix", action="append", default=[], help="trained keys to leave as in base")
    p.add_argument("--min-match", type=float, default=0.9)
    a = p.parse_args(argv)
    import torch

    base_raw = torch.load(a.base, map_location="cpu", weights_only=True)
    wrapped = isinstance(base_raw, dict) and "model" in base_raw and isinstance(base_raw["model"], dict)
    base, remapped = remap_base(base_raw["model"] if wrapped else base_raw)
    if a.remap_only:
        print("keys remapped" if remapped else "keys already use detector./tracker. names", f"-> {a.out}")
        torch.save({"model": base} if wrapped else base, a.out)
        return
    if not a.trained:
        sys.exit("--trained is required (or --remap-only)")
    trained = strip_prefix(torch.load(a.trained, map_location="cpu", weights_only=False))
    merged, rep = merge(base, trained, tuple(a.skip_prefix))
    print(f"trained tensors {rep['trained']}, replaced {rep['replaced']} ({rep['match_frac']:.1%}), "
          f"skipped by prefix {rep['skipped_prefix']}, not in base {len(rep['missing_in_base'])}, "
          f"shape mismatch {len(rep['shape_mismatch'])}" + (" (base keys remapped to detector./tracker.)" if remapped else ""))
    for k in rep["missing_in_base"][:15]:
        print("   not in base:", k)
    for k, sb, st in rep["shape_mismatch"][:15]:
        print(f"   shape: {k} base {sb} trained {st}")
    if rep["match_frac"] < a.min_match:
        sys.exit(f"!! only {rep['match_frac']:.1%} of trained tensors matched (< {a.min_match:.0%}); nothing written")
    torch.save({"model": merged} if wrapped else merged, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
