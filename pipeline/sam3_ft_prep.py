#!/usr/bin/env python3
"""
sam3_ft_prep.py - turn human labels into a SAM 3 fine-tuning dataset + a ready training config (Phase 4 / RQ6).

Meta's sam3 repo fine-tunes the SAM 3 *image* detector (sam3/train/train.py) on Roboflow-style COCO folders.
This script writes exactly that layout from labeler exports or CSV labels, split by VIDEO (never by frame):

  <root>/<name>/train/_annotations.coco.json + JPEGs
  <root>/<name>/valid/...      (also used as the training config's "test" split for eval)
  <root>/<name>/test/...

and, with --config, a copy of sam3's roboflow full-FT config pointed at it (written next to the dataset and into
the installed sam3/train/configs/custom/, because train.py only composes configs from that package): offline checkpoint, 1 GPU,
checkpoints saved, optional frozen vision backbone so the 3.1 tracker keeps seeing the same features.

  python sam3_ft_prep.py --gt eval_ir_train.csv labeler_export.zip --root /data/sam3_ft --name ir_v1 \\
      --classes person,car --map pedestrian:person --stride 5 --val-videos 'cam3_*' --test-videos 'cam7_*' \\
      --config --checkpoint models/sam3.1_multiplex.pt --log-dir /data/sam3_ft/logs/ir_v1 --freeze-backbone
  python -m sam3.train.train -c configs/custom/sam3_ft_ir_v1.yaml --use-cluster 0 --num-gpus 1   # printed by --config
  python merge_detector_ckpt.py --base models/sam3.1_multiplex.pt \\
      --trained /data/sam3_ft/logs/ir_v1/checkpoints/checkpoint.pt --out models/sam3.1_ir_v1.pt

Never feed the locked eval split (eval_ir) to this script: it is for training data only.
Video files are found from the GT (labeler exports carry the pod path) or --video-dir/<stem>.<ext>.
"""
import argparse
import fnmatch
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gt_io  # noqa: E402

VIDEO_EXT = (".mp4", ".mkv", ".mov", ".avi", ".ts", ".m4v", ".webm", ".mpg", ".mpeg")


def find_video(key, meta, video_dirs):
    path = (meta.get(key) or {}).get("path")
    if path and Path(path).exists():
        return str(path)
    for d in video_dirs:
        for ext in VIDEO_EXT:
            cand = Path(d) / f"{key}{ext}"
            if cand.exists():
                return str(cand)
    return None


def split_of(key, val_globs, test_globs, val_frac, test_frac):
    if any(fnmatch.fnmatch(key, g) for g in test_globs):
        return "test"
    if any(fnmatch.fnmatch(key, g) for g in val_globs):
        return "valid"
    if val_globs or test_globs:
        return "train"
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test_frac else "valid" if h < test_frac + val_frac else "train"


# ---------------------------------------------------------------- training config
REPLACEMENTS = [
    # (regex, replacement builder, required)
    (r"(roboflow_vl_100_root:\s*)<YOUR_DATASET_DIR>", lambda o: rf"\g<1>{o['root']}", True),
    (r"(experiment_log_dir:\s*)<YOUR EXPERIMENET LOG_DIR>", lambda o: rf"\g<1>{o['log_dir']}", True),
    (r"(bpe_path:\s*)<BPE_PATH>", lambda o: rf"\g<1>{o['bpe']}", True),
    (r"(\n\s*supercategory:\s*)\$\{all_roboflow_supercategories[^\n]*", lambda o: rf"\g<1>{o['name']}", True),
    (r"(num_images:\s*)100", lambda o: r"\g<1>null", True),
    (r"(skip_saving_ckpts:\s*)true", lambda o: r"\g<1>false", True),
    (r"(gpus_per_node:\s*)\d+", lambda o: rf"\g<1>{o['gpus']}", True),
    (r"(use_cluster:\s*)True", lambda o: r"\g<1>False", True),
    (r"(max_epochs:\s*)\d+", lambda o: rf"\g<1>{o['epochs']}", True),
    (r"(num_train_workers:\s*)\d+", lambda o: rf"\g<1>{o['workers']}", False),
    (r"(\n(\s*)_target_: sam3\.model_builder\.build_sam3_image_model\n)",
     lambda o: rf"\g<1>\g<2>checkpoint_path: {o['checkpoint']}\n\g<2>load_from_HF: false\n", True),
]


def make_config(template_text, opts):
    text, missing = template_text, []
    for pat, rep, required in REPLACEMENTS:
        if pat.startswith("(\n(\\s*)_target_") and not opts.get("checkpoint"):
            continue
        new, n = re.subn(pat, rep(opts), text, count=1)
        if n == 0 and required:
            missing.append(pat)
        text = new
    if opts.get("freeze_backbone"):
        text, n = re.subn(r"(lr_vision_backbone:\s*)[^\n]+", r"\g<1>0.0", text, count=1)
        if n == 0:
            missing.append("lr_vision_backbone")
    return text, missing


def find_template():
    import importlib.util
    spec = importlib.util.find_spec("sam3")
    if spec is None or not spec.submodule_search_locations:
        return None
    base = Path(list(spec.submodule_search_locations)[0])
    cand = base / "train" / "configs" / "roboflow_v100" / "roboflow_v100_full_ft_100_images.yaml"
    return cand if cand.exists() else None


def find_bpe():
    import importlib.util
    spec = importlib.util.find_spec("sam3")
    if spec is None or not spec.submodule_search_locations:
        return None
    base = Path(list(spec.submodule_search_locations)[0])
    for cand in (base / "assets" / "bpe_simple_vocab_16e6.txt.gz", base.parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"):
        if cand.exists():
            return cand
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", nargs="+", required=True, help="labeler exports (.json/.zip) and/or CSVs")
    p.add_argument("--root", required=True, help="dataset root (the config's roboflow_vl_100_root)")
    p.add_argument("--name", required=True, help="dataset name (the config's supercategory)")
    p.add_argument("--classes", default="", help="ordered class names to keep (default: all in GT)")
    p.add_argument("--map", default="", help="rename GT classes, e.g. 'pedestrian:person'")
    p.add_argument("--gt-class", default="object", help="class for annotations without one")
    p.add_argument("--video-dir", nargs="*", default=[], help="where to find <stem>.<ext> videos")
    p.add_argument("--stride", type=int, default=1, help="keep every Nth labeled frame (near-duplicates)")
    p.add_argument("--min-box-px", type=float, default=2)
    p.add_argument("--val-videos", default="", help="comma globs of video stems for valid")
    p.add_argument("--test-videos", default="", help="comma globs of video stems for test")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.0)
    p.add_argument("--jpg-quality", type=int, default=95)
    p.add_argument("--config", action="store_true", help="also write <root>/<name>/sam3_ft_<name>.yaml")
    p.add_argument("--template", default="", help="sam3 roboflow full-FT yaml (default: from the installed sam3)")
    p.add_argument("--checkpoint", default="", help="init weights: the SAM 3.1 multiplex .pt (detector.* keys)")
    p.add_argument("--bpe", default="", help="bpe_simple_vocab_16e6.txt.gz (default: from the installed sam3)")
    p.add_argument("--log-dir", default="", help="experiment_log_dir (default: <root>/logs/<name>)")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--freeze-backbone", action="store_true", help="lr_vision_backbone=0 (keeps tracker features)")
    p.add_argument("--dry-run", action="store_true", help="plan only: no frames decoded, nothing written")
    a = p.parse_args(argv)

    rename = dict(part.split(":") for part in filter(None, a.map.split(",")))
    recs, meta, labeled = [], {}, defaultdict(set)
    for path in a.gt:
        r, m, lab = gt_io.load_gt(path, a.gt_class)
        recs += r
        meta.update({k: v for k, v in m.items() if v.get("path") or k not in meta})
        for k, v in lab.items():
            labeled[k] |= v
    for r in recs:
        r["cls"] = rename.get(r["cls"], r["cls"])
    classes = [c for c in a.classes.split(",") if c] or sorted({r["cls"] for r in recs})
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    by_frame = defaultdict(list)
    for r in recs:
        if r["cls"] in cat_id:
            by_frame[(r["video"], r["frame"])].append(r)

    val_globs = [g for g in a.val_videos.split(",") if g]
    test_globs = [g for g in a.test_videos.split(",") if g]
    out = Path(a.root) / a.name
    plan = defaultdict(dict)        # split -> {video: [frames]}
    for key, frames in labeled.items():
        keep = sorted(frames)[::max(1, a.stride)]
        plan[split_of(key, val_globs, test_globs, a.val_frac, a.test_frac)][key] = keep
    stats = Counter()
    for sp, vids in plan.items():
        stats[f"videos_{sp}"] = len(vids)
        stats[f"frames_{sp}"] = sum(len(v) for v in vids.values())
    print("plan:", dict(sorted(stats.items())), "classes:", classes)
    if a.dry_run:
        return plan
    if not plan.get("train"):
        sys.exit("!! no training videos: check --val-videos/--test-videos")

    import cv2
    import vidio
    for sp in ("train", "valid", "test"):
        d = out / sp
        d.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for key, frames in sorted(plan.get(sp, {}).items()):
            video = find_video(key, meta, a.video_dir)
            if video is None:
                print(f"!! {key}: video file not found (use --video-dir); skipped")
                stats["videos_missing"] += 1
                continue
            for i in range(0, len(frames), 200):
                chunk = frames[i:i + 200]
                imgs = vidio.read_frames_at(video, chunk)
                for f in chunk:
                    if f not in imgs:
                        stats["frames_unreadable"] += 1
                        continue
                    img = imgs[f]
                    H, W = img.shape[:2]
                    name = f"{key}_f{f:07d}.jpg"
                    cv2.imwrite(str(d / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, a.jpg_quality])
                    iid = len(images) + 1
                    images.append(dict(id=iid, file_name=name, width=W, height=H, video=key, frame=f))
                    for r in by_frame.get((key, f), []):
                        x1, y1, x2, y2 = (max(0.0, r["box"][0]), max(0.0, r["box"][1]),
                                          min(float(W), r["box"][2]), min(float(H), r["box"][3]))
                        w, h = x2 - x1, y2 - y1
                        if w < a.min_box_px or h < a.min_box_px:
                            stats["boxes_too_small"] += 1
                            continue
                        anns.append(dict(id=len(anns) + 1, image_id=iid, category_id=cat_id[r["cls"]],
                                         bbox=[round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                                         area=round(w * h, 2), iscrowd=0))
                        stats[f"boxes_{sp}"] += 1
        coco = dict(images=images, annotations=anns,
                    categories=[dict(id=i, name=c, supercategory=a.name) for c, i in cat_id.items()])
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
        stats[f"images_{sp}"] = len(images)
    if not (out / "test" / "_annotations.coco.json").exists() or not json.loads(
            (out / "test" / "_annotations.coco.json").read_text())["images"]:
        # the roboflow config evaluates on test/: point it at valid when no test videos were given
        (out / "test" / "_annotations.coco.json").unlink(missing_ok=True)
        for f in (out / "valid").iterdir():
            target = out / "test" / f.name
            if not target.exists():
                target.symlink_to(Path("..") / "valid" / f.name)
        print("test/ = valid/ (symlinked): pass --test-videos to hold out a separate test split")

    if a.config:
        template = Path(a.template) if a.template else find_template()
        if template is None or not template.exists():
            sys.exit("!! sam3 roboflow config not found: pass --template .../roboflow_v100_full_ft_100_images.yaml")
        bpe = a.bpe or find_bpe()
        if not bpe:
            sys.exit("!! bpe_simple_vocab_16e6.txt.gz not found: pass --bpe")
        opts = dict(root=str(Path(a.root).resolve()), name=a.name, bpe=str(bpe), gpus=a.gpus, epochs=a.epochs,
                    workers=a.workers, checkpoint=str(Path(a.checkpoint).resolve()) if a.checkpoint else "",
                    log_dir=a.log_dir or str((Path(a.root) / "logs" / a.name).resolve()),
                    freeze_backbone=a.freeze_backbone)
        text, missing = make_config(template.read_text(), opts)
        cfg = out / f"sam3_ft_{a.name}.yaml"
        cfg.write_text(text)
        print(f"config -> {cfg}")
        # train.py composes configs from the sam3.train package (hydra config module), so -c takes a name
        # relative to sam3/train/: drop a copy next to the shipped configs when the venv is writable.
        pkg_cfg = template.parent.parent / "custom" / cfg.name
        try:
            pkg_cfg.parent.mkdir(exist_ok=True)
            pkg_cfg.write_text(text)
            print(f"train:  python -m sam3.train.train -c configs/custom/{cfg.name} --use-cluster 0 --num-gpus {a.gpus}")
        except OSError as exc:
            print(f"!! could not write {pkg_cfg} ({exc}); copy {cfg} under sam3/train/configs/ and pass -c configs/<path>")
        if missing:
            print("!! template changed; these settings were NOT applied, edit them by hand:", *missing, sep="\n   ")
        if not a.checkpoint:
            print("!! no --checkpoint: training would try to download SAM 3 from Hugging Face")
    print("summary:", dict(sorted(stats.items())))
    return plan


if __name__ == "__main__":
    main()
